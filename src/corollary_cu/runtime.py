from __future__ import annotations

import asyncio
import base64
import json
import time
from collections import deque
from typing import Any, Awaitable, Callable, Optional

from .cognition.contingency import ContingencyRuntime
from .cognition.grounding import DecoupledGrounder
from .cognition.memory import EpisodicBuffer
from .cognition.planner import OpenAIJSONPlanner, PlannerBackend, ReflexTaskPlanner
from .cognition.router import LocalRuleRouter, TypedRouter
from .config import RuntimeConfig
from .coords import AffineMap
from .models.base import VisionModel
from .motor.driver import ActionDriver, DriverReceipt
from .motor.guards import PreCommitGuard
from .motor.skills import SkillLibrary, SkillStep
from .motor.verifier import EvidenceVerifier, SettleDetector, VerificationReport
from .perception.budget import ModelTokenProfile
from .perception.corollary import CorollaryEngine, CorollarySignal, MotorEvent
from .perception.fovea import BuiltObservation, FoveatedBuilder
from .perception.ocr import OcrEngine, OcrLine
from .perception.tracker import CandidateTracker, text_similarity
from .safety import ApprovalLedger, InjectionGuard, RiskClassifier
from .telemetry import TraceLogger, WallClockLedger
from .types import Action, BBox, Candidate, EvidenceLevel, Frame, RiskClass, now_ms


class CorollaryRuntime:
    """Multi-clock closed-loop computer-use runtime.

    Clocks:
      - 60 Hz sensory/retina clock: latest-frame mailbox -> corollary engine -> candidate remapping,
        orienting reflex, in-flight planner cancellation. Never blocks on OCR/VLM.
      - Budgeted sensory sideband clock (~4-12 Hz): persistent in-process ROI OCR (+ optional DOM
        sideband when explicitly enabled) -> candidate tracks, transient text narration.
      - Action clock (event-driven): procedural skills -> contingency graph -> slow planner;
        each path converges on DecoupledGrounder (current frame only) + PreCommitGuard + RiskPolicy
        + SettleDetector + L1..L5 EvidenceVerifier.
    """

    def __init__(
        self,
        capture: Any,
        driver: ActionDriver,
        cfg: Optional[RuntimeConfig] = None,
        planner: Optional[PlannerBackend] = None,
        model: Optional[VisionModel] = None,
        router: Optional[TypedRouter] = None,
        business_verifier: Optional[Callable[[], Awaitable[Any]]] = None,
        dom_provider: Any = None,
        on_event: Optional[Callable[[dict[str, Any]], Any]] = None,
        approval_timeout_s: float = 30.0,
    ):
        self.cfg = cfg or RuntimeConfig()
        self.capture = capture
        self.driver = driver
        self.model = model
        if planner is not None:
            self.planner = planner
        elif model is not None:
            self.planner = OpenAIJSONPlanner(model, max_tokens=max(128, self.cfg.model.max_tokens))
        else:
            self.planner = ReflexTaskPlanner()
        self.router = router or LocalRuleRouter()
        self.business_verifier = business_verifier
        self.dom_provider = dom_provider
        self.on_event = on_event
        self.approval_timeout_s = approval_timeout_s

        tp = ModelTokenProfile(
            name=self.cfg.model.model,
            patch_size=self.cfg.model.patch_size,
            spatial_merge=self.cfg.model.spatial_merge,
            coord_mode=self.cfg.model.coord_mode,
        )
        self.hub = None
        self.corollary = CorollaryEngine(self.cfg.perception)
        self.tracker = CandidateTracker()
        self.ocr = OcrEngine()
        self.builder = FoveatedBuilder(self.cfg.perception, tp)
        self.grounder = DecoupledGrounder(model, self.cfg.model.coord_mode, self.cfg.motor.snap_to_candidate_px, self.ocr)
        self.guard = PreCommitGuard(self.cfg.motor, self.tracker, self.corollary, ocr_engine=self.ocr)
        self.contingency = ContingencyRuntime(
            max_nodes=self.cfg.contingency.max_nodes,
            max_depth=self.cfg.contingency.max_depth,
            coverage_margin_ms=self.cfg.contingency.coverage_margin_ms,
        )
        self.risk_clf = RiskClassifier()
        self.approvals = ApprovalLedger(self.cfg.risk)
        self.injection_guard = InjectionGuard()
        self.skills = SkillLibrary()
        self.memory = EpisodicBuffer()
        self.verifier = EvidenceVerifier()
        self.settle = SettleDetector(
            quiet_ms=self.cfg.motor.post_action_quiet_ms,
            max_wait_ms=self.cfg.motor.post_action_max_wait_ms,
            initial_grace_ms=self.cfg.motor.post_action_initial_grace_ms,
        )

        self.trace = TraceLogger(jsonl_path=self.cfg.trace_path)
        self.ledger = WallClockLedger()
        self.fast_trace: deque[dict[str, Any]] = deque(maxlen=600)
        self.transient_timeline: deque[str] = deque(maxlen=24)
        self.running = False
        self.paused = False
        self.injection_alert = False
        self._tasks: list[asyncio.Task] = []
        self._last_signal: Optional[CorollarySignal] = None
        self._last_frame: Optional[Frame] = None
        self._last_retina_seq = 0
        self._interrupt_event = asyncio.Event()
        self._planner_latencies: list[float] = []
        self._pending_approvals: dict[str, dict[str, Any]] = {}
        self._branch_fail_streak = 0
        self._last_transient_texts: dict[str, float] = {}
        self._tracker_last_write_ts: float = -1e9
        self._last_full_write_ts: float = -1e9
        self._last_roi_write_ts: float = -1e9
        self.ocr_stale_dropped = 0

        self.counts = {
            "planner_calls": 0, "interrupted_plans": 0, "skill_actions": 0,
            "contingency_actions": 0, "planner_actions": 0, "stale_aborts": 0,
            "guard_aborts": 0, "approvals_granted": 0, "approvals_blocked": 0,
            "rebound_actions": 0, "wakes": 0, "fixed_waits": 0,
        }
        self.max_evidence = EvidenceLevel.NONE
        self._lock_running = False

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        if self.running:
            return
        from .capture.stream_hub import StreamHub
        self.hub = StreamHub(maxlen=160)
        await self.hub.start_from_source(self.capture)
        self.running = True
        self._interrupt_event = asyncio.Event()
        self._tasks = [
            asyncio.create_task(self._retina_loop(), name="corollary-retina-60hz"),
            asyncio.create_task(self._sidecar_loop(), name="corollary-sensory-sidecar"),
        ]
        self.trace.log("runtime_started", config=self.cfg.to_dict())

    async def stop(self) -> None:
        self.running = False
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        self._tasks.clear()
        if self.hub:
            await self.hub.stop()
        await self.driver.close()
        self.ocr.close()
        if hasattr(self.capture, "stop"):
            try:
                await self.capture.stop()
            except Exception:
                pass
        self.trace.close()

    async def _emit(self, ev: dict[str, Any]) -> None:
        self.trace.log(ev.get("kind", "event"), **{k: v for k, v in ev.items() if k != "kind"})
        if self.on_event is not None:
            r = self.on_event(ev)
            if asyncio.iscoroutine(r):
                await r

    def _apply_tracker_scan(self, cands: list[Candidate], frame_ts_ms: float, full_frame: bool) -> bool:
        """Apply async OCR/DOM scan result only if it is not older than already-applied tracks.

        Prevents a slow scan started on an old frame from overwriting fresher track positions
        when its thread finishes after a newer scan ('last-finisher-wins' race).
        """
        channel_ts = getattr(self, "_last_full_write_ts", -1e9) if full_frame else getattr(self, "_last_roi_write_ts", -1e9)
        if cands and frame_ts_ms < channel_ts - 40.0:
            self.ocr_stale_dropped += 1
            return False
        self.tracker.update(cands, frame_ts_ms, full_frame=full_frame)
        if cands:
            if full_frame:
                self._last_full_write_ts = max(getattr(self, "_last_full_write_ts", -1e9), frame_ts_ms)
            else:
                self._last_roi_write_ts = max(getattr(self, "_last_roi_write_ts", -1e9), frame_ts_ms)
            self._tracker_last_write_ts = max(getattr(self, "_tracker_last_write_ts", -1e9), frame_ts_ms)
        return True

    # ------------------------------------------------------------------ fast clock
    async def _retina_loop(self) -> None:
        loop = asyncio.get_running_loop()
        period = 1.0 / 60.0
        next_t = loop.time()
        while self.running:
            latest = self.hub.latest() if self.hub else None
            if latest is not None and latest.seq > self._last_retina_seq:
                new_frames = self.hub.frames_since(self._last_retina_seq)
                # Bound catch-up compute: if huge backlog, feed stride for flow and always exact latest
                if len(new_frames) > 12:
                    step = len(new_frames) / 12.0
                    sampled = [new_frames[int(i * step)] for i in range(11)] + [new_frames[-1]]
                else:
                    sampled = new_frames
                for f in sampled:
                    t0 = now_ms()
                    cands = self.tracker.live_list(f.timestamp_ms)
                    sig = self.corollary.process(f, cands, self.tracker)
                    self._last_signal = sig
                    self._last_frame = f
                    self.ledger.perception_ms += max(0.0, now_ms() - t0)
                    self.fast_trace.append({
                        "t": round(f.timestamp_ms, 1), "seq": f.seq,
                        "ext": round(sig.exafference_frac, 5), "reaf": round(sig.reafferent_frac, 5),
                        "raw": round(sig.raw_change_frac, 5), "orient": 1 if sig.orienting_reflex else 0,
                        "epoch": sig.epoch, "ms": round(sig.processing_ms, 2),
                    })
                    self._last_retina_seq = max(self._last_retina_seq, f.seq)
                    if sig.orienting_reflex:
                        self._on_orienting_reflex(f, sig)
            next_t += period
            if loop.time() - next_t > period * 4:
                next_t = loop.time()
            await asyncio.sleep(max(0.0, next_t - loop.time()))

    def _on_orienting_reflex(self, frame: Frame, sig: CorollarySignal) -> None:
        self.trace.log("orienting_reflex", seq=frame.seq, exafference=round(sig.exafference_frac, 4), modal_suspect=sig.modal_suspect, boxes=[b.to_list() for b in sig.exafference_boxes[:3]])
        # Cancel in-flight slow planning: a brand-new external event invalidates deliberation context
        if self._interrupt_event.is_set() is False:
            self._interrupt_event.set()

    async def _sidecar_loop(self) -> None:
        last_full_scan = -1e9
        last_roi_scan = -1e9
        last_dom = -1e9
        while self.running:
            try:
                frame = self._last_frame or (self.hub.latest() if self.hub else None)
                now = now_ms()
                if frame is not None:
                    # (1) Exafference-prioritized fast ROI scan every >=180ms (catches transient toasts/modals)
                    if self.cfg.perception.ocr_enabled and self._last_signal and self._last_signal.exafference_boxes and now - last_roi_scan >= 180.0:
                        last_roi_scan = now
                        boxes = self._last_signal.exafference_boxes[:3]
                        tasks = [self.ocr.read_async(frame, b.expand(12, frame.origin_x + frame.width, frame.origin_y + frame.height), single_line=False) for b in boxes]
                        results = await asyncio.gather(*tasks, return_exceptions=True)
                        cands_roi: list[Candidate] = []
                        new_lines = []
                        for res in results:
                            if isinstance(res, Exception):
                                continue
                            for ln in res:
                                new_lines.append(ln)
                                cands_roi.append(Candidate("", ln.bbox.expand(3, frame.origin_x + frame.width, frame.origin_y + frame.height), ln.text, "text", "ocr", ln.confidence, last_seen_ms=frame.timestamp_ms))
                        if cands_roi:
                            self._apply_tracker_scan(cands_roi, frame.timestamp_ms, full_frame=False)
                        # Persistent text narration of external transient text (never stale images)
                        for ln in new_lines[:3]:
                            if ln.confidence >= 0.65 and len(ln.text.strip()) >= 3:
                                key = ln.text.strip()[:24]
                                if now - self._last_transient_texts.get(key, -1e9) > 1500.0:
                                    self._last_transient_texts[key] = now
                                    b = ln.bbox
                                    self.transient_timeline.append(f"t={(frame.timestamp_ms)/1000.0:.2f}s new text '{ln.text.strip()[:40]}' at ({int(b.x0)},{int(b.y0)})")

                    # (2) Full candidate registry refresh every >=900ms (parallel button ROIs + sparse text)
                    do_full = self.cfg.perception.ocr_enabled and (now - last_full_scan >= 900.0)
                    dom_cands: list[Candidate] = []
                    if self.dom_provider is not None and self.cfg.perception.allow_dom_candidates and now - last_dom > 250.0:
                        last_dom = now
                        try:
                            dom_cands = await self.dom_provider.extract(frame)
                        except Exception:
                            dom_cands = []

                    ocr_cands: list[Candidate] = []
                    if do_full:
                        last_full_scan = now
                        from .perception.candidates import cv_button_candidates
                        btn_boxes = cv_button_candidates(frame)[:12]
                        roi_tasks = [self.ocr.read_async(frame, bb.bbox, single_line=True, lang=None) for bb in btn_boxes]
                        full_task = self.ocr.read_async(frame, lang=None)
                        gathered = await asyncio.gather(*roi_tasks, full_task, return_exceptions=True)
                        for res in gathered[:-1]:
                            if isinstance(res, Exception):
                                continue
                            for ln in res:
                                if ln.confidence >= 0.55:
                                    ocr_cands.append(Candidate("", ln.bbox.expand(5, frame.origin_x + frame.width, frame.origin_y + frame.height), ln.text, "button", "ocr", ln.confidence, last_seen_ms=frame.timestamp_ms))
                        full_res = gathered[-1]
                        if not isinstance(full_res, Exception) and full_res:
                            for ln in full_res:
                                ocr_cands.append(Candidate("", ln.bbox.expand(3, frame.origin_x + frame.width, frame.origin_y + frame.height), ln.text, "text", "ocr", ln.confidence, last_seen_ms=frame.timestamp_ms))

                    all_new = dom_cands + ocr_cands
                    if all_new:
                        # full_frame=True only for full scan (partial DOM/ROI updates must not hide unseen tracks)
                        self._apply_tracker_scan(all_new, frame.timestamp_ms, full_frame=do_full)

                    # Injection text guard on new labels
                    if self.cfg.risk.injection_guard and all_new:
                        joined = " ".join(c.label for c in all_new)
                        hits = self.injection_guard.scan(joined)
                        if hits and not self.injection_alert:
                            self.injection_alert = True
                            self.trace.log("injection_warning", patterns=hits[:3], autonomy_tightened=True)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(0.05)

    # ------------------------------------------------------------------ approval bridge
    async def request_human_approval(self, action: Action, frame: Optional[Frame], reason: str) -> Optional[str]:
        h = action.canonical_id()
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        preview_b64 = ""
        if frame is not None:
            b, _, _ = frame.encode("jpeg", 75, max_side=960)
            preview_b64 = base64.b64encode(b).decode("ascii")
        self._pending_approvals[h] = {"future": fut, "action": action, "preview": preview_b64, "reason": reason, "created": time.time()}
        self.approvals.register_pending(action, reason)
        self.trace.log("approval_requested", action_hash=h, reason=reason, action=action.to_dict())
        await self._emit({"kind": "approval_required", "action_hash": h, "reason": reason, "preview": preview_b64, "action": action.to_dict()})
        try:
            granted = await asyncio.wait_for(fut, timeout=self.approval_timeout_s)
        except asyncio.TimeoutError:
            granted = False
        finally:
            self._pending_approvals.pop(h, None)
        if granted:
            g = self.approvals.issue(action, approved_by="human", origin="")
            self.counts["approvals_granted"] += 1
            self.trace.log("approval_granted", action_hash=h, token=g.token)
            return g.token
        self.counts["approvals_blocked"] += 1
        self.trace.log("approval_denied_or_timeout", action_hash=h)
        return None

    def resolve_approval(self, action_hash: str, approve: bool) -> bool:
        p = self._pending_approvals.get(action_hash)
        if p and not p["future"].done():
            p["future"].set_result(bool(approve))
            return True
        return False

    # ------------------------------------------------------------------ fresh frame / settle
    async def _fresh_frame(self) -> Optional[Frame]:
        f = self.hub.latest() if self.hub else None
        if self.hub and (f is None or now_ms() - f.timestamp_ms > 120.0):
            u = await self.hub.wait_new(f.seq if f else 0, timeout_s=0.2)
            f = u or (self.hub.latest() if self.hub else None)
        return f

    async def _post_action_wait(self, pre_frame: Optional[Frame], postcondition_fn: Optional[Callable[[], Awaitable[Optional[bool]]]] = None) -> None:
        if self.cfg.motor.use_fixed_sleep_instead_of_wake:
            self.counts["fixed_waits"] += 1
            t0 = now_ms()
            await asyncio.sleep(self.cfg.motor.fixed_sleep_ms / 1000.0)
            self.ledger.fixed_sleep_ms += now_ms() - t0
            return

        t0 = now_ms()
        pre_seq = pre_frame.seq if pre_frame else 0
        ec0 = int(self.corollary.stats.get("external_change_events", 0))
        no_effect_ms = float(self.cfg.motor.post_action_no_effect_ms)

        async def sample_fn():
            f = self.hub.latest() if self.hub else None
            has_new = bool(f and f.seq > pre_seq)
            el_ms = now_ms() - t0
            changed_since_action = int(self.corollary.stats.get("external_change_events", 0)) > ec0
            if not changed_since_action:
                # No self-induced/external visible effect yet: honor no_effect window before waking
                return has_new, max(0.0, el_ms - no_effect_ms)
            # An external change occurred -> quiet time measured from last external change
            quiet_age = max(0.0, now_ms() - self.corollary.last_external_change_ms)
            return has_new, quiet_age

        rep = await self.settle.wait(sample_fn, postcondition_fn=postcondition_fn)
        self.counts["wakes"] += 1
        self.ledger.wakes += 1
        self.ledger.event_wait_ms += (now_ms() - t0)
        self.trace.log("wake_decision", reason=rep.reason, waited_ms=round(rep.waited_ms, 1), quiescent=rep.quiescent, changed_since_action=int(self.corollary.stats.get("external_change_events", 0)) > ec0)

    # ------------------------------------------------------------------ main agent loop
    async def run(self, task: str, max_steps: int = 25, business_verifier: Optional[Callable[[], Awaitable[Any]]] = None) -> dict[str, Any]:
        if not self.running:
            await self.start()
        self.memory = EpisodicBuffer()
        self.ledger = WallClockLedger()
        self.counts = {k: 0 for k in self.counts}
        self.max_evidence = EvidenceLevel.NONE
        self.injection_alert = False
        self._branch_fail_streak = 0
        bver = business_verifier or self.business_verifier
        self.task = task

        t_start = now_ms()
        status = "max_steps_reached"
        for step in range(max_steps):
            # L5 business check before acting
            if bver is not None:
                vr = await self.verifier.verify_task(bver, timeout_s=5.0)
                if vr.verified_success:
                    status = "success"
                    self.max_evidence = max(self.max_evidence, EvidenceLevel.L5_BUSINESS)
                    break

            await self._emit({"kind": "step_begin", "step": step, "task": task})
            frame = await self._fresh_frame()
            if frame is None:
                t_wait0 = now_ms()
                while frame is None and now_ms() - t_wait0 < 1000.0:
                    await asyncio.sleep(0.05)
                    frame = await self._fresh_frame()
                if frame is None:
                    status = "no_capture_frames"
                    break
            sig = self._last_signal
            if sig is None:
                # Process at least one frame synchronously so signal exists
                sig = self.corollary.process(frame, self.tracker.live_list(frame.timestamp_ms), self.tracker)
                self._last_signal = sig
            cands = self.tracker.live_list(now_ms())
            built = self.builder.build(frame, sig, cands, task_text=task, narration=self.memory.narration, mode="foveated")
            pkt = built.packet
            self.ledger.estimated_vis_tokens += pkt.estimated_visual_tokens
            self.ledger.transport_bytes += pkt.transport_bytes

            # --- TIER 1: Procedural skills (verified habits) ---
            skill = self.skills.find_active(task)
            if skill is not None:
                ok, outcomes = await self._execute_skill_steps(skill, task)
                if ok:
                    self.counts["skill_actions"] += 1
                    self.ledger.steps += 1
                    self.memory.append(now_ms(), sig.epoch, "skill replay verified", f"{len(skill.steps)} steps", "verified", "L4", True)
                    continue

            # --- TIER 2: Contingency graph (no slow planner on critical path) ---
            if self.cfg.contingency.enabled and self.contingency.graph is not None:
                # Background refresh off critical path when coverage window running down
                remaining = self.contingency.graph.created_ms + self.contingency.graph.cover_ms - now_ms()
                if self.cfg.contingency.async_refresh and remaining < (self._planner_p95() + self.cfg.contingency.coverage_margin_ms) and hasattr(self.planner, "compile_contingency"):
                    self.contingency.schedule_async_refresh(lambda p=pkt: self.planner.compile_contingency(task, p), self._planner_p95())

                act, node, reason = await self.contingency.select_and_bind(
                    frame, cands, self.tracker, router=self.router,
                    modal_open=False,
                )
                if act is not None and node is not None:
                    out = await self._prepare_and_execute(
                        act, ref_frame=frame, expected_label=node.guard.query or node.param_source.text_query if node.param_source else "",
                        postcondition_query=node.postcondition_query, postcondition_absent=node.postcondition_absent,
                        hard_deadline_ms=node.deadline_ms,
                    )
                    ok = out.status in ("verified", "executed") and out.evidence >= EvidenceLevel.L3_EFFECT
                    self.contingency.mark_outcome(node, ok)
                    self.counts["contingency_actions"] += 1
                    self.ledger.steps += 1
                    self.trace.log("contingency_action", branch_id=node.branch_id, status=out.status, evidence=out.evidence.name, reason=reason)
                    if ok:
                        self._branch_fail_streak = 0
                        continue
                    self._branch_fail_streak += 1
                    if self._branch_fail_streak >= 3:
                        # Anti-inertia reset (prevents absorbing loop on broken contingency graph)
                        self.contingency.graph = None
                        self.contingency.states = {}
                        self._branch_fail_streak = 0
                    continue

            # --- TIER 3: Deliberative planner (interruptible) ---
            plan_dec = await self._plan_interruptibly(task, pkt, built.crop_maps)
            if plan_dec is None:
                # Interrupted -> immediately re-observe latest frame, never dispatch stale action
                continue
            self.ledger.planner_ms += plan_dec.latency_ms
            self.ledger.model_total_ms += plan_dec.latency_ms
            self.counts["planner_calls"] += 1
            self.ledger.tokens_prompt += plan_dec.prompt_tokens
            self.ledger.tokens_completion += plan_dec.completion_tokens
            self._planner_latencies.append(plan_dec.latency_ms)
            if len(self._planner_latencies) > 50:
                self._planner_latencies.pop(0)

            a = plan_dec.action
            if a is None:
                self.memory.append(now_ms(), sig.epoch, "planner returned no executable action", "", "failed", "NONE", False)
                await asyncio.sleep(0.10)
                continue

            if a.kind == "done":
                if bver is not None:
                    vr = await self.verifier.verify_task(bver, timeout_s=5.0)
                    self.max_evidence = max(self.max_evidence, EvidenceLevel.L5_BUSINESS)
                    if vr.verified_success:
                        status = "success"
                        self.ledger.steps += 1
                        break
                    self.memory.append(now_ms(), sig.epoch, "model claimed done but L5 verifier rejected", "done", "failed", "L5_checked_failed", False)
                    continue
                # Without external verifier: report honestly as model-claimed completion, not L5 verified
                status = "model_claimed_done_unverified"
                break

            # Spatial grounding on NEWEST current frame only (never packet history images)
            cur_frame = await self._fresh_frame() or frame
            cur_cands = self.tracker.live_list(now_ms())
            grounded = a
            if a.kind in ("click", "double_click", "right_click", "move"):
                if a.cid and self.tracker.candidates.get(a.cid) is not None:
                    cc = self.tracker.get(a.cid, now_ms())
                    if cc:
                        grounded = a.with_updates(x=cc.bbox.center.x, y=cc.bbox.center.y)
                elif plan_dec.target_query and (a.x is None or a.y is None):
                    try:
                        gr = await self.grounder.ground_current(cur_frame, plan_dec.target_query, a.kind, cur_cands, text_to_type=a.text)
                    except Exception as e:
                        self.trace.log("grounding_exception", error=f"{type(e).__name__}: {e}")
                        await asyncio.sleep(0.1)
                        continue
                    self.ledger.grounding_ms += gr.latency_ms
                    self.ledger.grounding_rebinds += 1
                    if gr.point is not None:
                        grounded = a.with_updates(x=gr.point.x, y=gr.point.y, cid=gr.cid, obs_seq=cur_frame.seq, decision_ts_ms=now_ms())
                        self.trace.log("decoupled_grounding", target=plan_dec.target_query, point=[round(gr.point.x, 1), round(gr.point.y, 1)], cid=gr.cid, method=gr.method)
                    else:
                        self.trace.log("grounding_failed", target=plan_dec.target_query)
                        self.memory.append(now_ms(), sig.epoch, f"target not yet grounded: {plan_dec.target_query[:30]}", a.kind, "retry", "NONE", False)
                        await asyncio.sleep(0.12)  # bounded perception backoff so OCR sidecar can land tracks
                        continue
                elif a.x is not None and a.y is not None:
                    if plan_dec.coord_space == "overview_model":
                        sp = built.overview_map.model_to_screen(a.x, a.y, self.cfg.model.coord_mode)
                        grounded = a.with_updates(x=sp.x, y=sp.y, obs_seq=cur_frame.seq, decision_ts_ms=now_ms())
                    else:
                        # Planner/grounder supplied canonical screen pixel coordinates -> never rescale again
                        grounded = a.with_updates(x=a.x, y=a.y, obs_seq=cur_frame.seq, decision_ts_ms=now_ms())

            expected_lbl = plan_dec.target_query
            post_q = plan_dec.postcondition if plan_dec.postcondition and not plan_dec.postcondition.lower().startswith("the ") else ""
            out = await self._prepare_and_execute(
                grounded, ref_frame=cur_frame, expected_label=expected_lbl,
                postcondition_query="", postcondition_absent=False,
                extra_postcondition_text=plan_dec.postcondition,
            )
            self.counts["planner_actions"] += 1
            self.ledger.steps += 1
            self.max_evidence = max(self.max_evidence, out.evidence)
            self.memory.append(now_ms(), sig.epoch, f"{plan_dec.goal_summary} ({a.kind})", json.dumps(a.to_dict(), ensure_ascii=False)[:100], out.status, out.evidence.name, out.ok and out.evidence >= EvidenceLevel.L3_EFFECT)
            if out.status in ("blocked_risk", "failed") and out.extra.get("stop_episode"):
                status = out.status
                break

        end_wall = now_ms()
        if bver is not None and status != "success":
            vr = await self.verifier.verify_task(bver, timeout_s=5.0)
            self.max_evidence = max(self.max_evidence, vr.evidence if vr.business_checked else self.max_evidence)
            if vr.verified_success:
                status = "success"
        summary = {
            "task": task, "status": status, "success": status == "success",
            "max_evidence": self.max_evidence.name, "max_evidence_level": int(self.max_evidence),
            "wall_time_ms": round(end_wall - t_start, 2),
            "ledger": self.ledger.to_dict(end_wall),
            "counts": dict(self.counts),
            "contingency_stats": dict(self.contingency.stats),
            "corollary_stats": dict(self.corollary.stats),
            "tracker": {"active_tracks": len(self.tracker.live_list(now_ms())), "remaps": self.tracker.remap_count},
            "skills": [s.to_dict() for s in self.skills.skills.values()],
        }
        await self._emit({"kind": "run_finished", **summary})
        return summary

    def _planner_p95(self) -> float:
        if not self._planner_latencies:
            return 1000.0
        s = sorted(self._planner_latencies)
        return s[min(len(s) - 1, int(len(s) * 0.95))]

    async def _plan_interruptibly(self, task: str, pkt: Any, crop_maps: dict) -> Optional[Any]:
        self._interrupt_event.clear()
        plan_task = asyncio.create_task(self.planner.plan(task, self.memory, pkt, crop_maps), name="corollary-slow-planner")
        intr_task = asyncio.create_task(self._interrupt_event.wait(), name="corollary-interrupt-listener")
        t0 = now_ms()
        try:
            done, _ = await asyncio.wait({plan_task, intr_task}, return_when=asyncio.FIRST_COMPLETED)
            if plan_task in done:
                return await plan_task
            # Orienting reflex fired -> cancel slow model immediately
            self.counts["interrupted_plans"] += 1
            self.ledger.interrupts += 1
            plan_task.cancel()
            try:
                await plan_task
            except (asyncio.CancelledError, Exception):
                pass
            if hasattr(self.model, "cancel_inflight"):
                await self.model.cancel_inflight()
            self.ledger.discarded_model_ms += (now_ms() - t0)
            await self._emit({"kind": "planner_interrupted", "wasted_ms": round(now_ms() - t0, 1)})
            return None
        finally:
            if not intr_task.done():
                intr_task.cancel()

    # ------------------------------------------------------------------ execution with guards & evidence
    async def _prepare_and_execute(
        self,
        action: Action,
        ref_frame: Frame,
        expected_label: str = "",
        postcondition_query: str = "",
        postcondition_absent: bool = False,
        hard_deadline_ms: Optional[float] = None,
        extra_postcondition_text: str = "",
    ) -> Any:
        from .types import ActionOutcome
        from .motor.guards import GuardDecision

        # Pre-commit guard on fresh frame just before dispatch
        live_frame = await self._fresh_frame() or ref_frame
        gd = await self.guard.check(
            action, live_frame, reference_frame=ref_frame,
            candidates=self.tracker.live_list(now_ms()), expected_label=expected_label,
        )
        if not gd.allowed:
            if gd.status == "aborted_stale":
                self.counts["stale_aborts"] += 1
                self.ledger.stale_aborts += 1
            else:
                self.counts["guard_aborts"] += 1
            self.ledger.voids += 1
            self.trace.log("action_voided", status=gd.status, reason=gd.reason, action=action.to_dict())
            await self._emit({"kind": "void", "reason": gd.reason, "status": gd.status})
            return ActionOutcome(action, gd.status if gd.status in ("aborted_stale", "aborted_guard") else "aborted_guard", EvidenceLevel.NONE, gd.reason, ref_frame.seq, live_frame.seq, extra=gd.metrics)

        if hard_deadline_ms is not None:
            age = now_ms() - (action.decision_ts_ms or ref_frame.timestamp_ms)
            if age > hard_deadline_ms:
                self.ledger.voids += 1
                return ActionOutcome(action, "aborted_stale", EvidenceLevel.NONE, f"deadline_exceeded:{age:.0f}ms", ref_frame.seq, live_frame.seq)

        rebound = gd.action
        if gd.metrics.get("cid_rebound"):
            self.counts["rebound_actions"] += 1

        # Risk classification using candidate label and target text
        target_lbl = expected_label
        if rebound.cid and self.tracker.candidates.get(rebound.cid):
            target_lbl = target_lbl or self.tracker.candidates[rebound.cid].label
        inferred = self.risk_clf.classify(rebound, target_lbl)
        # Use strictest of declared and inferred
        rank = {RiskClass.READ_ONLY: 0, RiskClass.REVERSIBLE: 1, RiskClass.EXTERNAL_WRITE: 2, RiskClass.IRREVERSIBLE: 3}
        risk_final = inferred if rank[inferred] >= rank[rebound.risk] else rebound.risk
        eff_act = rebound.with_updates(risk=risk_final)

        tokens: list[str] = []
        allowed_risk, why = self.approvals.check(eff_act, tokens, origin="")
        need_forced_approval = self.injection_alert and eff_act.risk in (RiskClass.EXTERNAL_WRITE, RiskClass.IRREVERSIBLE)
        if (not allowed_risk or need_forced_approval) and self.cfg.risk.mode != "allow":
            reason = "prompt_injection_tightened_approval" if need_forced_approval else why
            tok = await self.request_human_approval(eff_act, live_frame, reason)
            if tok is None:
                return ActionOutcome(eff_act, "blocked_risk", EvidenceLevel.NONE, "approval_not_granted", ref_frame.seq, live_frame.seq, extra={"stop_episode": False})
            tokens = [tok]

        # Corollary discharge BEFORE motor output (internal copy precedes sensory reafference)
        self._post_motor_for(eff_act)
        self.corollary.notify_action_commit(now_ms(), "action_commit")

        rec = await self.driver.execute(eff_act, ref_frame)
        self.ledger.dispatch_ms += rec.duration_ms
        if not rec.dispatched:
            return ActionOutcome(eff_act, "failed", EvidenceLevel.NONE, rec.error or "dispatch_failed", ref_frame.seq, None)

        # Local effect check for L3 evidence (before settle)
        post_frame = await self._fresh_frame() or live_frame
        effect_local = await self._check_local_effect(ref_frame, post_frame, eff_act, rec)
        ev = EvidenceLevel.L3_EFFECT if effect_local else (EvidenceLevel.L2_ACK if rec.ack else EvidenceLevel.L1_DISPATCH)

        # Event-driven wake / settle (replaces fixed sleep)
        if eff_act.kind not in ("screenshot", "zoom", "wait", "done", "abort"):
            await self._post_action_wait(live_frame)

        # Postcondition -> L4_TARGET (only explicit verifiable predicate)
        pc_met: Optional[bool] = None
        post_frame2 = await self._fresh_frame() or post_frame
        if postcondition_query:
            pc_met = await self._text_present(post_frame2, postcondition_query, postcondition_absent)
        elif extra_postcondition_text:
            # Only check concrete quoted text in postcondition, otherwise keep L3 honestly
            import re
            m = re.search(r"[\x22\x27]([^\x22\x27]+)[\x22\x27]", extra_postcondition_text)
            if m:
                pc_met = await self._text_present(post_frame2, m.group(1), False)
        if pc_met is True:
            ev = EvidenceLevel.L4_TARGET
            status = "verified"
            reason = "postcondition_verified"
        elif pc_met is False:
            status = "partial" if effect_local else "failed"
            reason = "postcondition_not_met"
        else:
            status = "verified" if ev >= EvidenceLevel.L2_ACK else "executed"
            reason = "evidence_" + ev.name.lower()

        self.max_evidence = max(self.max_evidence, ev)
        self.trace.log("action_executed", action=eff_act.to_dict(), evidence=ev.name, status=status, reason=reason)
        return ActionOutcome(eff_act, status, ev, reason, ref_frame.seq, post_frame2.seq, rec.duration_ms, extra={"guard": gd.metrics})

    def _post_motor_for(self, a: Action) -> None:
        reg = None
        if a.x is not None and a.y is not None:
            reg = BBox(a.x - 40, a.y - 25, a.x + 40, a.y + 25)
        exp_dy = 0.0
        ttl = 260.0
        if a.kind == "scroll":
            mag = abs(a.amount) or 300.0
            exp_dy = -mag * 0.65 if a.direction == "down" else (mag * 0.65 if a.direction == "up" else 0.0)
            ttl = 650.0
        elif a.kind == "type":
            ttl = 450.0
            reg = reg or BBox(self.driver_width(self._last_frame) * 0.15, self._last_height(self._last_frame) - 90, self.driver_width(self._last_frame) * 0.7, self._last_height(self._last_frame) - 20)
        self.corollary.post_motor(MotorEvent(a.kind, now_ms(), ttl, reg, 0.0, exp_dy, abs(a.amount)))

    @staticmethod
    def driver_width(f: Optional[Frame]) -> float:
        return float(f.width if f else 1280)

    @staticmethod
    def _last_height(f: Optional[Frame]) -> float:
        return float(f.height if f else 720)

    async def _check_local_effect(self, before: Frame, after: Frame, a: Action, rec: DriverReceipt) -> bool:
        if a.kind in ("wait", "screenshot", "zoom", "done", "abort"):
            return False
        if rec.effect_observed is True:
            return True
        # Region-local pixel difference (ignore ambient small clock elsewhere)
        import numpy as np
        if a.x is not None and a.y is not None:
            b = BBox(a.x - 80, a.y - 60, a.x + 80, a.y + 60)
            sb, _ = before.crop(b)
            sa, _ = after.crop(b)
            ga, gb = sb.gray(max_width=80), sa.gray(max_width=80)
            if ga.shape == gb.shape:
                return float(np.mean(np.abs(ga.astype(int) - gb.astype(int)) > 12)) > 0.01
        return False

    async def _text_present(self, frame: Frame, query: str, absent: bool) -> bool:
        lines = await self.ocr.read_async(frame, lang="chi_sim+eng" if any(ord(ch) > 127 for ch in query) else None)
        found = any(text_similarity(query, ln.text) >= 0.62 or query.lower() in ln.text.lower() for ln in lines)
        return (not found) if absent else found

    async def _execute_skill_steps(self, skill: Any, task: str) -> tuple[bool, list]:
        outcomes = []
        for st in skill.steps:
            frame = await self._fresh_frame()
            if frame is None:
                return False, outcomes
            a = Action(st.kind, text=st.text_template, keys=tuple(st.keys), amount=st.amount)
            if st.anchor_query and st.kind in ("click", "double_click"):
                gr = await self.grounder.ground_current(frame, st.anchor_query, st.kind, self.tracker.live_list(now_ms()), foveal_fallback=False)
                if gr.point is None:
                    self.skills.report_execution(skill.skill_id, False, False)
                    return False, outcomes
                a = a.with_updates(x=gr.point.x, y=gr.point.y, cid=gr.cid)
            out = await self._prepare_and_execute(a, ref_frame=frame, expected_label=st.anchor_query, postcondition_query=st.postcondition_query)
            outcomes.append(out)
            if not out.ok or out.evidence < EvidenceLevel.L3_EFFECT:
                self.skills.report_execution(skill.skill_id, False, False)
                return False, outcomes
        self.skills.report_execution(skill.skill_id, True, True)
        return True, outcomes

    # ------------------------------------------------------------------ live telemetry snapshot
    def snapshot(self) -> dict[str, Any]:
        sig = self._last_signal
        cands = self.tracker.live_list(now_ms())
        return {
            "running": self.running,
            "paused": self.paused,
            "last_seq": self._last_frame.seq if self._last_frame else 0,
            "width": self._last_frame.width if self._last_frame else 0,
            "height": self._last_frame.height if self._last_frame else 0,
            "signal": {
                "epoch": sig.epoch if sig else 0,
                "exafference_frac": round(sig.exafference_frac, 5) if sig else 0.0,
                "reafferent_frac": round(sig.reafferent_frac, 5) if sig else 0.0,
                "raw_change_frac": round(sig.raw_change_frac, 5) if sig else 0.0,
                "global_shift_px": [round(x, 2) for x in (sig.global_shift_px if sig else (0, 0))],
                "orienting_reflex": bool(sig.orienting_reflex) if sig else False,
                "modal_suspect": bool(sig.modal_suspect) if sig else False,
                "processing_ms": round(sig.processing_ms, 2) if sig else 0.0,
                "exafference_boxes": [b.to_list() for b in sig.exafference_boxes] if sig else [],
                "attention_boxes": [b.to_list() for b in sig.attention_boxes] if sig else [],
            },
            "candidates": [{"cid": c.cid, "bbox": c.bbox.to_list(), "label": c.label[:32], "source": c.source, "vx": round(c.vx, 1), "vy": round(c.vy, 1)} for c in cands[:60]],
            "fast_trace": list(self.fast_trace)[-240:],
            "transient_timeline": list(self.transient_timeline)[-12:],
            "counts": dict(self.counts),
            "ledger": self.ledger.to_dict(),
            "injection_alert": self.injection_alert,
            "pending_approvals": [
                {"action_hash": h, "reason": p["reason"], "action": p["action"].to_dict(), "preview": p["preview"]}
                for h, p in self._pending_approvals.items()
            ],
        }
