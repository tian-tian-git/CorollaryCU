#!/usr/bin/env python3
"""EXP-E: bounded-time paired protocol on official DynaCU-Bench pages.

Uses UNMODIFIED AOI BrowserEnvironment via NightWatch DynaCUEnv actor thread,
upstream NARRATION/ACTION parser & ObservationRecord context builder, and upstream
validate_dom_result scoring. DOM prompt list and GT probe hard-disabled.
Incremental JSONL persistence + resume.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corollary_cu.capture.stream_hub import StreamHub
from corollary_cu.cognition.baselines import Stage1PixelGate, build_aoi_messages, fixed_post_wait, nightwatch_pixel_post_wait
from corollary_cu.config import MotorConfig, PerceptionConfig
from corollary_cu.envs.dynacu_adapter import DynaCUBrowserAdapter, load_external_api, scale_aoi_action
from corollary_cu.models.local_llama import LlamaCppServer
from corollary_cu.models.openai_compat import OpenAICompatModel
from corollary_cu.motor.guards import PreCommitGuard
from corollary_cu.motor.verifier import SettleDetector
from corollary_cu.perception.corollary import CorollaryEngine
from corollary_cu.perception.ocr import OcrEngine
from corollary_cu.stats import wilson_ci
from corollary_cu.types import Action, BBox, EvidenceLevel, Frame, now_ms
from PIL import Image
from types import SimpleNamespace

LLAMA_BIN = os.environ.get("COROLLARY_LLAMA_BIN", "/tmp/llama_bin_build/llama-server")
MODEL_PATH = os.environ.get("COROLLARY_QWEN_GGUF", "/tmp/models/Qwen3VL-2B-Instruct-Q4_K_M.gguf")
MMPROJ_PATH = os.environ.get("COROLLARY_QWEN_MMPROJ", "/tmp/models/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf")

DYNAMIC_IDS = ["C-E2", "D-E3", "D-M1", "E-E1", "E-E3", "F-E2", "F-M1", "J-E1", "J-E2", "J-E3"]
STATIC_IDS = ["S-E1", "S-E2", "S-E3", "S-E4", "S-E5", "S-E6"]

WALL_CAP_S = 120.0
MAX_VLM_CALLS = 25
MAX_EXECUTED_STEPS = 30
MAX_INVALIDATIONS_PER_STEP = 2
MODEL_CALL_TIMEOUT_S = 75.0
MODEL_IMAGE_W = 640
MODEL_IMAGE_H = 360
MIN_NEW_CALL_BUDGET_S = 12.0

EVIDENCE_DIR = Path("/mnt/agents/output/corollary_artifacts/evidence/dynacu")











class EpisodeStream:
    """Background screenshot grabber (instantiated at uniform 3Hz for all arms, like NightWatch stream.start())."""

    def __init__(self, adapter: DynaCUBrowserAdapter, hub: StreamHub, hz: float = 10.0):
        self.adapter = adapter
        self.hub = hub
        self.hz = hz
        self.task: Optional[asyncio.Task] = None
        self.running = False
        self.seq = 0
        self.frames_grabbed = 0
        self.grab_failures = 0

    async def start(self) -> None:
        self.hub.start_manual()
        self.running = True
        self.task = asyncio.create_task(self._loop(), name="dynacu-uniform-10hz-grabber")

    async def _loop(self) -> None:
        loop = asyncio.get_running_loop()
        next_t = loop.time()
        while self.running:
            t0 = time.perf_counter()
            try:
                f = await asyncio.to_thread(self.adapter.grab_sync)
                self.seq += 1
                f.seq = self.seq
                f.timestamp_ms = float(f.metadata.get("capture_start_ms", now_ms()))
                f.metadata["arrival_ms"] = now_ms()
                self.frames_grabbed += 1
                await self.hub.push(f)
            except Exception:
                self.grab_failures += 1
            next_t += 1.0 / self.hz
            if loop.time() - next_t > 0.3:
                next_t = loop.time()
            await asyncio.sleep(max(0.0, next_t - loop.time()))

    async def stop(self) -> None:
        self.running = False
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass


LOCAL_CKPT = Path('/tmp/corollary_results')


def _local_ckpt_path(path: Path) -> Path:
    LOCAL_CKPT.mkdir(parents=True, exist_ok=True)
    return LOCAL_CKPT / Path(path).name


def load_jsonl_keys(path: Path) -> dict[str, dict]:
    """Merge persistent /mnt mirror with local /tmp checkpoint (local wins per key)."""
    done: dict[str, dict] = {}
    for src in (Path(path), _local_ckpt_path(path)):
        try:
            if not src.exists():
                continue
            txt = src.read_text(encoding='utf-8')
        except Exception:
            continue
        for line in txt.splitlines():
            try:
                d = json.loads(line)
                if isinstance(d, dict) and 'key' in d:
                    done[d['key']] = d
            except Exception:
                continue
    return done


def append_jsonl(path: Path, rec: dict) -> None:
    """Write locally on ext4 first; mirror via write_text; NEVER raise into caller."""
    try:
        lp = _local_ckpt_path(path)
        with open(lp, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
    except Exception as e:
        print(f"[WARN] local checkpoint write failed: {type(e).__name__}: {e}", flush=True)
        try:
            Path(path).write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding='utf-8')
        except Exception:
            pass
        return
    try:
        Path(path).write_text(lp.read_text(encoding='utf-8'), encoding='utf-8')
    except Exception:
        pass


async def run_episode(srv: LlamaCppServer, adapter: DynaCUBrowserAdapter, api: Any, task: dict, arm: str, run_idx: int, progress_box: Optional[dict] = None) -> dict:
    dv0 = adapter.dom_prompt_violations
    de0 = adapter.dom_element_calls_blocked
    await adapter.reset(task, settle_s=1.0)  # NightWatch dynacu.yaml settle_after_reset_s=1.0
    adapter.env.native_wait = (arm == "fixed_aoi_2s")

    hub = StreamHub(maxlen=12)  # ~4s @3Hz; 12*2.76MB=33MB instead of 442MB (avoids mmap page-cache thrash)
    stream = EpisodeStream(adapter, hub, hz=3.0)
    await stream.start()

    client = OpenAICompatModel(srv.base_url, model="local-qwen3vl-2b", stream=True, timeout_s=120.0, propagate_cancel=True)
    gate = Stage1PixelGate((adapter.width, adapter.height), upstream_cls=api.ChangeDetector)
    cor = CorollaryEngine(PerceptionConfig())
    guard = PreCommitGuard(MotorConfig(stale_patch_max_change=0.35), tracker=None, corollary=cor)
    ocr = OcrEngine()
    settle = SettleDetector(quiet_ms=140.0, max_wait_ms=2000.0, initial_grace_ms=50.0)

    # Trajectory via upstream TrajectoryStore (official context text)
    traj = api.TrajectoryStore(context_depth=3, screenshot_history=5)
    # Wait initial fixed_aoi interval before step 1 (NightWatch fixed_aoi first_obs_wait=2.0)
    if arm == "fixed_aoi_2s":
        await asyncio.sleep(2.0)

    # Background corollary sensory watcher active for ALL run duration (only used by corollary arm decisions, same frames cost computed separately; keep cor active in corollary only and measure its CPU)
    cor_running = {"on": arm == "corollary_obs_guard"}
    last_cor_seq = {"s": 0}
    last_sig = {"s": None}
    transient_notes: deque[str] = deque(maxlen=16)
    ep_t0 = now_ms()
    last_ocr_region_t = {"t": -1e9}
    last_note_keys: dict[str, float] = {}

    async def cor_watcher_loop():
        while cor_running["on"]:
            new_f = hub.frames_since(last_cor_seq["s"])
            if new_f:
                for f in new_f[-4:]:
                    sig = cor.process(f)
                    last_sig["s"] = sig
                    last_cor_seq["s"] = max(last_cor_seq["s"], f.seq)
                    if sig.orienting_reflex or sig.exafference_frac >= 0.006:
                        # Throttled local ROI OCR on external regions -> persistent text narration (no images kept)
                        tnow = now_ms()
                        if tnow - last_ocr_region_t["t"] > 800.0 and sig.exafference_boxes:
                            last_ocr_region_t["t"] = tnow
                            try:
                                b = sig.exafference_boxes[0].expand(12, adapter.width, adapter.height)
                                lines = await ocr.read_async(f, b, single_line=False)
                                txt = " ".join(ln.text for ln in lines[:2] if ln.confidence >= 0.55).strip()[:80]
                                key = txt[:24] or str(b.to_list())
                                if txt and tnow - last_note_keys.get(key, -1e9) > 2500.0:
                                    last_note_keys[key] = tnow
                                    rel_s = (now_ms() - ep_t0) / 1000.0
                                    transient_notes.append(f"t={rel_s:.1f}s external change near ({int(b.x0)},{int(b.y0)}): '{txt}'")
                            except Exception:
                                pass
            await asyncio.sleep(0.03)

    cor_task = asyncio.create_task(cor_watcher_loop()) if cor_running["on"] else None

    # Baseline per-step segment counters
    vlm_calls = 0
    executed_steps = 0
    interrupted_calls = 0
    voided_actions = 0
    action_errors = 0
    last_action_error = ""
    model_busy_ms = 0.0
    discarded_model_ms = 0.0
    obs_overhead_ms = 0.0
    tokens_prompt = tokens_comp = tokens_cached = 0
    step_logs: list[dict[str, Any]] = []
    raw_model_texts: list[str] = []
    end_reason = "max_steps"

    def _sync_progress(last_ok: bool = False) -> None:
        if progress_box is None:
            return
        progress_box.update({
            "executed_steps": executed_steps, "vlm_calls_started": vlm_calls,
            "interrupted_calls": interrupted_calls, "voided_actions": voided_actions,
            "action_errors": action_errors, "tokens_prompt": tokens_prompt,
            "tokens_completion": tokens_comp, "tokens_cached": tokens_cached,
            "discarded_model_s": round(discarded_model_ms / 1000.0, 3), "model_busy_including_discarded_s": round((model_busy_ms + discarded_model_ms) / 1000.0, 3),
            "step_logs": list(step_logs[-40:]),
            "raw_model_texts": list(raw_model_texts[-20:]),
            "last_check_done": bool(last_ok or progress_box.get("last_check_done", False)),
        })

    obs_frame: Optional[Frame] = None
    narration_history_count = 0

    # Take initial observation per NightWatch (after first_obs_wait for fixed)
    t_o0 = now_ms()
    obs_frame = await adapter.grab()
    obs_overhead_ms += now_ms() - t_o0
    ep_clock_start = now_ms()

    # Use NightWatch epoch convention: clock starts before first obs
    t_clock0 = ep_clock_start
    last_obs_step_t = t_clock0
    start_step_records: list = []

    async def run_model_monitored(context_text: str, cur_frame: Frame) -> tuple[Optional[Any], bool]:
        """Run model call with policy-specific watcher; return (parsed_out, interrupted)."""
        nonlocal vlm_calls, model_busy_ms, discarded_model_ms, interrupted_calls, tokens_prompt, tokens_comp, tokens_cached
        vlm_calls += 1
        # Uniform 640x360 model image resolution across ALL arms (fair CPU prefill, explicit coordinate scale mapping)
        pil_model = cur_frame.to_pil().resize((MODEL_IMAGE_W, MODEL_IMAGE_H), Image.BILINEAR)
        import io as _io
        _jbuf = _io.BytesIO()
        pil_model.save(_jbuf, format="JPEG", quality=85)
        imgs = [_jbuf.getvalue()]  # bytes -> build_aoi_messages encodes as image/jpeg data URI
        ctx_model = context_text + (
            f"\n\n[MODEL INPUT IMAGE SIZE: {MODEL_IMAGE_W}x{MODEL_IMAGE_H} pixels; "
            f"give click(x, y) coordinates in that {MODEL_IMAGE_W}x{MODEL_IMAGE_H} image pixel space. "
            f"Keep NARRATION brief (under 12 words), then one ACTION.]"
        )
        msgs = build_aoi_messages(ctx_model, imgs, task["instruction"], api.NARRATION_INSTRUCTION, layout="official", pil_to_base64_fn=api.pil_to_base64)
        t_start = now_ms()
        call_task = asyncio.create_task(client.complete_messages(msgs, max_tokens=56, temperature=0.0), name=f"vlm-step-{vlm_calls}")
        interrupted = False

        if arm == "nightwatch_pixel_rules":
            # NightWatch pixel_rules: stage1 significant change vs obs_frame with last_checked dedup
            last_checked_small = None
            ref_small = cur_frame.gray(max_width=480)
            last_hub_seq = 0
            while not call_task.done():
                u = await hub.wait_new(last_hub_seq, timeout_s=0.1)
                f = hub.latest()
                if f is None:
                    break
                if u is not None:
                    last_hub_seq = u.seq
                elif f.seq <= last_hub_seq:
                    continue
                if f.timestamp_ms <= cur_frame.timestamp_ms:
                    continue
                f_small = f.gray(max_width=480)
                ch = gate.compare(ref_small, f_small)
                if not ch.significant:
                    continue
                if last_checked_small is not None and not gate.compare(last_checked_small, f_small).significant:
                    continue
                last_checked_small = f_small.copy()
                # Interrupt!
                interrupted = True
                interrupted_calls += 1
                discarded_model_ms += (now_ms() - t_start)
                call_task.cancel()
                await client.cancel_inflight()
                break

        elif arm == "corollary_obs_guard":
            # Corollary watcher interrupts on orienting reflex only (exafference, not self-motion)
            last_hub_seq = 0
            last_intr_t = -1e9
            while not call_task.done():
                u = await hub.wait_new(last_hub_seq, timeout_s=0.1)
                f = hub.latest()
                if f is None:
                    break
                if f.seq <= last_hub_seq:
                    if u is None:
                        continue
                    f = u
                last_hub_seq = f.seq
                if f.timestamp_ms <= cur_frame.timestamp_ms:
                    continue
                sig = last_sig["s"]
                if sig is not None and sig.orienting_reflex and abs(now_ms() - sig.ts_ms) < 500.0 and (now_ms() - last_intr_t > 450.0):
                    last_intr_t = now_ms()
                    interrupted = True
                    interrupted_calls += 1
                    discarded_model_ms += (now_ms() - t_start)
                    call_task.cancel()
                    await client.cancel_inflight()
                    break

        try:
            if interrupted:
                # Drain cancelled task cleanly; CancelledError (BaseException) never leaks out of cleanup
                try:
                    r = await asyncio.wait_for(call_task, timeout=1.5)
                    tokens_prompt += r.usage.prompt_tokens
                    tokens_comp += r.usage.completion_tokens
                    model_busy_ms += r.total_ms
                except asyncio.CancelledError:
                    pass
                except Exception:
                    pass
                return None, True
            rem_s = max(0.0, WALL_CAP_S - (now_ms() - t_clock0) / 1000.0)
            per_call_timeout = min(MODEL_CALL_TIMEOUT_S, max(8.0, rem_s + 8.0))
            r = await asyncio.wait_for(call_task, timeout=per_call_timeout)
            model_busy_ms += r.total_ms
            tokens_prompt += r.usage.prompt_tokens
            tokens_comp += r.usage.completion_tokens
            tokens_cached += r.usage.cached_tokens
            if r.cancelled or r.error or not r.text.strip():
                if r.error:
                    last_model_error = str(r.error)[:200]
                    raw_model_texts.append(f"[ERROR] {last_model_error}")
                return None, False
            raw_model_texts.append(r.text[:400])
            parsed = api.parse_output(r.text)
            scaled_action = scale_aoi_action(parsed.action, adapter.width / float(MODEL_IMAGE_W), adapter.height / float(MODEL_IMAGE_H))
            out = SimpleNamespace(narration=parsed.narration, action=scaled_action, raw_response=parsed.raw_response)
            return (out, r.total_ms), False
        except asyncio.CancelledError:
            # Socket already aborted synchronously by openai_compat; drain bounded and propagate cancel
            await client.cancel_inflight()
            call_task.cancel()
            try:
                await asyncio.wait_for(call_task, timeout=1.5)
            except BaseException:
                pass
            raise
        except asyncio.TimeoutError:
            await client.cancel_inflight()
            call_task.cancel()
            try:
                await asyncio.wait_for(call_task, timeout=2.0)
            except BaseException:
                pass
            model_busy_ms += (now_ms() - t_start)
            raw_model_texts.append(f"[TIMEOUT] exceeded {per_call_timeout:.1f}s")
            return None, False
        except Exception as e:
            model_busy_ms += (now_ms() - t_start)
            raw_model_texts.append(f"[EXC] {type(e).__name__}: {str(e)[:160]}")
            return None, False

    try:
        while True:
            # Bounds checked per NightWatch: max executed steps, max VLM calls, wall cap
            if executed_steps >= MAX_EXECUTED_STEPS:
                end_reason = "max_executed_steps"
                break
            if vlm_calls >= MAX_VLM_CALLS:
                end_reason = "max_vlm_calls"
                break
            wall_s = (now_ms() - t_clock0) / 1000.0
            if wall_s >= WALL_CAP_S - MIN_NEW_CALL_BUDGET_S:
                end_reason = "wall_cap"
                break
            # Check success at loop top (NightWatch checks after each step)
            try:
                ok_done = await asyncio.wait_for(adapter.check_done(), timeout=8.0)
            except Exception:
                ok_done = bool((progress_box or {}).get("last_check_done", False))
            _sync_progress(ok_done)
            if ok_done:
                end_reason = "success"
                break

            t_step0 = now_ms()
            if obs_frame is None:
                obs_frame = await adapter.grab()
            # Refresh fresh observation at start of each executed attempt (NightWatch _observe)
            if executed_steps > 0 or vlm_calls > 0:
                t_g = now_ms()
                fresh = await adapter.grab()
                obs_overhead_ms += now_ms() - t_g
                obs_frame = fresh

            # Build official context_text via upstream ObservationRecord (standard_traj_only: NO DOM elements)
            context_steps = traj.get_context(vlm_calls + 1)
            obs_rec = api.ObservationRecord(
                step_id=executed_steps + 1,
                context_steps=context_steps,
                current_audio_text="",
                current_audio_context="",
                keyframes=[],
                post_action_screenshot=obs_frame.to_pil(),
                task_instruction=task["instruction"],
            )
            context_text = obs_rec.to_prompt_text()
            if arm == "corollary_obs_guard" and transient_notes:
                recent_notes = list(transient_notes)[-8:]
                context_text += "\n\n[LOCAL WATCHER — external visual events since earlier steps (text summaries)]\n  " + "\n  ".join(recent_notes)
            if last_action_error:
                context_text += (
                    f"\n\n[ACTION ERROR — previous action failed]\n"
                    f"  Error: {last_action_error}\n"
                    f"  Try a different action. Use click(x, y) with pixel "
                    f"coordinates. To type text, use type(\"text\") or "
                    f"click the input first then type(\"text\")."
                )
                last_action_error = ""

            # Inner loop handles interrupt / void (does not increment executed_steps, bounded max_invalidations)
            step_voids = 0
            executed_this_step = False
            attempt_info: dict[str, Any] = {}
            while True:
                if vlm_calls >= MAX_VLM_CALLS or (now_ms() - t_clock0) / 1000.0 >= WALL_CAP_S - MIN_NEW_CALL_BUDGET_S:
                    break
                res, interrupted = await run_model_monitored(context_text, obs_frame)
                if interrupted:
                    # Re-observe immediately on fresh current frame (discarded reasoning not added to trajectory)
                    obs_frame = await adapter.grab()
                    continue
                if res is None:
                    # Model error or timeout -> record action error feedback, count one failed planner turn as an executed step (keeps livelock impossible)
                    action_errors += 1
                    last_action_error = "Model call failed or timed out. Return NARRATION and one ACTION quickly."
                    # Still count as a step attempt to avoid infinite failures consuming all budget invisibly
                    executed_steps += 1
                    step_logs.append({"step": executed_steps, "outcome": "model_error_or_timeout", "wall_ms": round(now_ms() - t_step0, 1)})
                    executed_this_step = True
                    break

                cu_out, model_ms = res
                action_str = cu_out.action
                narration = cu_out.narration

                # Pre-dispatch guard / void check
                void_this = False
                void_reason = ""
                live_f = await adapter.grab()
                obs_for_check = obs_frame
                if arm == "nightwatch_pixel_rules":
                    act_parsed = api.parse_aoi_action(action_str)
                    # Rebuild minimal Action for pixel_void_rule using act_parsed fields
                    kind_p = getattr(act_parsed, "kind", "")
                    if kind_p in ("click", "double_click") and getattr(act_parsed, "x", None) is not None:
                        a_tmp = Action("click", x=float(act_parsed.x), y=float(act_parsed.y))
                        do_v, frac = await guard.pixel_void_rule(a_tmp, obs_for_check, live_f, stale_px=0.05, target_half=80)
                        void_this = do_v
                        void_reason = f"pixel_target_changed:{frac:.3f}" if do_v else ""
                elif arm == "corollary_obs_guard":
                    act_parsed = api.parse_aoi_action(action_str)
                    kind_p = getattr(act_parsed, "kind", "")
                    if kind_p in ("click", "double_click") and getattr(act_parsed, "x", None) is not None:
                        a_tmp = Action("click", x=float(act_parsed.x), y=float(act_parsed.y), decision_ts_ms=now_ms())
                        gd = await guard.check(a_tmp, live_f, reference_frame=obs_for_check, use_motion_compensation=True, use_candidate_rebind=False, stale_threshold=0.35)
                        void_this = not gd.allowed
                        void_reason = gd.reason if void_this else ""

                if void_this and step_voids < MAX_INVALIDATIONS_PER_STEP:
                    step_voids += 1
                    voided_actions += 1
                    # Discard generation & re-observe on live_f (NightWatch discard step on invalidation)
                    discarded_model_ms += model_ms
                    obs_frame = live_f
                    context_steps2 = traj.get_context(vlm_calls + 1)
                    obs_rec2 = api.ObservationRecord(
                        step_id=executed_steps + 1, context_steps=context_steps2,
                        current_audio_text="", current_audio_context="", keyframes=[],
                        post_action_screenshot=live_f.to_pil(), task_instruction=task["instruction"],
                    )
                    context_text = obs_rec2.to_prompt_text()
                    if arm == "corollary_obs_guard" and transient_notes:
                        context_text += "\n\n[LOCAL WATCHER — external visual events]\n  " + "\n  ".join(list(transient_notes)[-8:])
                    continue

                # Execute action via UNMODIFIED AOI action grammar & BrowserEnvironment (verifier GT never passed)
                pre_act_f = obs_frame
                if action_str.strip().lower().startswith("done"):
                    # Model signals done -> break like NightWatch (done flag)
                    traj.append(
                        step_id=executed_steps + 1, step_start_time=(t_step0 - t_clock0) / 1000.0,
                        step_end_time=(now_ms() - t_clock0) / 1000.0, audio_text="", audio_context="",
                        visual_narration=narration, action=action_str, n_keyframes=0, audio_model_called=False,
                    )
                    end_reason = "model_done_signal"
                    executed_this_step = True
                    executed_steps += 1
                    step_logs.append({"step": executed_steps, "action": action_str[:120], "narration": narration[:140], "model_ms": round(model_ms, 1), "outcome": "model_done"})
                    break

                act_parsed = api.parse_aoi_action(action_str)
                act_kind = getattr(act_parsed, "kind", "") or ""
                exec_res = await adapter.execute(action_str)
                if not exec_res.get("ok", True) and exec_res.get("error"):
                    action_errors += 1
                    last_action_error = str(exec_res.get("error"))[:240]

                traj.append(
                    step_id=executed_steps + 1, step_start_time=(t_step0 - t_clock0) / 1000.0,
                    step_end_time=(now_ms() - t_clock0) / 1000.0, audio_text="", audio_context="",
                    visual_narration=narration, action=action_str, n_keyframes=0, audio_model_called=False,
                )
                executed_steps += 1
                executed_this_step = True

                # Post-action wait (verifier checked after it)
                if arm == "fixed_aoi_2s":
                    rem_post = max(0.2, min(2.0, WALL_CAP_S - (now_ms() - t_clock0) / 1000.0))
                    await fixed_post_wait(rem_post, action_kind=act_kind)
                    post_reason = "fixed_2s"
                elif arm == "nightwatch_pixel_rules":
                    post_reason, _ = await nightwatch_pixel_post_wait(
                        hub, pre_act_f, action_kind=act_kind, gate=gate,
                        quiet_s=0.6, no_effect_timeout_s=0.6, max_wait_s=min(10.0, max(0.2, WALL_CAP_S - (now_ms() - t_clock0) / 1000.0)),
                        wait_action_s=3.0,
                    )
                else:
                    # Corollary exafference-aware wake: bounded, event-driven (no 2s fixed sleep)
                    ec0 = int(cor.stats.get("external_change_events", 0))
                    t_w0 = now_ms()

                    async def sample_fn():
                        f = hub.latest()
                        has_new = bool(f and f.seq > pre_act_f.seq)
                        el = now_ms() - t_w0
                        changed = int(cor.stats.get("external_change_events", 0)) > ec0
                        if act_kind == "wait":
                            # Explicit wait action: wake early on orienting reflex else bounded 1.6s
                            if last_sig["s"] and last_sig["s"].orienting_reflex and el > 150.0:
                                return has_new, 999.0
                            return has_new, max(0.0, el - 1600.0)
                        if not changed:
                            return has_new, max(0.0, el - 200.0)
                        quiet_ms = max(0.0, now_ms() - cor.last_external_change_ms)
                        return has_new, quiet_ms

                    rep = await settle.wait(sample_fn, max_wait_ms=(1700.0 if act_kind == "wait" else 2000.0), quiet_ms=140.0)
                    post_reason = rep.reason

                # Screenshot after settle for next loop
                obs_frame = await adapter.grab()
                step_logs.append({
                    "step": executed_steps, "action": action_str[:140], "narration": narration[:140],
                    "model_ms": round(model_ms, 1), "post_wait_ms": round(now_ms() - t_step0 - model_ms, 1),
                    "post_reason": post_reason, "exec_ok": bool(exec_res.get("ok", True)),
                    "voids_before_exec": step_voids,
                })
                _sync_progress()
                break  # end inner void loop

            if end_reason == "model_done_signal":
                break
            if vlm_calls >= MAX_VLM_CALLS and not executed_this_step:
                end_reason = "max_vlm_calls"
                break
            if (now_ms() - t_clock0) / 1000.0 >= WALL_CAP_S and not executed_this_step:
                end_reason = "wall_cap"
                break
            if executed_steps >= MAX_EXECUTED_STEPS and not end_reason.startswith("wall_cap"):
                # loop top will set max_executed_steps and check success once more
                pass
            # Early break if end_reason set by inner break on budget and loop hasn't executed
            if not executed_this_step and end_reason in ("max_vlm_calls", "wall_cap"):
                break

        # Final authoritative check (bounded, never hangs)
        try:
            final_ok = await asyncio.wait_for(adapter.check_done(), timeout=8.0)
        except Exception:
            final_ok = bool((progress_box or {}).get("last_check_done", False))
        _sync_progress(final_ok)
        success = bool(final_ok)
        if final_ok:
            end_reason = "success"
        elif end_reason == "max_executed_steps" and executed_steps < MAX_EXECUTED_STEPS:
            end_reason = "budget_exhausted"
    except asyncio.CancelledError:
        end_reason = "cancelled_outer"
        success = False
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        end_reason = f"exception:{type(e).__name__}"
        success = False
    finally:
        cor_running["on"] = False
        if cor_task is not None:
            cor_task.cancel()
            try:
                await asyncio.wait_for(cor_task, timeout=1.5)
            except BaseException:
                pass
        try:
            await asyncio.wait_for(stream.stop(), timeout=4.0)
        except BaseException:
            pass
        try:
            await asyncio.wait_for(client.close(), timeout=3.0)
        except BaseException:
            pass

    wall_s = (now_ms() - ep_t0) / 1000.0
    # Save start/last screenshot evidence for independent audit (last frame in obs_frame)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    shot_path = EVIDENCE_DIR / f"{task['id']}_{arm}.jpg"
    try:
        if obs_frame is not None:
            obs_frame.to_pil().save(shot_path, quality=85)
    except Exception:
        shot_path = None

    # Do NOT leak verifier ground-truth string into context; save only binary check result & end reason
    return {
        "key": f"{run_idx}::{task['id']}::{arm}",
        "task_id": task["id"], "subset": "static" if task["id"].startswith("S-") else "dynamic",
        "category": task.get("_domain", ""), "difficulty": task.get("difficulty", ""),
        "arm": arm, "run_idx": run_idx,
        "success": success, "end_reason": end_reason,
        "executed_steps": executed_steps, "vlm_calls_started": vlm_calls,
        "interrupted_calls": interrupted_calls, "voided_actions": voided_actions,
        "action_errors": action_errors,
        "wall_time_s": round(wall_s, 3), "non_reasoning_s": round(max(0.0, wall_s * 1000.0 - model_busy_ms) / 1000.0, 3),
        "discarded_model_s": round(discarded_model_ms / 1000.0, 3), "model_busy_including_discarded_s": round((model_busy_ms + discarded_model_ms) / 1000.0, 3),
        "tokens_prompt": tokens_prompt, "tokens_completion": tokens_comp, "tokens_cached": tokens_cached,
        "dom_prompt_violations": adapter.dom_prompt_violations - dv0,
        "dom_element_calls_blocked": adapter.dom_element_calls_blocked - de0,
        "wall_cap_s": WALL_CAP_S, "model_image_size": [MODEL_IMAGE_W, MODEL_IMAGE_H],
        "page_viewport_size": [adapter.width, adapter.height],
        "raw_model_texts": raw_model_texts[:20],
        "step_logs": step_logs[:40],
        "final_screenshot_path": str(shot_path) if shot_path else None,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


async def main_async():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--aoi-dir", default=os.environ.get("COROLLARY_AOI_DIR", "/tmp/aoi"))
    ap.add_argument("--nw-dir", default=os.environ.get("COROLLARY_NW_DIR", "/tmp/nightwatch"))
    global WALL_CAP_S
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--wall-cap-s", type=float, default=None)
    ap.add_argument("--max-dynamic", type=int, default=None, help="Take first K of pre-specified DYNAMIC_IDS (equal across all arms)")
    ap.add_argument("--max-static", type=int, default=None, help="Take first K of pre-specified STATIC_IDS (equal across all arms)")
    args = ap.parse_args()
    if args.wall_cap_s is not None:
        WALL_CAP_S = float(args.wall_cap_s)
    elif args.smoke:
        WALL_CAP_S = 60.0

    out_dir = ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / ("exp_e_dynacu_raw_smoke.jsonl" if args.smoke else "exp_e_dynacu_raw.jsonl")
    done = {
        k: v for k, v in load_jsonl_keys(jsonl_path).items()
        if v.get("end_reason") not in ("cancelled_outer",)
        and not str(v.get("end_reason", "")).startswith("exception:")
        and int(v.get("vlm_calls_started") or 0) > 0
    }

    api = load_external_api(args.aoi_dir, args.nw_dir)
    all_tasks = api.load_tasks({"subset": "visual"}) + api.load_tasks({"subset": "static"})
    dyn_map = {t["id"]: t for t in all_tasks}
    dyn_selected = [dyn_map[i] for i in DYNAMIC_IDS if i in dyn_map]
    st_selected = [dyn_map[i] for i in STATIC_IDS if i in dyn_map]
    if not args.smoke and args.max_dynamic is not None:
        dyn_selected = dyn_selected[:args.max_dynamic]
    if not args.smoke and args.max_static is not None:
        st_selected = st_selected[:args.max_static]
    assert all(i in dyn_map for i in DYNAMIC_IDS), f"Missing dynamic IDs"
    assert all(i in dyn_map for i in STATIC_IDS), f"Missing static IDs"
    assert all(t["eval_type"] == "dom" for t in dyn_selected + st_selected), "Selected tasks must all be DOM-verified"

    adapter = DynaCUBrowserAdapter(api)
    srv = LlamaCppServer(
        LLAMA_BIN, MODEL_PATH, MMPROJ_PATH, ctx_size=4096, threads=2,
        extra_args=["-b", "2048", "-ub", "2048", "--reasoning-budget", "0", "-np", "1", "--cache-ram", "0", "--ctx-checkpoints", "0"],
        log_path="/tmp/exp_e_llama.log",
    )

    try:
        async with srv:
            print("EXP-E llama-server healthy", srv.base_url, flush=True)
            jobs: list[tuple[dict, str, int]] = []
            dyn_arms = ["fixed_aoi_2s", "nightwatch_pixel_rules", "corollary_obs_guard"]
            st_arms = ["fixed_aoi_2s", "corollary_obs_guard"]
            if args.smoke:
                dyn_small = dyn_selected[:2]
                for t in dyn_small:
                    for a in dyn_arms:
                        jobs.append((t, a, 0))
            else:
                for rep in range(args.repeats):
                    # Fixed interleaved order by task so all 3 arms on a task run close in time (blocks sharing API/model state)
                    for t in dyn_selected:
                        for a in dyn_arms:
                            jobs.append((t, a, rep))
                    for t in st_selected:
                        for a in st_arms:
                            jobs.append((t, a, rep))

            infra_retries: dict[str, int] = {}
            for i, (t, arm, rep) in enumerate(jobs):
                run_idx = rep
                key = f"{run_idx}::{t['id']}::{arm}"
                if key in done:
                    continue
                t0 = time.perf_counter()
                print(f"EXP_E [{i+1}/{len(jobs)}] START {t['id']} {arm}", flush=True)
                pbox: dict = {}
                try:
                    rec = await asyncio.wait_for(run_episode(srv, adapter, api, t, arm, run_idx, pbox), timeout=WALL_CAP_S + 45.0)
                except asyncio.TimeoutError:
                    # Preserve REAL measured work from progress_box (never overwrite with synthetic zeros)
                    rec = {
                        "key": key, "task_id": t["id"], "subset": "static" if t["id"].startswith("S-") else "dynamic",
                        "arm": arm, "run_idx": run_idx, "success": bool(pbox.get("last_check_done", False)),
                        "end_reason": "harness_outer_timeout", "wall_time_s": float(WALL_CAP_S) + 45.0,
                        "wall_cap_s": WALL_CAP_S, "non_reasoning_s": 0.0,
                        "executed_steps": int(pbox.get("executed_steps", 0)),
                        "vlm_calls_started": int(pbox.get("vlm_calls_started", 0)),
                        "interrupted_calls": int(pbox.get("interrupted_calls", 0)),
                        "voided_actions": int(pbox.get("voided_actions", 0)),
                        "action_errors": int(pbox.get("action_errors", 0)),
                        "tokens_prompt": int(pbox.get("tokens_prompt", 0)),
                        "tokens_completion": int(pbox.get("tokens_completion", 0)),
                        "tokens_cached": int(pbox.get("tokens_cached", 0)),
                        "discarded_model_s": float(pbox.get("discarded_model_s", 0.0)),
                        "dom_prompt_violations": 0,
                        "step_logs": pbox.get("step_logs", [])[:40],
                        "raw_model_texts": pbox.get("raw_model_texts", [])[:20],
                    }
                append_jsonl(jsonl_path, rec)
                is_infra_bad = (rec.get("end_reason") in ("cancelled_outer",)
                                or str(rec.get("end_reason", "")).startswith("exception:")
                                or int(rec.get("vlm_calls_started") or 0) == 0)
                if is_infra_bad:
                    infra_retries[key] = infra_retries.get(key, 0) + 1
                    if infra_retries[key] < 2:
                        print(f"EXP_E {key} infra-level incomplete (reason={rec.get('end_reason')}), scheduling ONE clean retry", flush=True)
                        continue
                    done[key] = rec  # after 2 infra attempts, record as failure in ITT with reason
                else:
                    done[key] = rec
                print(f"EXP_E DONE {t['id']} {arm:24s} success={int(rec['success'])} steps={rec.get('executed_steps')} vlm={rec.get('vlm_calls_started')} int={rec.get('interrupted_calls')} void={rec.get('voided_actions')} wall={rec['wall_time_s']:.1f}s nonre={rec.get('non_reasoning_s',0):.1f}s reason={rec['end_reason']} dom_viol={rec.get('dom_prompt_violations')}", flush=True)
    finally:
        adapter.close_sync()

    all_latest = list(load_jsonl_keys(jsonl_path).values())
    bad = [r for r in all_latest if r.get("end_reason") in ("cancelled_outer",) or str(r.get("end_reason", "")).startswith("exception:") or int(r.get("vlm_calls_started") or 0) == 0]
    recs = [r for r in all_latest if r not in bad]
    # Include final infra-failed jobs after retries in ITT denominator as failures (they remain in all_latest)
    for b in bad:
        if not any(r["key"] == b["key"] for r in recs):
            recs.append({**b, "success": False})
    summarize_e(recs, args.smoke, out_dir, infra_failed_keys=[b["key"] for b in bad])


def summarize_e(recs: list[dict], smoke: bool, out_dir: Path, infra_failed_keys: list[str] | None = None) -> None:
    def block(rows: list[dict]) -> dict[str, Any]:
        if not rows:
            return {}
        n = len(rows)
        k = sum(1 for r in rows if r["success"])
        lo, hi = wilson_ci(k, n)
        return {
            "success_k": k, "success_n": n, "success_rate": k / n if n else 0.0, "wilson95": [lo, hi],
            "mean_wall_s": float(np.mean([r["wall_time_s"] for r in rows])),
            "mean_non_reasoning_s": float(np.mean([r.get("non_reasoning_s", 0.0) for r in rows])),
            "mean_executed_steps": float(np.mean([r.get("executed_steps", 0) for r in rows])),
            "mean_vlm_calls": float(np.mean([r.get("vlm_calls_started", 0) for r in rows])),
            "mean_interrupted_calls": float(np.mean([r.get("interrupted_calls", 0) for r in rows])),
            "mean_voided_actions": float(np.mean([r.get("voided_actions", 0) for r in rows])),
            "mean_prompt_tokens": float(np.mean([r.get("tokens_prompt", 0) for r in rows])),
            "dom_prompt_violations_total": sum(int(r.get("dom_prompt_violations", 0)) for r in rows),
            "harness_outer_timeout_count": sum(1 for r in rows if r.get("end_reason") == "harness_outer_timeout"),
        }

    summary: dict[str, Any] = {
        "protocol": f"DynaCU bounded-time paired (uniform cap {WALL_CAP_S:.0f}s on every arm (outer harness hard timeout at WALL_CAP_S+45s), model input resized uniformly to {MODEL_IMAGE_W}x{MODEL_IMAGE_H} mapped back to page viewport, max {MAX_VLM_CALLS} VLM calls, max {MAX_EXECUTED_STEPS} executed steps, screenshot-only standard_traj_only, official AOI env/action/scorer, DOM prompt locked out)",
        "wall_cap_s": WALL_CAP_S,
        "smoke": smoke,
        "infra_failed_keys_recorded_as_failures": sorted(set(infra_failed_keys or [])),
        "harness_outer_timeout_keys": [r["key"] for r in recs if r.get("end_reason") == "harness_outer_timeout"],
        "dynamic": {}, "static": {},
    }
    for sub, arms in (("dynamic", ["fixed_aoi_2s", "nightwatch_pixel_rules", "corollary_obs_guard"]), ("static", ["fixed_aoi_2s", "corollary_obs_guard"])):
        sub_rows = [r for r in recs if r["subset"] == sub]
        for a in arms:
            summary[sub][a] = block([r for r in sub_rows if r["arm"] == a])

    # Paired task-level win/loss counts on matched tasks
    dyn_ids = sorted({r["task_id"] for r in recs if r["subset"] == "dynamic"})
    by = {(r["task_id"], r["arm"]): r["success"] for r in recs if r["subset"] == "dynamic" and r["run_idx"] == 0}
    summary["paired_dynamic_first_repeat"] = {}
    for a in ("fixed_aoi_2s", "nightwatch_pixel_rules"):
        pair = [(by[(t, a)], by[(t, "corollary_obs_guard")]) for t in dyn_ids if (t, a) in by and (t, "corollary_obs_guard") in by]
        from corollary_cu.stats import mcnemar_exact
        summary["paired_dynamic_first_repeat"][f"{a}_vs_corollary"] = {"n_pairs": len(pair), **mcnemar_exact([p[0] for p in pair], [p[1] for p in pair])}

    (out_dir / ("exp_e_dynacu_bounded" + ("_smoke" if smoke else "") + ".json")).write_text(json.dumps({"summary": summary}, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main_async())
