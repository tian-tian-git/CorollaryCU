from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal, Optional

from ..safety import RiskClassifier
from ..types import Action, BBox, Candidate, Frame, Point, RiskClass, now_ms
from ..perception.tracker import CandidateTracker, text_similarity


@dataclass(slots=True)
class GuardSpec:
    kind: str = "element_present"  # element_present | text_present | region_stable | modal_absent | always
    query: str = ""
    cid: str = ""
    region: Optional[BBox] = None
    max_change: float = 0.25
    max_drift_px: float = 90.0
    min_score: float = 0.65

    VALID = frozenset({"element_present", "text_present", "region_stable", "modal_absent", "always"})

    def evaluate(
        self,
        frame: Frame,
        candidates: list[Candidate],
        modal_open: bool = False,
        reference_region_patch: Optional[str] = None,
    ) -> tuple[bool, str]:
        if self.kind not in self.VALID:
            return False, f"unknown_guard:{self.kind}"
        if self.kind == "modal_absent":
            return (not modal_open), ("no_modal" if not modal_open else "modal_blocking")
        if self.kind == "always":
            return True, "always_guard"
        if self.kind in ("element_present", "text_present"):
            if self.cid:
                for c in candidates:
                    if c.cid == self.cid and c.visible and c.enabled:
                        if self.query and text_similarity(self.query, c.label) < self.min_score:
                            return False, "cid_label_mismatch"
                        return True, "cid_present"
                return False, "cid_missing"
            best = 0.0
            for c in candidates:
                if c.visible and c.enabled and c.label:
                    best = max(best, text_similarity(self.query, c.label))
            return (best >= self.min_score), (f"text_score:{best:.2f}" if best >= self.min_score else f"text_not_found:{best:.2f}")
        if self.kind == "region_stable":
            reg = self.region
            if reg is None:
                return False, "region_missing"
            fp = frame.fingerprint(reg)
            if reference_region_patch is None:
                return True, "no_reference_fp"
            # Hex perceptual hashes -> bit hamming similarity
            try:
                n = min(len(fp), len(reference_region_patch))
                diff_bits = sum((int(fp[i], 16) ^ int(reference_region_patch[i], 16)).bit_count() for i in range(n))
                max_bits = max(1, n * 4)
                sim = 1.0 - diff_bits / max_bits
                return sim >= (1.0 - self.max_change), f"patch_sim:{sim:.3f}"
            except Exception:
                return False, "fp_parse_error"
        return False, "unhandled"


@dataclass(slots=True)
class ParamSource:
    mode: str = "candidate"  # candidate | text_anchor | fixed_point
    cid: str = ""
    text_query: str = ""
    x: float = 0.0
    y: float = 0.0
    offset_x: float = 0.0
    offset_y: float = 0.0

    def resolve(self, tracker: CandidateTracker, now_ms: float, lookahead_ms: float = 0.0) -> tuple[Optional[Point], Optional[str], str]:
        if self.mode == "fixed_point":
            return Point(self.x, self.y), None, "fixed_point"
        if self.mode == "candidate" and self.cid:
            c = tracker.get(self.cid, now_ms, lookahead_ms)
            if c is not None and c.visible and c.enabled:
                return Point(c.bbox.center.x + self.offset_x, c.bbox.center.y + self.offset_y), c.cid, "track_live"
            return None, None, "candidate_missing"
        if self.mode == "text_anchor" and self.text_query:
            hits = tracker.search(self.text_query, now_ms, limit=1)
            if hits and hits[0][1] >= 0.65:
                c = hits[0][0]
                cp = c.predicted_bbox(min(lookahead_ms, 400.0)).center
                return Point(cp.x + self.offset_x, cp.y + self.offset_y), c.cid, "text_anchor_live"
            return None, None, "text_anchor_missing"
        return None, None, "param_source_unresolved"


@dataclass(slots=True)
class BranchNode:
    branch_id: str
    description: str
    guard: GuardSpec
    action: Action
    param_source: Optional[ParamSource] = None
    deadline_ms: float = 1200.0
    risk: RiskClass = RiskClass.REVERSIBLE
    next_branch_id: Optional[str] = None
    confidence: float = 0.8
    postcondition_query: str = ""
    postcondition_absent: bool = False
    reference_fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        g: dict[str, Any] = {
            "kind": self.guard.kind, "query": self.guard.query, "cid": self.guard.cid,
            "max_change": self.guard.max_change, "max_drift_px": self.guard.max_drift_px, "min_score": self.guard.min_score,
        }
        if self.guard.region is not None:
            g["region"] = self.guard.region.to_list()
        p = None
        if self.param_source is not None:
            ps = self.param_source
            p = {"mode": ps.mode, "cid": ps.cid, "text_query": ps.text_query, "x": ps.x, "y": ps.y, "offset_x": ps.offset_x, "offset_y": ps.offset_y}
        return {
            "branch_id": self.branch_id, "description": self.description, "guard": g,
            "action": self.action.to_dict(), "param_source": p, "deadline_ms": self.deadline_ms,
            "risk": self.risk.value, "next_branch_id": self.next_branch_id, "confidence": self.confidence,
            "postcondition_query": self.postcondition_query, "postcondition_absent": self.postcondition_absent,
            "reference_fingerprint": self.reference_fingerprint,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BranchNode":
        gd = d.get("guard") or {}
        reg = gd.get("region")
        guard = GuardSpec(
            kind=gd.get("kind", "element_present"), query=gd.get("query", ""), cid=gd.get("cid", ""),
            region=BBox.from_iter(reg) if reg else None, max_change=float(gd.get("max_change", 0.25)),
            max_drift_px=float(gd.get("max_drift_px", 90.0)), min_score=float(gd.get("min_score", 0.65)),
        )
        pd = d.get("param_source")
        param = ParamSource(**{k: pd[k] for k in ("mode", "cid", "text_query", "x", "y", "offset_x", "offset_y") if k in pd}) if isinstance(pd, dict) else None
        ad = dict(d.get("action") or {})
        if "cid" not in ad and param and param.cid:
            ad["cid"] = param.cid
        action = Action.from_dict(ad)
        risk = RiskClass(d.get("risk", action.risk.value))
        return cls(
            branch_id=str(d["branch_id"]), description=str(d.get("description", "")),
            guard=guard, action=action, param_source=param,
            deadline_ms=float(d.get("deadline_ms", 1200.0)), risk=risk,
            next_branch_id=d.get("next_branch_id"), confidence=float(d.get("confidence", 0.8)),
            postcondition_query=str(d.get("postcondition_query", "")),
            postcondition_absent=bool(d.get("postcondition_absent", False)),
            reference_fingerprint=str(d.get("reference_fingerprint", "")),
        )


@dataclass(slots=True)
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    coverage_ms: float = 0.0


@dataclass
class ContingencyGraph:
    nodes: list[BranchNode]
    cover_ms: float = 3000.0
    graph_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    version: int = 1
    goal: str = ""
    created_ms: float = field(default_factory=now_ms)
    planner_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id, "version": self.version, "goal": self.goal,
            "cover_ms": self.cover_ms, "created_ms": self.created_ms,
            "planner_latency_ms": self.planner_latency_ms,
            "nodes": [n.to_dict() for n in self.nodes],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ContingencyGraph":
        nodes = [BranchNode.from_dict(x) for x in (d.get("nodes") or [])]
        return cls(
            nodes=nodes, cover_ms=float(d.get("cover_ms", 3000.0)),
            graph_id=str(d.get("graph_id") or uuid.uuid4().hex[:10]),
            version=int(d.get("version", 1)), goal=str(d.get("goal", "")),
            created_ms=float(d.get("created_ms") or now_ms()),
            planner_latency_ms=float(d.get("planner_latency_ms") or 0.0),
        )

    def get(self, bid: str) -> Optional[BranchNode]:
        return next((n for n in self.nodes if n.branch_id == bid), None)

    def validate(
        self,
        max_nodes: int = 8,
        max_depth: int = 2,
        min_cover_ms: float = 0.0,
        allow_irreversible: bool = False,
    ) -> ValidationResult:
        errors: list[str] = []
        risk_clf = RiskClassifier()
        if not (1 <= len(self.nodes) <= max_nodes):
            errors.append(f"node_count_out_of_bounds:{len(self.nodes)}")
        ids = [n.branch_id for n in self.nodes]
        if len(set(ids)) != len(ids):
            errors.append("duplicate_branch_ids")
        if "NONE" in ids:
            errors.append("branch_id_NONE_reserved_for_abstention")
        for n in self.nodes:
            if not n.guard or n.guard.kind not in GuardSpec.VALID:
                errors.append(f"{n.branch_id}:invalid_guard")
            if not n.description.strip():
                errors.append(f"{n.branch_id}:missing_description")
            if n.action.kind not in Action.VALID_KINDS or n.action.kind in ("done", "abort"):
                if n.action.kind not in ("done", "abort"):
                    errors.append(f"{n.branch_id}:invalid_action:{n.action.kind}")
            if n.deadline_ms <= 0 or n.deadline_ms > max(10_000.0, self.cover_ms * 2):
                errors.append(f"{n.branch_id}:invalid_deadline")
            inferred = risk_clf.classify(n.action, n.description)
            if risk_clf.classify(Action.from_dict({**n.action.to_dict(), "risk": "reversible"}), n.description).value != inferred.value:
                pass
            if not allow_irreversible and n.risk == RiskClass.IRREVERSIBLE:
                errors.append(f"{n.branch_id}:irreversible_branch_forbidden")
            if risk_clf.classify(n.action, n.description) in (RiskClass.IRREVERSIBLE, RiskClass.EXTERNAL_WRITE) and n.guard.kind == "always":
                errors.append(f"{n.branch_id}:consequential_action_with_always_guard")
            # Model cannot lie risk downward vs inferred label/text risk
            labels = [n.description, n.action.text]
            if n.param_source:
                labels.append(n.param_source.text_query)
            for lbl in labels:
                if risk_clf.classify(Action(kind="click", text=lbl), lbl) in (RiskClass.IRREVERSIBLE, RiskClass.EXTERNAL_WRITE) and n.risk == RiskClass.REVERSIBLE:
                    errors.append(f"{n.branch_id}:underdeclared_risk")
                    break

        # Cycle and depth check on explicit next_branch_id chain
        id_map = {n.branch_id: n for n in self.nodes}
        max_seen_depth = 0
        for start in ids:
            seen: set[str] = set()
            cur: Optional[str] = start
            depth = 0
            while cur is not None:
                if cur in seen:
                    errors.append(f"cycle_detected:{start}")
                    break
                seen.add(cur)
                depth += 1
                node = id_map.get(cur)
                if node is None:
                    errors.append(f"dangling_successor:{start}->{cur}")
                    break
                if depth > max_depth + 1:
                    errors.append(f"depth_exceeded:{start}")
                    break
                cur = node.next_branch_id
            max_seen_depth = max(max_seen_depth, depth)

        if self.cover_ms < min_cover_ms:
            errors.append(f"coverage_insufficient:{self.cover_ms:.0f}<{min_cover_ms:.0f}")
        return ValidationResult(not errors, sorted(set(errors)), min(float(self.cover_ms), max(0.0, float(self.cover_ms))))


@dataclass
class RuntimeBranchState:
    node: BranchNode
    armed_ms: float
    triggered_ms: Optional[float] = None
    eligible: bool = True
    fired: bool = False
    success_count: int = 0


class ContingencyRuntime:
    """Runtime manager for one active graph + background refresh with atomic swap."""

    def __init__(
        self,
        min_guard_conf: float = 0.45,
        coverage_margin_ms: float = 400.0,
        max_nodes: int = 8,
        max_depth: int = 2,
    ):
        self.graph: Optional[ContingencyGraph] = None
        self.states: dict[str, RuntimeBranchState] = {}
        self.armed_seq: Optional[int] = None
        self.eligible_ids: set[str] = set()
        self.min_guard_conf = min_guard_conf
        self.coverage_margin_ms = coverage_margin_ms
        self.max_nodes = max_nodes
        self.max_depth = max_depth
        self._lock = asyncio.Lock()
        self._refresh_task: Optional[asyncio.Task] = None
        self.stats = {
            "graphs_validated": 0, "graphs_rejected": 0, "local_hits": 0, "router_hits": 0,
            "abstains": 0, "suppressed_late": 0, "suppressed_guard_recheck": 0,
            "async_refreshes": 0, "async_swaps": 0, "async_refresh_aborted": 0,
        }

    @property
    def min_cover_ms_required(self) -> float:
        p95 = 0.0
        if self.graph and self.graph.planner_latency_ms > 0:
            p95 = self.graph.planner_latency_ms * 1.25
        return max(1200.0, p95) + self.coverage_margin_ms

    def arm(self, graph: ContingencyGraph, seq: int, planner_p95_ms: float = 0.0) -> ValidationResult:
        min_cov = max(1200.0, planner_p95_ms + self.coverage_margin_ms)
        vr = graph.validate(self.max_nodes, self.max_depth, min_cover_ms=min_cov)
        self.stats["graphs_validated" if vr.valid else "graphs_rejected"] += 1
        if not vr.valid:
            return vr
        self.graph = graph
        t = now_ms()
        self.armed_seq = seq
        # Root eligible = nodes that are not successors of another node (depth-0 roots)
        successor_ids = {n.next_branch_id for n in graph.nodes if n.next_branch_id}
        self.eligible_ids = {n.branch_id for n in graph.nodes if n.branch_id not in successor_ids}
        if not self.eligible_ids:
            self.eligible_ids = {graph.nodes[0].branch_id}
        self.states = {n.branch_id: RuntimeBranchState(n, t) for n in graph.nodes}
        return vr

    def expired(self, t_ms: Optional[float] = None) -> bool:
        if self.graph is None:
            return True
        t = t_ms or now_ms()
        return t > self.graph.created_ms + self.graph.cover_ms

    def local_route(self, frame: Frame, candidates: list[Candidate], modal_open: bool = False) -> tuple[Optional[BranchNode], str]:
        """Zero-model guard routing when exactly one branch guard passes unambiguously."""
        if self.graph is None or self.expired(frame.timestamp_ms):
            return None, "expired_or_empty"
        t = now_ms()
        matches: list[BranchNode] = []
        for bid in sorted(self.eligible_ids):
            st = self.states.get(bid)
            if not st or st.fired or not st.eligible:
                continue
            ok, _ = st.node.guard.evaluate(frame, candidates, modal_open, st.node.reference_fingerprint)
            if ok:
                matches.append(st.node)
        if len(matches) == 1:
            n = matches[0]
            # Disambiguate branches with identical trivial guards ("always" or same query)
            self.stats["local_hits"] += 1
            return n, "unique_local_guard"
        if len(matches) > 1:
            # Break tie by declared planner confidence margin if decisive
            matches.sort(key=lambda n: n.confidence, reverse=True)
            if matches[0].confidence - matches[1].confidence >= 0.2 and matches[0].confidence >= 0.75:
                self.stats["local_hits"] += 1
                return matches[0], "local_guard_confidence_margin"
            return None, f"ambiguous_local:{len(matches)}"
        return None, "no_local_guard_match"

    async def select_and_bind(
        self,
        frame: Frame,
        candidates: list[Candidate],
        tracker: CandidateTracker,
        router: Any = None,
        modal_open: bool = False,
        use_local_only: bool = False,
    ) -> tuple[Optional[Action], Optional[BranchNode], str]:
        """Route a branch, enforce deadlines twice (after route AND before dispatch), bind late params."""
        t_obs = frame.timestamp_ms
        t_before = now_ms()
        node, reason = self.local_route(frame, candidates, modal_open)
        if node is None and not use_local_only and router is not None and self.graph is not None:
            choices = []
            for bid in sorted(self.eligible_ids):
                st = self.states.get(bid)
                if st and not st.fired:
                    choices.append((bid, st.node.description))
            if choices:
                r = await router.choose(
                    evidence_text=f"Goal: {self.graph.goal}\nChoose the matching prepared contingency branch.",
                    choices=choices,
                    max_tokens=64,
                )
                t_after_route = now_ms()
                chosen = self.get_node(r.branch_id)
                if chosen is None or r.branch_id == "NONE":
                    self.stats["abstains"] += 1
                    return None, None, f"router_abstain:{reason}"
                if chosen.confidence < self.min_guard_conf or r.confidence < self.min_guard_conf:
                    self.stats["abstains"] += 1
                    return None, None, "confidence_below_floor"
                # AAPT timing law: decision age measured from observation capture time to routing completion
                decision_age = t_after_route - t_obs
                if decision_age > chosen.deadline_ms or t_after_route > self.graph.created_ms + self.graph.cover_ms:
                    self.stats["suppressed_late"] += 1
                    return None, chosen, f"suppressed_late:{decision_age:.1f}ms>{chosen.deadline_ms:.0f}ms"
                # Re-check eligibility and LIVE guard after slow router returns
                if chosen.branch_id not in self.eligible_ids or self.states[chosen.branch_id].fired:
                    self.stats["suppressed_guard_recheck"] += 1
                    return None, chosen, "eligibility_changed_during_route"
                ok, gr = chosen.guard.evaluate(frame, candidates, modal_open, chosen.reference_fingerprint)
                # For semantic branches whose guard is text_present on candidates, re-evaluate live candidates
                if not ok and chosen.guard.kind != "always":
                    self.stats["suppressed_guard_recheck"] += 1
                    return None, chosen, f"live_guard_failed:{gr}"
                self.stats["router_hits"] += 1
                return self._bind(chosen, frame, tracker, t_after_route), chosen, "router_branch"

        if node is None:
            return None, None, reason
        t_now = now_ms()
        st = self.states[node.branch_id]
        if t_now - st.armed_ms > node.deadline_ms and node.deadline_ms > 0:
            self.stats["suppressed_late"] += 1
            return None, node, "branch_armed_deadline_exceeded"
        if t_now - frame.timestamp_ms > node.deadline_ms:
            self.stats["suppressed_late"] += 1
            return None, node, "observation_age_exceeds_branch_deadline"
        return self._bind(node, frame, tracker, t_now), node, reason

    def _bind(self, node: BranchNode, frame: Frame, tracker: CandidateTracker, t_now: float) -> Action:
        a = node.action
        cid: Optional[str] = a.cid
        x, y = a.x, a.y
        lookahead_ms = max(0.0, t_now - frame.timestamp_ms)
        if node.param_source is not None and a.kind in ("click", "double_click", "right_click", "move", "drag"):
            pt, rcid, _ = node.param_source.resolve(tracker, t_now, lookahead_ms=lookahead_ms)
            if pt is not None:
                x, y = pt.x, pt.y
                cid = rcid or cid
        return a.with_updates(cid=cid, x=x, y=y, obs_seq=frame.seq, decision_ts_ms=t_now, risk=node.risk)

    def get_node(self, bid: Optional[str]) -> Optional[BranchNode]:
        return self.graph.get(bid) if (self.graph and bid) else None

    def mark_outcome(self, node: BranchNode, success: bool) -> None:
        st = self.states.get(node.branch_id)
        if not st:
            return
        st.fired = not success or node.next_branch_id is None
        if success:
            st.success_count += 1
            self.eligible_ids.discard(node.branch_id)
            if node.next_branch_id:
                self.eligible_ids.add(node.next_branch_id)
                if node.next_branch_id in self.states:
                    self.states[node.next_branch_id].armed_ms = now_ms()
                    self.states[node.next_branch_id].eligible = True
        else:
            self.eligible_ids.discard(node.branch_id)

    async def schedule_async_refresh(
        self,
        compiler: Callable[[], Awaitable[ContingencyGraph]],
        planner_p95_ms: float = 0.0,
    ) -> None:
        """AAPT's explicitly unimplemented async refresh: compile next graph off critical path."""
        if self._refresh_task and not self._refresh_task.done():
            return  # deduplicate concurrent refresh requests

        async def _job():
            t0 = now_ms()
            try:
                cand = await compiler()
            except Exception:
                self.stats["async_refresh_aborted"] += 1
                return
            if not cand.planner_latency_ms:
                cand.planner_latency_ms = now_ms() - t0
            min_cov = max(1200.0, planner_p95_ms + self.coverage_margin_ms)
            vr = cand.validate(self.max_nodes, self.max_depth, min_cover_ms=min_cov)
            self.stats["async_refreshes"] += 1
            if not vr.valid:
                self.stats["async_refresh_aborted"] += 1
                return
            # Atomic swap under lock only if no branch currently mid-execution
            async with self._lock:
                busy = any(st.fired for st in self.states.values() if st.node.next_branch_id and st.node.next_branch_id in self.eligible_ids)
                if busy or (self.graph and cand.version <= self.graph.version):
                    self.stats["async_refresh_aborted"] += 1
                    return
                cand.created_ms = now_ms()
                self.graph = cand
                t = now_ms()
                succ = {n.next_branch_id for n in cand.nodes if n.next_branch_id}
                self.eligible_ids = {n.branch_id for n in cand.nodes if n.branch_id not in succ} or {cand.nodes[0].branch_id}
                self.states = {n.branch_id: RuntimeBranchState(n, t) for n in cand.nodes}
                self.stats["async_swaps"] += 1

        self._refresh_task = asyncio.create_task(_job(), name="corollary-async-tree-refresh")

    async def cancel_refresh(self) -> None:
        if self._refresh_task and not self._refresh_task.done():
            self._refresh_task.cancel()
            try:
                await self._refresh_task
            except asyncio.CancelledError:
                pass
