from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from ..safety import ApprovalLedger, RiskClassifier
from ..types import Action, ActionOutcome, EvidenceLevel, Frame

BATCH_HALT_TEXT = "Not executed: an earlier computer action in this turn failed."


@dataclass(slots=True)
class DriverReceipt:
    dispatched: bool = False
    ack: bool = False
    effect_observed: Optional[bool] = None
    info: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    duration_ms: float = 0.0


class ActionDriver(ABC):
    name: str = "driver"
    capabilities: dict[str, bool] = {}

    @abstractmethod
    async def execute(self, action: Action, frame: Optional[Frame] = None) -> DriverReceipt: ...

    async def close(self) -> None:
        return None

    async def panic_release(self) -> None:
        """Release any held modifier/mouse buttons in an emergency."""
        return None


async def execute_batch(
    actions: list[Action],
    driver: ActionDriver,
    guard: Any = None,
    frame_provider: Optional[Callable[[], Awaitable[Optional[Frame]]]] = None,
    reference_frame: Optional[Frame] = None,
    candidates: Optional[list] = None,
    approval_ledger: Optional[ApprovalLedger] = None,
    approval_tokens: Optional[list[str]] = None,
    origin: str = "",
    risk_classifier: Optional[RiskClassifier] = None,
    expected_labels: Optional[dict[str, str]] = None,
    postcondition_check: Optional[Callable[[Action, Optional[Frame]], Awaitable[tuple[bool, str]]]] = None,
) -> list[ActionOutcome]:
    """Execute an ordered batch sequentially; halt on first failure and account every block.

    Mirrors the official Anthropic computer_toolset_20260801 batch contract:
    - run blocks sequentially in order
    - stop after the first failed/blocked action
    - return an outcome for EVERY action, with exact BATCH_HALT_TEXT on skipped ones
    - consequential actions are checked individually right before each block runs
    """
    clf = risk_classifier or RiskClassifier()
    results: list[ActionOutcome] = []
    failed = False
    first_fail_reason = ""
    labels_map = expected_labels or {}

    for idx, act in enumerate(actions):
        before_seq = reference_frame.seq if reference_frame else None
        if failed:
            results.append(ActionOutcome(act, "skipped", EvidenceLevel.NONE, BATCH_HALT_TEXT, before_seq, None))
            continue

        # Refresh target label for risk classification
        target_label = labels_map.get(act.cid or "", "") or act.text
        inferred_risk = clf.classify(act, target_label)
        eff_risk = inferred_risk if _rank(inferred_risk) > _rank(act.risk) else act.risk
        eff_act = act.with_updates(risk=eff_risk)

        if approval_ledger is not None:
            allowed, why = approval_ledger.check(eff_act, approval_tokens, origin)
            if not allowed:
                failed = True
                first_fail_reason = f"blocked_risk:{why}"
                results.append(ActionOutcome(eff_act, "blocked_risk", EvidenceLevel.NONE, why, before_seq, None, extra={"batch_halt_reason": first_fail_reason}))
                continue

        cur_frame = await frame_provider() if frame_provider is not None else reference_frame
        rebound = eff_act
        if guard is not None:
            gd = await guard.check(eff_act, cur_frame, reference_frame=reference_frame, candidates=candidates, expected_label=target_label)
            if not gd.allowed:
                failed = True
                first_fail_reason = f"{gd.status}:{gd.reason}"
                st = gd.status if gd.status in ("aborted_stale", "aborted_guard") else "aborted_guard"
                results.append(ActionOutcome(eff_act, st, EvidenceLevel.NONE, gd.reason, before_seq, cur_frame.seq if cur_frame else None, extra=gd.metrics))
                continue
            rebound = gd.action

        receipt = await driver.execute(rebound, cur_frame)
        after_frame = await frame_provider() if frame_provider is not None else cur_frame
        after_seq = after_frame.seq if after_frame else None
        if not receipt.dispatched or receipt.error:
            failed = True
            first_fail_reason = receipt.error or "dispatch_failed"
            results.append(ActionOutcome(rebound, "failed", EvidenceLevel.NONE, first_fail_reason, before_seq, after_seq, receipt.duration_ms, extra={"receipt": receipt.info}))
            continue

        ev = EvidenceLevel.L2_ACK if receipt.ack else EvidenceLevel.L1_DISPATCH
        status = "verified" if ev >= EvidenceLevel.L2_ACK else "executed"
        reason = "driver_acknowledged"

        if postcondition_check is not None:
            ok_pc, pc_reason = await postcondition_check(rebound, after_frame)
            reason = pc_reason
            if ok_pc:
                ev = EvidenceLevel.L4_TARGET
                status = "verified"
            else:
                failed = True
                status = "partial" if receipt.effect_observed else "failed"
                first_fail_reason = pc_reason

        results.append(ActionOutcome(rebound, status, ev, reason, before_seq, after_seq, receipt.duration_ms, extra={"receipt": receipt.info, "rebound": rebound.to_dict() != eff_act.to_dict()}))
    return results


def _rank(r) -> int:
    from ..types import RiskClass
    return {RiskClass.READ_ONLY: 0, RiskClass.REVERSIBLE: 1, RiskClass.EXTERNAL_WRITE: 2, RiskClass.IRREVERSIBLE: 3}[r]
