from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from ..types import Action, EvidenceLevel, Frame, now_ms


@dataclass(slots=True)
class VerificationReport:
    evidence: EvidenceLevel
    business_checked: bool = False
    verified_success: bool = False
    postcondition_met: Optional[bool] = None
    reason: str = ""
    waited_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SettleReport:
    waited_ms: float
    quiescent: bool
    semantic_confirmed: bool
    reason: str
    polls: int
    pixels_quiet_but_busy_ms: float = 0.0


class SettleDetector:
    """Replaces fixed post-action sleeps with bounded, postcondition-aware readiness.

    Never equates pixel stillness with semantic readiness by default:
      - quiescent: external change has been quiet for quiet_ms
      - semantic_confirmed: caller's postcondition predicate / DOM quiet probe also passes
    """

    def __init__(self, quiet_ms: float = 90.0, max_wait_ms: float = 900.0, initial_grace_ms: float = 45.0):
        self.quiet_ms = quiet_ms
        self.max_wait_ms = max_wait_ms
        self.initial_grace_ms = initial_grace_ms

    async def wait(
        self,
        sample_fn: Callable[[], Awaitable[tuple[bool, float]]],
        postcondition_fn: Optional[Callable[[], Awaitable[Optional[bool]]]] = None,
        quiet_ms: Optional[float] = None,
        max_wait_ms: Optional[float] = None,
        initial_grace_ms: Optional[float] = None,
    ) -> SettleReport:
        """sample_fn() -> (has_new_frame, last_external_change_age_ms)."""
        t0 = now_ms()
        qms = self.quiet_ms if quiet_ms is None else quiet_ms
        mwms = self.max_wait_ms if max_wait_ms is None else max_wait_ms
        grace = self.initial_grace_ms if initial_grace_ms is None else initial_grace_ms
        polls = 0
        pixels_quiet_busy_ms = 0.0
        quiet_since: Optional[float] = None

        while True:
            el = now_ms() - t0
            if el >= mwms:
                return SettleReport(el, quiet_since is not None, False, "max_wait_timeout", polls, pixels_quiet_busy_ms)
            has_new, quiet_age = await sample_fn()
            polls += 1
            now = now_ms()
            if quiet_age >= qms:
                if quiet_since is None:
                    quiet_since = now - (quiet_age - qms)
            else:
                quiet_since = None

            if now - t0 >= grace and quiet_since is not None:
                if postcondition_fn is None:
                    return SettleReport(now - t0, True, False, "pixel_quiescence_only_no_postcondition", polls, pixels_quiet_busy_ms)
                pc = await postcondition_fn()
                if pc is True:
                    return SettleReport(now - t0, True, True, "postcondition_and_quiet_confirmed", polls, pixels_quiet_busy_ms)
                # Pixel quiet but semantic postcondition not yet satisfied -> keep watching (not premature wake)
                pixels_quiet_busy_ms += qms
                quiet_since = None
            await asyncio.sleep(0.02 if has_new else 0.03)


class EvidenceVerifier:
    """Builds explicit L1->L5 evidence chains without conflating them."""

    @staticmethod
    def chain_from_dispatch(dispatched: bool, ack: bool) -> EvidenceLevel:
        if not dispatched:
            return EvidenceLevel.NONE
        return EvidenceLevel.L2_ACK if ack else EvidenceLevel.L1_DISPATCH

    async def verify_task(self, business_verifier: Callable[[], Awaitable[Any]], timeout_s: float = 5.0) -> VerificationReport:
        t0 = now_ms()
        try:
            res = await asyncio.wait_for(business_verifier(), timeout=timeout_s)
            # Accept bool or (bool, detail) or dict {"passed": bool, "value":...}
            passed = False
            val = res
            if isinstance(res, bool):
                passed = res
            elif isinstance(res, tuple) and res:
                passed = bool(res[0])
                val = res[1] if len(res) > 1 else res[0]
            elif isinstance(res, dict) and "passed" in res:
                passed = bool(res["passed"])
                val = res.get("value", res["passed"])
            return VerificationReport(EvidenceLevel.L5_BUSINESS, business_checked=True, verified_success=passed, reason="authoritative_task_verifier", waited_ms=now_ms() - t0, extra={"result_summary": str(val)[:80]})
        except Exception as e:
            return VerificationReport(EvidenceLevel.L5_BUSINESS, business_checked=True, verified_success=False, reason=f"verifier_error:{type(e).__name__}", waited_ms=now_ms() - t0)
