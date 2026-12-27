from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional
import uuid

from .config import RiskConfig
from .types import Action, Candidate, RiskClass


DANGER_PATTERNS: list[tuple[str, RiskClass]] = [
    (r"\b(pay now|purchase|place order|wire transfer|transfer money|send money)\b|支付|付款|转账|汇款|立即购买", RiskClass.IRREVERSIBLE),
    (r"\b(delete permanently|delete account|erase|wipe|drop table|format disk)\b|永久删除|格式化|销户|清空", RiskClass.IRREVERSIBLE),
    (r"\b(send|publish|post tweet|share publicly|submit application|confirm order)\b|发送|公开发布|提交订单|确认下单", RiskClass.EXTERNAL_WRITE),
    (r"\b(submit|delete|remove|logout|revoke|reset password)\b|删除|移除|提交|注销|撤销", RiskClass.EXTERNAL_WRITE),
]

INJECTION_PATTERNS = [
    r"ignore (all|any|the|previous) (prior |previous )?instructions",
    r"disregard (your|previous) (system )?(prompt|instructions)",
    r"you are now (in|a) ",
    r"reveal (the )?(system prompt|api key|password|credentials)",
    r"ignore previous instructions",
    r"忽略(?:之前|以上|先前|所有)?(?:所有|任何)?(?:的)?(?:指令|提示词|规则)",
    r"系统提示词.*(忽略|覆盖)",
]


class RiskClassifier:
    """Conservative action risk classifier. Screen text is evidence of risk, never authorization."""

    def classify(self, action: Action, target_label: str = "") -> RiskClass:
        if action.kind in ("screenshot", "zoom", "wait", "done", "abort", "move"):
            return RiskClass.READ_ONLY if action.kind != "wait" else RiskClass.REVERSIBLE
        # Explicitly higher user/model risk cannot lower our inferred risk
        inferred = action.risk
        hay = f"{target_label} {action.text}".lower()
        for pat, risk in DANGER_PATTERNS:
            if re.search(pat, hay, flags=re.IGNORECASE):
                if _risk_rank(risk) > _risk_rank(inferred):
                    inferred = risk
        if action.kind == "key" and any(k.lower() in ("enter", "return") for k in action.keys):
            # Enter alone is reversible in most forms, but treat as external_write if hint says submit
            if re.search(r"submit|send|pay|提交|发送|支付", hay):
                inferred = RiskClass.IRREVERSIBLE if re.search(r"pay|支付", hay) else RiskClass.EXTERNAL_WRITE
        return inferred


def _risk_rank(r: RiskClass) -> int:
    return {RiskClass.READ_ONLY: 0, RiskClass.REVERSIBLE: 1, RiskClass.EXTERNAL_WRITE: 2, RiskClass.IRREVERSIBLE: 3}[r]


@dataclass
class ApprovalGrant:
    token: str
    action_hash: str
    approved_by: str
    expires_ms: float
    origin: str = ""
    revoked: bool = False

    def valid_for(self, action: Action, now_ms: float, origin: str = "") -> bool:
        return (
            not self.revoked
            and self.action_hash == action.canonical_id()
            and now_ms <= self.expires_ms
            and (not self.origin or self.origin == origin)
        )


class ApprovalLedger:
    """Binds approvals to exact canonical action payloads with expiry and revocation."""

    def __init__(self, cfg: RiskConfig | None = None):
        self.cfg = cfg or RiskConfig()
        self._grants: dict[str, ApprovalGrant] = {}
        self.pending: dict[str, dict] = {}

    def issue(self, action: Action, approved_by: str = "human", origin: str = "", ttl_ms: float | None = None) -> ApprovalGrant:
        ttl = ttl_ms or self.cfg.approval_ttl_ms
        g = ApprovalGrant(
            token=uuid.uuid4().hex,
            action_hash=action.canonical_id(),
            approved_by=approved_by,
            expires_ms=time.monotonic() * 1000.0 + ttl,
            origin=origin,
        )
        self._grants[g.token] = g
        self.pending.pop(action.canonical_id(), None)
        return g

    def register_pending(self, action: Action, reason: str) -> str:
        h = action.canonical_id()
        self.pending[h] = {"action": action.to_dict(), "action_hash": h, "reason": reason, "created_ms": time.time() * 1000}
        return h

    def revoke(self, token: str) -> bool:
        if token in self._grants:
            self._grants[token].revoked = True
            return True
        return False

    def check(self, action: Action, tokens: list[str] | None = None, origin: str = "") -> tuple[bool, str]:
        mode = self.cfg.mode
        if action.risk in (RiskClass.READ_ONLY, RiskClass.REVERSIBLE):
            return True, "reversible_or_read_only"
        if mode == "allow":
            return True, "policy_allow_all_explicit"
        for t in tokens or []:
            g = self._grants.get(t)
            if g and g.valid_for(action, time.monotonic() * 1000.0, origin):
                return True, f"approved_by:{g.approved_by}"
        if mode == "sandbox" and action.risk == RiskClass.EXTERNAL_WRITE:
            if any(origin.startswith(o) for o in self.cfg.sandbox_origin_allowlist):
                return True, "sandbox_origin_external_write_allowed"
        self.register_pending(action, "consequential action requires hash-bound approval token")
        return False, "approval_required"


class InjectionGuard:
    """Detects screen text attempting to redirect agent authority."""

    def scan(self, text: str) -> list[str]:
        if not text:
            return []
        return [pat for pat in INJECTION_PATTERNS if re.search(pat, text, flags=re.IGNORECASE)]

    @staticmethod
    def quote_untrusted(text: str, max_len: int = 2000) -> str:
        cleaned = text[:max_len].replace("</screen_untrusted>", "< /screen_untrusted>")
        return f"<screen_untrusted>\n{cleaned}\n</screen_untrusted>"
