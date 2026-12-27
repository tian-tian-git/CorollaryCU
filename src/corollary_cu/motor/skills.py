from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..types import now_ms


@dataclass
class SkillStep:
    kind: str
    anchor_query: str = ""
    cid: str = ""
    text_template: str = ""
    keys: list[str] = field(default_factory=list)
    amount: float = 0.0
    postcondition_query: str = ""


@dataclass
class SkillRecord:
    skill_id: str
    signature: str
    name: str
    steps: list[SkillStep]
    status: str = "candidate"  # candidate | active | quarantined
    success_count: int = 0
    failure_count: int = 0
    consecutive_failures: int = 0
    quarantined_until_ms: float = 0.0
    revoked: bool = False
    verified_runs: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id, "signature": self.signature, "name": self.name,
            "steps": [asdict(s) for s in self.steps], "status": self.status,
            "success_count": self.success_count, "failure_count": self.failure_count,
            "consecutive_failures": self.consecutive_failures,
            "quarantined_until_ms": self.quarantined_until_ms, "revoked": self.revoked,
            "verified_runs": self.verified_runs,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SkillRecord":
        steps = [SkillStep(**s) for s in d.get("steps", [])]
        return cls(
            skill_id=d["skill_id"], signature=d["signature"], name=d.get("name", d["signature"]),
            steps=steps, status=d.get("status", "candidate"), success_count=int(d.get("success_count", 0)),
            failure_count=int(d.get("failure_count", 0)), consecutive_failures=int(d.get("consecutive_failures", 0)),
            quarantined_until_ms=float(d.get("quarantined_until_ms", 0.0)), revoked=bool(d.get("revoked", False)),
            verified_runs=int(d.get("verified_runs", 0)),
        )


class SkillLibrary:
    """Procedural memory with verification-gated promotion and failure-based revocation."""

    def __init__(self, promotion_min_success: int = 2, max_consecutive_failures: int = 2, quarantine_ms: float = 60_000.0):
        self.promotion_min_success = promotion_min_success
        self.max_consecutive_failures = max_consecutive_failures
        self.quarantine_ms = quarantine_ms
        self.skills: dict[str, SkillRecord] = {}

    def record_trajectory(
        self,
        signature: str,
        name: str,
        steps: list[SkillStep],
        trajectory_verified_l4_l5: bool,
        all_step_guards_passed: bool,
    ) -> SkillRecord:
        """Only trajectories verified at L4/L5 with all guards passing can promote habits."""
        existing = next((s for s in self.skills.values() if s.signature == signature and not s.revoked), None)
        if existing is None:
            existing = SkillRecord(uuid.uuid4().hex[:10], signature, name, steps)
            self.skills[existing.skill_id] = existing

        if trajectory_verified_l4_l5 and all_step_guards_passed:
            existing.success_count += 1
            existing.verified_runs += 1
            existing.consecutive_failures = 0
            if existing.status != "quarantined" and existing.success_count >= self.promotion_min_success:
                existing.status = "active"
        else:
            existing.failure_count += 1
        return existing

    def find_active(self, signature: str, t_ms: Optional[float] = None) -> Optional[SkillRecord]:
        t = t_ms or now_ms()
        for s in self.skills.values():
            if s.signature != signature or s.status != "active" or s.revoked:
                continue
            if s.consecutive_failures >= self.max_consecutive_failures:
                continue
            if s.quarantined_until_ms > t:
                continue
            return s
        return None

    def report_execution(self, skill_id: str, success: bool, verified: bool) -> None:
        s = self.skills.get(skill_id)
        if s is None:
            return
        if success and verified:
            s.success_count += 1
            s.consecutive_failures = 0
            s.verified_runs += 1
        else:
            s.failure_count += 1
            s.consecutive_failures += 1
            if s.consecutive_failures >= self.max_consecutive_failures:
                # Revoke active status immediately (quarantine cooldown for review)
                s.status = "quarantined"
                s.quarantined_until_ms = now_ms() + self.quarantine_ms

    def revoke(self, skill_id: str) -> None:
        if skill_id in self.skills:
            self.skills[skill_id].revoked = True
            self.skills[skill_id].status = "quarantined"

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps([s.to_dict() for s in self.skills.values()], indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SkillLibrary":
        lib = cls()
        p = Path(path)
        if p.exists():
            for d in json.loads(p.read_text(encoding="utf-8")):
                s = SkillRecord.from_dict(d)
                lib.skills[s.skill_id] = s
        return lib
