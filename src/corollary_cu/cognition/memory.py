from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class Episode:
    ts_ms: float
    epoch: int
    summary: str
    action_summary: str
    outcome_status: str
    evidence: str
    verified: bool


class EpisodicBuffer:
    """Working/episodic memory in text form (for planner intent, never spatial grounding)."""

    def __init__(self, maxlen: int = 40):
        self._items: deque[Episode] = deque(maxlen=maxlen)
        self.narration: str = ""

    def append(self, ts_ms: float, epoch: int, summary: str, action_summary: str, status: str, evidence: str, verified: bool) -> None:
        self._items.append(Episode(ts_ms, epoch, summary[:240], action_summary[:120], status, evidence, verified))

    def recent_lines(self, n: int = 8) -> list[str]:
        return [f"[t={e.ts_ms:.0f} ep={e.epoch}] {e.summary} -> {e.action_summary} ({e.outcome_status}, {e.evidence})" for e in list(self._items)[-n:]]

    def update_narration(self, text: str) -> None:
        self.narration = text[:1200]

    def to_trace(self) -> list[dict[str, Any]]:
        return [e.__dict__.copy() if hasattr(e, "__dict__") else {"ts_ms": e.ts_ms, "epoch": e.epoch, "summary": e.summary, "action_summary": e.action_summary, "outcome_status": e.outcome_status, "evidence": e.evidence, "verified": e.verified} for e in self._items]
