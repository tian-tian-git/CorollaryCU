from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Optional

from .types import now_ms


class WallClockLedger:
    """Explicit timing ledger compatible with cua-speedrun and NightWatch definitions.

    Splits wall time into agent model time vs non-reasoning time, and within
    non-reasoning time separates requested/fixed waits, discarded work and stale/premature cost.
    """

    BUCKETS = [
        "capture_ms", "perception_ms", "ocr_ms", "router_ms", "planner_ms", "grounding_ms",
        "model_total_ms", "discarded_model_ms", "dispatch_ms", "verify_ms",
        "fixed_sleep_ms", "event_wait_ms", "explicit_action_wait_ms",
    ]

    def __init__(self) -> None:
        for b in self.BUCKETS:
            setattr(self, b, 0.0)
        self.wall_start_ms = now_ms()
        self.steps = 0
        self.interrupts = 0
        self.voids = 0
        self.wakes = 0
        self.approvals_blocked = 0
        self.stale_aborts = 0
        self.grounding_rebinds = 0
        self.premature_obs_gt = 0
        self.idle_overshoot_ms_gt = 0.0
        self.wasted_ms_gt = 0.0  # NightWatch Eq.(1) where exact t_ready available
        self.tokens_prompt = 0
        self.tokens_completion = 0
        self.tokens_cached = 0
        self.estimated_vis_tokens = 0
        self.transport_bytes = 0

    def add(self, bucket: str, ms: float) -> None:
        if hasattr(self, bucket):
            setattr(self, bucket, getattr(self, bucket) + float(ms))

    def merge_tokens(self, usage: Any) -> None:
        self.tokens_prompt += int(getattr(usage, "prompt_tokens", 0) or 0)
        self.tokens_completion += int(getattr(usage, "completion_tokens", 0) or 0)
        self.tokens_cached += int(getattr(usage, "cached_tokens", 0) or 0)

    def total_wall_ms(self, end_ms: Optional[float] = None) -> float:
        return (end_ms or now_ms()) - self.wall_start_ms

    def non_reasoning_ms(self, end_ms: Optional[float] = None) -> float:
        return max(0.0, self.total_wall_ms(end_ms) - self.model_total_ms)

    def to_dict(self, end_ms: Optional[float] = None) -> dict[str, Any]:
        d = {b: round(getattr(self, b), 2) for b in self.BUCKETS}
        d.update({
            "total_wall_ms": round(self.total_wall_ms(end_ms), 2),
            "non_reasoning_ms": round(self.non_reasoning_ms(end_ms), 2),
            "steps": self.steps,
            "interrupts": self.interrupts, "voids": self.voids, "wakes": self.wakes,
            "approvals_blocked": self.approvals_blocked, "stale_aborts": self.stale_aborts,
            "grounding_rebinds": self.grounding_rebinds,
            "premature_obs_gt": self.premature_obs_gt,
            "idle_overshoot_ms_gt": round(self.idle_overshoot_ms_gt, 2),
            "wasted_ms_gt": round(self.wasted_ms_gt, 2),
            "tokens_prompt": self.tokens_prompt, "tokens_completion": self.tokens_completion,
            "tokens_cached": self.tokens_cached, "estimated_vis_tokens": self.estimated_vis_tokens,
            "transport_bytes": self.transport_bytes,
        })
        return d


class TraceLogger:
    """Bounded in-memory trace ring + optional JSONL persistence for replay/UI."""

    def __init__(self, max_events: int = 4000, jsonl_path: Optional[str | Path] = None):
        self.events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self._fh = None
        if self.jsonl_path:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.jsonl_path, "a", encoding="utf-8")
        self.subscribers: list = []

    def log(self, kind: str, **payload: Any) -> None:
        ev = {"t": round(now_ms(), 2), "kind": kind, **payload}
        self.events.append(ev)
        if self._fh:
            self._fh.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
            self._fh.flush()
        for cb in list(self.subscribers):
            try:
                cb(ev)
            except Exception:
                pass

    def snapshot(self, last_n: int = 300) -> list[dict[str, Any]]:
        items = list(self.events)
        return items[-last_n:]

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None
