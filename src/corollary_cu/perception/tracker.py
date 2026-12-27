from __future__ import annotations

import dataclasses
import difflib
import math
from typing import Iterable, Optional

import numpy as np

from ..types import BBox, Candidate, Point


def text_similarity(a: str, b: str) -> float:
    a_n = " ".join(a.lower().split())
    b_n = " ".join(b.lower().split())
    if not a_n or not b_n:
        return 0.0
    if a_n == b_n:
        return 1.0
    if a_n in b_n or b_n in a_n:
        return min(0.95, 0.78 + 0.17 * min(len(a_n), len(b_n)) / max(len(a_n), len(b_n)))
    return difflib.SequenceMatcher(None, a_n, b_n).ratio()


class CandidateTracker:
    """Persistent candidate tracks with spatial remapping and alpha-beta velocity."""

    def __init__(self, max_age_ms: float = 3000.0, max_speed_px_s: float = 2000.0):
        self.candidates: dict[str, Candidate] = {}
        self._next_id = 1
        self.max_age_ms = max_age_ms
        self.max_speed_px_s = max(max_speed_px_s, 4000.0)
        self.remap_count = 0
        self.associated_count = 0

    def _alloc_id(self) -> str:
        cid = f"c{self._next_id}"
        self._next_id += 1
        return cid

    def remap(self, dx: float, dy: float, now_ms: float, dt_ms: float | None = None) -> None:
        """Saccadic spatial remapping: translate known tracks by viewport motion vector."""
        if abs(dx) < 1e-3 and abs(dy) < 1e-3:
            return
        self.remap_count += 1
        for c in self.candidates.values():
            c.bbox = c.bbox.translate(dx, dy)
            if dt_ms is not None and dt_ms > 0:
                pass  # velocity remains in screen px/s

    def update(self, detections: list[Candidate], now_ms: float, full_frame: bool = True) -> list[Candidate]:
        active = [c for c in self.candidates.values() if now_ms - c.last_seen_ms <= self.max_age_ms and c.visible]
        assigned_new: set[int] = set()
        assigned_old: set[str] = set()

        if active and detections:
            cost = np.full((len(active), len(detections)), 1e6)
            for i, tr in enumerate(active):
                pred = tr.predicted_bbox(min(120.0, max(0.0, now_ms - tr.last_seen_ms)))
                for j, det in enumerate(detections):
                    iou = pred.iou(det.bbox)
                    tsim = text_similarity(tr.label, det.label) if (tr.label and det.label) else 0.5
                    cost[i, j] = (1.0 - iou) * 0.65 + (1.0 - tsim) * 0.35
            pairs: list[tuple[int, int]] = []
            try:
                from scipy.optimize import linear_sum_assignment
                ri, ci = linear_sum_assignment(cost)
                pairs = [(int(r), int(c)) for r, c in zip(ri, ci) if cost[r, c] < 0.62]
            except Exception:
                for i in range(len(active)):
                    j = int(np.argmin(cost[i]))
                    if cost[i, j] < 0.62:
                        pairs.append((i, j))

            for i, j in pairs:
                tr = active[i]
                det = detections[j]
                dt_s = max(0.016, (now_ms - tr.last_seen_ms) / 1000.0)
                c_old = tr.bbox.center
                c_new = det.bbox.center
                ivx = min(self.max_speed_px_s, max(-self.max_speed_px_s, (c_new.x - c_old.x) / dt_s))
                ivy = min(self.max_speed_px_s, max(-self.max_speed_px_s, (c_new.y - c_old.y) / dt_s))
                alpha = 0.55 if dt_s < 0.5 else 0.9
                tr.vx = alpha * ivx + (1 - alpha) * tr.vx
                tr.vy = alpha * ivy + (1 - alpha) * tr.vy
                tr.bbox = det.bbox
                if det.label:
                    # Prefer longer, higher-confidence label when matched
                    if not tr.label or (det.confidence >= 0.6 and len(det.label) >= len(tr.label) * 0.7):
                        tr.label = det.label
                tr.role = det.role or tr.role
                tr.source = det.source
                tr.confidence = det.confidence
                tr.visible = det.visible
                tr.enabled = det.enabled
                tr.occluded = det.occluded
                tr.fingerprint = det.fingerprint or tr.fingerprint
                tr.last_seen_ms = now_ms
                tr.miss_count = 0
                tr.extra.update(det.extra)
                assigned_new.add(j)
                assigned_old.add(tr.cid)
                self.associated_count += 1

        # Second-pass strong-identity association for teleports / large jumps of same labeled control
        if active and detections:
            for j, det in enumerate(detections):
                if j in assigned_new:
                    continue
                best_i, best_key = -1, 1e9
                for i, tr in enumerate(active):
                    if tr.cid in assigned_old or not tr.label or not det.label:
                        continue
                    tsim = text_similarity(tr.label, det.label)
                    dt_s = (now_ms - tr.last_seen_ms) / 1000.0
                    if tsim < 0.85 or dt_s > 0.6 or dt_s <= 0:
                        continue
                    dist = ((tr.bbox.center.x - det.bbox.center.x) ** 2 + (tr.bbox.center.y - det.bbox.center.y) ** 2) ** 0.5
                    ratio = max(tr.bbox.w, det.bbox.w) / max(1.0, min(tr.bbox.w, det.bbox.w))
                    if dist < 700.0 and 0.45 <= ratio <= 2.2:
                        key = dist + (1.0 - tsim) * 400.0
                        if key < best_key:
                            best_key, best_i = key, i
                if best_i >= 0:
                    tr = active[best_i]
                    dt_s = max(0.016, (now_ms - tr.last_seen_ms) / 1000.0)
                    ivx = (det.bbox.center.x - tr.bbox.center.x) / dt_s
                    ivy = (det.bbox.center.y - tr.bbox.center.y) / dt_s
                    tr.vx = min(self.max_speed_px_s, max(-self.max_speed_px_s, ivx))
                    tr.vy = min(self.max_speed_px_s, max(-self.max_speed_px_s, ivy))
                    tr.bbox = det.bbox
                    tr.label = det.label
                    tr.confidence = det.confidence
                    tr.source = det.source
                    tr.visible = True
                    tr.miss_count = 0
                    tr.last_seen_ms = now_ms
                    assigned_new.add(j)
                    assigned_old.add(tr.cid)
                    self.associated_count += 1

        for j, det in enumerate(detections):
            if j in assigned_new:
                continue
            cid = det.cid if det.cid and det.cid not in self.candidates else self._alloc_id()
            c = Candidate(
                cid=cid, bbox=det.bbox, label=det.label, role=det.role, source=det.source,
                confidence=det.confidence, visible=det.visible, enabled=det.enabled, occluded=det.occluded,
                fingerprint=det.fingerprint, vx=0.0, vy=0.0, last_seen_ms=now_ms, first_seen_ms=now_ms,
                extra=dict(det.extra),
            )
            self.candidates[cid] = c
            assigned_old.add(cid)

        if full_frame:
            for tr in list(self.candidates.values()):
                if tr.cid not in assigned_old:
                    # Miss hysteresis: one noisy OCR pass never hides a live control
                    tr.miss_count += 1
                    if tr.miss_count >= 2 and now_ms - tr.last_seen_ms > 250.0:
                        tr.visible = False
        # Evict stale tracks
        for cid in [cid for cid, c in self.candidates.items() if now_ms - c.last_seen_ms > self.max_age_ms * 3]:
            del self.candidates[cid]
        return self.live_list(now_ms)

    def live_list(self, now_ms: float, include_moving: bool = True) -> list[Candidate]:
        return [c for c in self.candidates.values() if c.visible and now_ms - c.last_seen_ms <= self.max_age_ms]

    def get(self, cid: str, now_ms: float, lookahead_ms: float = 0.0) -> Optional[Candidate]:
        c = self.candidates.get(cid)
        if c is None or now_ms - c.last_seen_ms > self.max_age_ms:
            return None
        if lookahead_ms > 0 and (abs(c.vx) > 5 or abs(c.vy) > 5):
            capped = min(lookahead_ms, 400.0)
            # Non-mutating lookahead: never overwrite stored track box (prevents compounding drift on repeated reads)
            return dataclasses.replace(c, bbox=c.predicted_bbox(capped))
        return c

    def search(self, query: str, now_ms: float, limit: int = 8) -> list[tuple[Candidate, float]]:
        scored: list[tuple[Candidate, float]] = []
        for c in self.live_list(now_ms):
            s = text_similarity(query, c.label)
            # Token overlap helps when OCR label has extra punctuation
            q_tok = set(query.lower().split())
            l_tok = set(c.label.lower().split())
            if q_tok and l_tok:
                s = max(s, 0.75 * len(q_tok & l_tok) / len(q_tok))
            if s > 0.15:
                scored.append((c, s + (0.04 if (now_ms - c.last_seen_ms) < 150.0 else 0.0)))
        scored.sort(key=lambda x: x[1] * x[0].confidence, reverse=True)
        return scored[:limit]
