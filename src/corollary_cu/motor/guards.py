from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ..config import MotorConfig
from ..perception.tracker import text_similarity
from ..types import Action, BBox, Candidate, Frame, now_ms


def region_change_pair(g0: np.ndarray, cx0: float, cy0: float, g1: np.ndarray, cx1: float, cy1: float, half: int, diff_thresh: int = 16) -> float:
    """Fraction of pixels differing > diff_thresh between two equally-sized patches (clipped)."""
    h0, w0 = g0.shape[:2]
    h1, w1 = g1.shape[:2]
    # Use intersection size that fits inside both patches
    r = min(int(half), int(cx0), int(cy0), int(w0 - cx0), int(h0 - cy0), int(cx1), int(cy1), int(w1 - cx1), int(h1 - cy1))
    if r < 4:
        return 1.0
    a = g0[int(round(cy0)) - r:int(round(cy0)) + r, int(round(cx0)) - r:int(round(cx0)) + r].astype(np.int16)
    b = g1[int(round(cy1)) - r:int(round(cy1)) + r, int(round(cx1)) - r:int(round(cx1)) + r].astype(np.int16)
    hh = min(a.shape[0], b.shape[0])
    ww = min(a.shape[1], b.shape[1])
    if hh == 0 or ww == 0:
        return 1.0
    return float(np.mean(np.abs(a[:hh, :ww] - b[:hh, :ww]) > diff_thresh))


@dataclass(slots=True)
class GuardDecision:
    allowed: bool
    action: Action
    status: str = "ok"
    reason: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


class PreCommitGuard:
    """Last-millisecond action guard: separates validity from mere age."""

    def __init__(self, cfg: MotorConfig | None = None, tracker: Any = None, corollary: Any = None, ocr_engine: Any = None):
        self.cfg = cfg or MotorConfig()
        self.tracker = tracker
        self.corollary = corollary
        self.ocr = ocr_engine

    async def check(
        self,
        action: Action,
        current_frame: Optional[Frame],
        reference_frame: Optional[Frame] = None,
        candidates: Optional[list[Candidate]] = None,
        expected_label: str = "",
        modal_regions: Optional[list[BBox]] = None,
        use_motion_compensation: bool = True,
        use_candidate_rebind: bool = True,
        stale_threshold: Optional[float] = None,
    ) -> GuardDecision:
        if current_frame is None:
            return GuardDecision(False, action, "aborted_stale", "no_current_frame")

        t_now = now_ms()
        ref_ts = action.decision_ts_ms or (reference_frame.timestamp_ms if reference_frame else current_frame.timestamp_ms)
        age_ms = max(0.0, t_now - ref_ts)
        metrics: dict[str, Any] = {"decision_age_ms": round(age_ms, 2)}

        if age_ms > self.cfg.max_decision_age_ms:
            return GuardDecision(False, action, "aborted_stale", f"hard_age_limit_exceeded:{age_ms:.0f}ms", metrics)

        if modal_regions and action.kind in ("click", "double_click", "right_click"):
            pt_probe = action.point()
            for mr in modal_regions:
                if pt_probe is not None and not mr.contains(pt_probe):
                    metrics["blocking_modal"] = mr.to_list()
                    return GuardDecision(False, action, "aborted_stale", "modal_occludes_target_outside_modal_region", metrics)

        # 1. Candidate-based live rebind (fire-time grounding)
        if action.cid and use_candidate_rebind and self.tracker is not None:
            c = self.tracker.get(action.cid, t_now, lookahead_ms=0.0)
            if c is None or not c.visible or not c.enabled:
                return GuardDecision(False, action, "aborted_guard", f"candidate_{action.cid}_not_live", metrics)
            if expected_label and c.label and text_similarity(expected_label, c.label) < 0.40:
                return GuardDecision(False, action, "aborted_guard", f"label_changed:{c.label[:30]}", metrics)
            # Last-millisecond pixel label verification on current frame (defeats stale registry labels over decoys)
            if expected_label and self.ocr is not None and action.kind in ("click", "double_click", "right_click"):
                try:
                    roi_lines = await self.ocr.read_async(current_frame, c.bbox.expand(4, current_frame.origin_x + current_frame.width, current_frame.origin_y + current_frame.height), single_line=True)
                    roi_txt = " ".join(ln.text for ln in roi_lines if ln.confidence >= 0.4)
                    if not roi_txt or (text_similarity(expected_label, roi_txt) < 0.55 and expected_label.lower() not in roi_txt.lower()):
                        return GuardDecision(False, action, "aborted_guard", f"candidate_label_not_in_live_pixels:{roi_txt[:24]}", metrics)
                except Exception as e:
                    return GuardDecision(False, action, "aborted_guard", f"live_label_check_error:{type(e).__name__}", metrics)
            pred_box = c.predicted_bbox(min(400.0, age_ms * 0.5)) if (abs(c.vx) > 10 or abs(c.vy) > 10) else c.bbox
            cp = pred_box.center
            new_act = action.with_updates(x=cp.x, y=cp.y)
            metrics.update({"cid_rebound": True, "live_center": [round(cp.x, 1), round(cp.y, 1)], "track_velocity": [round(c.vx, 1), round(c.vy, 1)]})
            if reference_frame is not None and not (abs(c.vx) > 15 or abs(c.vy) > 15):
                ch = self._patch_change(reference_frame, current_frame, c.bbox.center.x, c.bbox.center.y, use_motion_compensation)
                metrics["compensated_patch_change"] = round(ch, 4)
                thr = stale_threshold if stale_threshold is not None else self.cfg.stale_patch_max_change
                if ch >= max(thr, 0.45):
                    return GuardDecision(False, new_act, "aborted_guard", f"target_region_obscured:{ch:.3f}", metrics)
            return GuardDecision(True, new_act, "ok", "candidate_rebound_valid", metrics)

        # 2. Raw point mode
        pt = action.point()
        if pt is None or action.kind not in ("click", "double_click", "right_click", "drag", "scroll"):
            return GuardDecision(True, action, "ok", "untargeted_action_allowed", metrics)

        if reference_frame is not None:
            ch = self._patch_change(reference_frame, current_frame, pt.x, pt.y, use_motion_compensation)
            metrics["patch_change"] = round(ch, 4)
            thr = stale_threshold if stale_threshold is not None else self.cfg.stale_patch_max_change
            if ch >= thr:
                return GuardDecision(False, action, "aborted_stale", f"target_patch_changed:{ch:.3f}>={thr:.3f}", metrics)
            if not use_motion_compensation and self.corollary is not None and action.obs_seq is not None:
                dx, dy = self.corollary.viewport_shift_since(action.obs_seq)
                shift = (dx * dx + dy * dy) ** 0.5
                metrics["viewport_shift_px"] = round(shift, 1)
                if shift > self.cfg.target_remap_max_shift_px:
                    return GuardDecision(False, action, "aborted_stale", f"viewport_shifted:{shift:.0f}px", metrics)
        return GuardDecision(True, action, "ok", "patch_guard_passed", metrics)

    def _patch_change(self, ref_frame: Frame, cur_frame: Frame, x: float, y: float, motion_compensate: bool) -> float:
        wa = 640.0
        g0 = ref_frame.gray(max_width=int(wa))
        g1 = cur_frame.gray(max_width=int(wa))
        cx0 = (x - ref_frame.origin_x) / max(1.0, ref_frame.width) * g0.shape[1]
        cy0 = (y - ref_frame.origin_y) / max(1.0, ref_frame.height) * g0.shape[0]
        x_cur, y_cur = x, y
        if motion_compensate and self.corollary is not None and ref_frame.seq != cur_frame.seq:
            dx_s, dy_s = self.corollary.estimate_pair_shift(ref_frame, cur_frame)
            x_cur, y_cur = x + dx_s, y + dy_s
        cx1 = (x_cur - cur_frame.origin_x) / max(1.0, cur_frame.width) * g1.shape[1]
        cy1 = (y_cur - cur_frame.origin_y) / max(1.0, cur_frame.height) * g1.shape[0]
        half_px = int(80 * (g1.shape[1] / max(1.0, cur_frame.width)))
        return region_change_pair(g0, cx0, cy0, g1, cx1, cy1, half_px, diff_thresh=16)

    async def pixel_void_rule(self, action: Action, reference_frame: Frame, current_frame: Frame, stale_px: float = 0.05, target_half: int = 80) -> tuple[bool, float]:
        """Exact NightWatch pixel_rules pre-exec threshold (base.yaml: stale_px=0.05, target_half=80, pix_thresh=16).

        Compares RAW unaligned patch at original fixed screen coordinate (no motion compensation).
        Returns (void, fraction_changed).
        """
        if action.point() is None:
            return False, 0.0
        g0 = reference_frame.gray(max_width=480)
        g1 = current_frame.gray(max_width=480)
        sx = g0.shape[1] / reference_frame.width
        sy = g0.shape[0] / reference_frame.height
        cx, cy = action.x * sx, action.y * sy
        half = max(4, int(target_half * sx))
        frac = region_change_pair(g0, cx, cy, g1, cx, cy, half, diff_thresh=16)
        return frac >= stale_px, frac
