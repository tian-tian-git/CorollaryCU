from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from ..config import PerceptionConfig
from ..types import BBox, Candidate, Frame, now_ms


@dataclass(slots=True)
class MotorEvent:
    """Corollary discharge: an internal copy of an issued motor command."""
    kind: str
    issued_ms: float
    ttl_ms: float
    region: Optional[BBox] = None
    expected_dx: float = 0.0
    expected_dy: float = 0.0
    magnitude: float = 0.0
    label: str = ""

    def active(self, t_ms: float) -> bool:
        return self.issued_ms - 20.0 <= t_ms <= self.issued_ms + self.ttl_ms


@dataclass(slots=True)
class CorollarySignal:
    frame_seq: int
    ts_ms: float
    global_shift_px: tuple[float, float]
    applied_translation: bool
    raw_change_frac: float
    exafference_frac: float
    reafferent_frac: float
    expected_local_frac: float
    largest_region_frac: float
    modal_suspect: bool
    orienting_reflex: bool
    epoch: int
    epoch_reason: str
    exafference_boxes: list[BBox] = field(default_factory=list)
    attention_boxes: list[BBox] = field(default_factory=list)
    processing_ms: float = 0.0
    settle_quiet_ms: float = 0.0
    remapped_tracks: int = 0

    def summary_text(self) -> str:
        return (
            f"exafference={self.exafference_frac:.4f}, reafference={self.reafferent_frac:.4f}, "
            f"shift=({self.global_shift_px[0]:.1f},{self.global_shift_px[1]:.1f})px, "
            f"regions={len(self.exafference_boxes)}, orienting={int(self.orienting_reflex)}, epoch={self.epoch} ({self.epoch_reason})"
        )


class CorollaryEngine:
    """Retina + lateral geniculate + superior colliculus gating with motor corollary discharge.

    Three separated channels:
      1. reafferent: self-induced global translation (scroll/pan) and caret/cursor transients
      2. expected_local: small consequence footprint near recent click/type target
      3. exafference: residual external visual change not predicted by the motor ledger

    Habituation suppresses *recurrent predictable* tile activity (clocks, marquees),
    but allows surprises that deviate strongly from that tile's own amplitude baseline.
    """

    def __init__(self, cfg: PerceptionConfig | None = None):
        self.cfg = cfg or PerceptionConfig()
        self._prev_small: Optional[np.ndarray] = None
        self._prev_ts_ms: float = 0.0
        self._prev_seq: int = -1
        self._motor: deque[MotorEvent] = deque(maxlen=64)
        self._hann: Optional[np.ndarray] = None
        self._hab_occ: Optional[np.ndarray] = None
        self._hab_amp: Optional[np.ndarray] = None
        self._hab_m2: Optional[np.ndarray] = None
        self._grid_shape: tuple[int, int] = (0, 0)  # rows, cols
        self._cell_px = 16
        self.epoch = 0
        self.last_epoch_ms = 0.0
        self.last_external_change_ms = 0.0
        self.last_orienting_ms = -10_000.0
        self.viewport_shift_since_seq: dict[int, tuple[float, float]] = {}
        self._origin_anchor_seq: Optional[int] = None
        self._cum_shift: tuple[float, float] = (0.0, 0.0)
        self.stats = {
            "frames_processed": 0,
            "orienting_reflexes": 0,
            "translation_suppressions": 0,
            "epoch_bumps": 0,
            "processing_ms_sum": 0.0, "external_change_events": 0,
        }

    def post_motor(self, event: MotorEvent) -> None:
        self._motor.append(event)

    def notify_external_reset(self) -> None:
        """Reset anchor (e.g. window navigated to a completely different app/page)."""
        self._prev_small = None
        self._hab_occ = None

    def _track_seq_anchor(self, seq: int) -> None:
        if self._origin_anchor_seq is None or (self._cum_shift[0] == 0 and self._cum_shift[1] == 0):
            self._origin_anchor_seq = seq
            self._cum_shift = (0.0, 0.0)

    def process(self, frame: Frame, candidates: Optional[list[Candidate]] = None, tracker: Any = None) -> CorollarySignal:
        # Sensor capture timestamp governs temporal windows (valid for both live and replay streams);
        # wall monotonic clock is used ONLY to measure CPU processing cost.
        t0 = frame.timestamp_ms
        t_wall_start = now_ms()
        cfg = self.cfg
        self.stats["frames_processed"] += 1

        # Purge expired motor events
        while self._motor and self._motor[0].issued_ms + self._motor[0].ttl_ms < t0 - 500.0:
            self._motor.popleft()
        active_motor = [m for m in self._motor if m.active(t0)]

        # Downsample luminance for fast analysis
        g = frame.gray(max_width=cfg.analysis_width)
        sh, sw = g.shape
        scale_x = frame.width / sw
        scale_y = frame.height / sh
        t_sec_since_last = max(0.001, (t0 - self._prev_ts_ms) / 1000.0) if self._prev_small is not None else 1.0

        if self._prev_small is None or self._prev_small.shape != g.shape:
            self._prev_small = g.copy()
            self._prev_ts_ms = t0
            self._prev_seq = frame.seq
            self.last_external_change_ms = t0
            self._init_habit(sh, sw)
            self._cum_shift = (0.0, 0.0)
            self._origin_anchor_seq = frame.seq
            return self._make_signal(frame, t0, (0.0, 0.0), False, 1.0, 1.0, 0.0, 0.0, 1.0, False, True, "initial", [], [], t0 - t0)

        # --- Raw pixel change & luminance adaptation (magnocellular/parvocellular contrast channel) ---
        raw_f32 = g.astype(np.float32) - self._prev_small.astype(np.float32)
        brightness_shift = float(np.median(raw_f32))
        diff_signed = raw_f32 - brightness_shift
        diff = np.abs(diff_signed)
        raw_mask = diff >= cfg.motion_px_threshold
        raw_change_frac = float(raw_mask.mean())
        kernel = np.ones((2, 2), np.uint8)
        clean = cv2.morphologyEx(raw_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)

        # --- Corollary discharge: template spatial remapping (only with active motor prior) ---
        applied_translation = False
        dx_px = dy_px = 0.0
        reaf_mask = np.zeros_like(clean)
        scroll_motors = [m for m in active_motor if m.kind in ("scroll", "drag_pan") and (abs(m.expected_dy) > 0 or abs(m.expected_dx) > 0 or m.magnitude > 0)]
        explicit_scroll_dy = frame.metadata.get("self_scroll_delta_y")
        has_scroll_prior = bool(scroll_motors or (explicit_scroll_dy is not None and abs(float(explicit_scroll_dy)) > 0.5))

        if cfg.suppress_self_translation and has_scroll_prior and self._prev_small.shape == g.shape:
            reaf_mask, (mdx_s, mdy_s) = self._template_reafference_map(self._prev_small, g, clean)
            if int(reaf_mask.sum()) > 0:
                applied_translation = True
                self.stats["translation_suppressions"] += 1
            dx_px, dy_px = mdx_s * scale_x, mdy_s * scale_y
            # If explicit scroll delta sideband given, use exact delta for candidate remapping
            if explicit_scroll_dy is not None and abs(float(explicit_scroll_dy)) > 0.5:
                dx_px = -float(frame.metadata.get("self_scroll_delta_x", 0.0))
                dy_px = -float(explicit_scroll_dy)

        if tracker is not None and (abs(dx_px) > 0.05 or abs(dy_px) > 0.05):
            tracker.remap(dx_px, dy_px, t0)
        self._cum_shift = (self._cum_shift[0] + dx_px, self._cum_shift[1] + dy_px)
        self.viewport_shift_since_seq[frame.seq] = self._cum_shift
        if len(self.viewport_shift_since_seq) > 2000:
            cutoff = frame.seq - 1800
            self.viewport_shift_since_seq = {k: v for k, v in self.viewport_shift_since_seq.items() if k >= cutoff}

        # Habituation weights for recurrent background tiles
        self._apply_habituation(clean, diff, t_sec_since_last)
        weight_map = self._cell_weight_map(clean.shape)
        external_mask = clean & (~reaf_mask)
        exafference_frac = float((external_mask.astype(np.float32) * weight_map).sum() / max(1, clean.size))
        reafferent_frac = max(0.0, raw_change_frac - exafference_frac)

        # Expected local motor footprints (click ripple, typing caret area)
        local_mask = np.zeros((sh, sw), dtype=bool)
        expected_local_frac = 0.0
        for m in active_motor:
            if m.kind in ("click", "type", "key") and m.region is not None:
                x0 = max(0, int((m.region.x0 - frame.origin_x) / scale_x) - 3)
                y0 = max(0, int((m.region.y0 - frame.origin_y) / scale_y) - 3)
                x1 = min(sw, int((m.region.x1 - frame.origin_x) / scale_x) + 4)
                y1 = min(sh, int((m.region.y1 - frame.origin_y) / scale_y) + 4)
                if x1 > x0 and y1 > y0 and (x1 - x0) * (y1 - y0) < sh * sw * 0.25:
                    local_mask[y0:y1, x0:x1] = True
        expected_local = external_mask & local_mask
        expected_local_frac = float(expected_local.sum() / max(1, sh * sw))
        pure_external = external_mask & (~local_mask)

        # Connected components of pure external change
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(pure_external.astype(np.uint8), connectivity=8)
        boxes_s: list[tuple[BBox, float, float]] = []
        largest_frac = 0.0
        modal_suspect = False
        for i in range(1, num):
            x, y, w, h, area = [int(v) for v in stats[i]]
            if area < 18:
                continue
            bw_s = BBox(x * scale_x + frame.origin_x, y * scale_y + frame.origin_y, (x + w) * scale_x + frame.origin_x, (y + h) * scale_y + frame.origin_y)
            fill = area / max(1, w * h)
            frac = (w * h) / float(sw * sh)
            largest_frac = max(largest_frac, frac)
            # Modal-like signature: compact rectangular block with crisp rectangular silhouette
            if frac >= 0.04 and fill >= 0.55 and w >= 40 and h >= 25:
                modal_suspect = True
            score = (area / float(sw * sh)) * (0.5 + float(diff[y:y + h, x:x + w].mean()) / 64.0)
            boxes_s.append((bw_s, score, frac))

        pure_external_frac = float(pure_external.sum() / max(1, sh * sw))
        boxes_s.sort(key=lambda z: z[1], reverse=True)
        ex_boxes = [b for b, _, _ in boxes_s[:8]]

        # Orienting reflex: superior colliculus-like fast orienting to unexpected peripheral events
        strong_change = pure_external_frac >= cfg.min_external_change_frac
        orienting = False
        orient_reason = ""
        # Saccadic suppression window suppresses *motion*, never brand-new modal-like orienting transients
        in_saccadic = (t0 - self.last_epoch_ms) < cfg.saccadic_suppression_ms and epoch_recent_motion(self)
        if (modal_suspect and pure_external_frac >= cfg.min_external_change_frac) or (pure_external_frac >= cfg.orienting_change_frac and not in_saccadic):
            if cfg.orienting_reflex_enabled and (t0 - self.last_orienting_ms) >= 120.0:
                orienting = True
                self.last_orienting_ms = t0
                self.stats["orienting_reflexes"] += 1
                orient_reason = "orienting_reflex"

        # Epoch update: action-relevant state epoch, NOT incremented for pure self-translation
        epoch_reason = "static"
        if orienting:
            self._bump_epoch(t0, orient_reason)
            epoch_reason = orient_reason
        elif strong_change:
            if (t0 - self.last_external_change_ms) >= 100.0 and (t0 - self.last_epoch_ms) >= 140.0:
                self._bump_epoch(t0, "external_change")
                epoch_reason = "external_change"
        if strong_change or modal_suspect:
            self.last_external_change_ms = t0
            self.stats["external_change_events"] += 1

        # Attention saccade targets: exafferent regions first, then task-relevant candidates not yet fresh
        attn_boxes = list(ex_boxes[: cfg.max_crops])
        if candidates:
            scored_c = []
            for c in candidates:
                if not c.visible:
                    continue
                age_pen = min(1.0, max(0.0, (t0 - c.last_seen_ms) / 1000.0))
                speed = math.hypot(c.vx, c.vy) / 500.0
                scored_c.append((0.2 + age_pen * 0.2 + min(1.0, speed) * 0.8, c.bbox))
            scored_c.sort(key=lambda z: z[0], reverse=True)
            for _, b in scored_c:
                if len(attn_boxes) >= cfg.max_crops:
                    break
                if not any(b.iou(e) > 0.5 for e in attn_boxes):
                    attn_boxes.append(b)

        # Snapshot state
        self._prev_small = g.copy()
        self._prev_ts_ms = t0
        self._prev_seq = frame.seq
        ms = max(0.0, now_ms() - t_wall_start)
        self.stats["processing_ms_sum"] += ms
        return self._make_signal(
            frame, t0, (dx_px, dy_px), applied_translation, raw_change_frac, exafference_frac, reafferent_frac,
            expected_local_frac, largest_frac, modal_suspect, orienting, epoch_reason,
            ex_boxes, attn_boxes, ms, t0 - self.last_external_change_ms, len(candidates or []),
        )

    def _template_reafference_map(
        self, prev_g: np.ndarray, cur_g: np.ndarray, clean_mask: np.ndarray,
        search: int = 52, tile: int = 64,
    ) -> tuple[np.ndarray, tuple[float, float]]:
        """Non-overlapping tile template correspondence (corollary-gated spatial remapping).

        For each changed tile, finds best translation match and verifies pixel-level residual
        at the shifted source position. Tiles explained by translation are reafferent;
        unexplainable changed tiles remain exafferent. Zero coverage gaps.
        """
        sh, sw = prev_g.shape
        reaf_mask = np.zeros((sh, sw), dtype=bool)
        shifts_dx: list[float] = []
        shifts_dy: list[float] = []
        raw_f = clean_mask.astype(np.float32)
        for y0 in range(0, sh, tile):
            y1 = min(sh, y0 + tile)
            for x0 in range(0, sw, tile):
                x1 = min(sw, x0 + tile)
                if clean_mask[y0:y1, x0:x1].mean() < 0.06:
                    continue
                tpl = prev_g[y0:y1, x0:x1]
                th, tw = tpl.shape
                if th < 16 or tw < 16:
                    continue
                sx0, sy0 = max(0, x0 - search), max(0, y0 - search)
                sx1, sy1 = min(sw, x1 + search), min(sh, y1 + search)
                win = cur_g[sy0:sy1, sx0:sx1]
                if win.shape[0] < th or win.shape[1] < tw:
                    continue
                res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
                _, maxv, _, maxloc = cv2.minMaxLoc(res)
                if maxv < 0.72:
                    continue
                dx = (sx0 + maxloc[0]) - x0
                dy = (sy0 + maxloc[1]) - y0
                # Verify pixel residual at shifted source position over intersection of tile bounds
                cur_tile = cur_g[y0:y1, x0:x1]
                py0, py1 = y0 - dy, y1 - dy
                px0, px1 = x0 - dx, x1 - dx
                if py0 < 0 or px0 < 0 or py1 > sh or px1 > sw:
                    continue  # shifted source outside frame -> boundary, keep as residual for safety
                prev_shifted = prev_g[py0:py1, px0:px1]
                resid = float(np.mean(np.abs(prev_shifted.astype(np.int16) - cur_tile.astype(np.int16)) > 14))
                if resid <= 0.35:
                    reaf_mask[y0:y1, x0:x1] = True
                    if abs(dx) >= 2 or abs(dy) >= 2:
                        shifts_dx.append(float(dx))
                        shifts_dy.append(float(dy))
        med_dx = float(np.median(shifts_dx)) if shifts_dx else 0.0
        med_dy = float(np.median(shifts_dy)) if shifts_dy else 0.0
        return reaf_mask, (med_dx, med_dy)

    def _bump_epoch(self, t_ms: float, reason: str) -> None:
        self.epoch += 1
        self.last_epoch_ms = t_ms
        self.stats["epoch_bumps"] += 1

    def notify_action_commit(self, t_ms: float, reason: str = "action_commit") -> None:
        """Own committed action intentionally changes task state -> new semantic epoch."""
        self._bump_epoch(t_ms, reason)

    def _init_habit(self, sh: int, sw: int) -> None:
        rows = max(1, sh // self._cell_px)
        cols = max(1, sw // self._cell_px)
        self._grid_shape = (rows, cols)
        self._hab_occ = np.zeros((rows, cols), dtype=np.float32)
        self._hab_amp = np.zeros((rows, cols), dtype=np.float32)
        self._hab_m2 = np.full((rows, cols), 25.0, dtype=np.float32)

    def _apply_habituation(self, mask: np.ndarray, diff: np.ndarray, dt_s: float) -> np.ndarray:
        sh, sw = mask.shape
        if self._hab_occ is None or self._grid_shape != (max(1, sh // self._cell_px), max(1, sw // self._cell_px)):
            self._init_habit(sh, sw)
        lr = self.cfg.habituation_lr if self.cfg.habituation_enabled else 0.0
        self._last_cell_weights = []
        self._cell_w_cache = np.ones((self._grid_shape[0], self._grid_shape[1]), dtype=np.float32)
        rows, cols = self._grid_shape
        cell_px = self._cell_px
        for r in range(rows):
            y0, y1 = r * cell_px, min(sh, (r + 1) * cell_px)
            for c in range(cols):
                x0, x1 = c * cell_px, min(sw, (c + 1) * cell_px)
                m_sub = mask[y0:y1, x0:x1]
                d_sub = diff[y0:y1, x0:x1]
                act = 1.0 if float(m_sub.mean()) > 0.08 else 0.0
                amp = float(d_sub.mean()) if act else 0.0
                prev_amp = float(self._hab_amp[r, c])
                prev_var = float(self._hab_m2[r, c])
                if self.cfg.habituation_enabled and self._prev_small is not None and self.stats["frames_processed"] > 30:
                    self._hab_occ[r, c] = (1 - lr) * self._hab_occ[r, c] + lr * act
                    self._hab_amp[r, c] = (1 - lr) * prev_amp + lr * amp
                    self._hab_m2[r, c] = (1 - lr) * prev_var + lr * (amp - prev_amp) ** 2
                occ = float(self._hab_occ[r, c])
                std = math.sqrt(max(0.0, float(self._hab_m2[r, c])))
                surprise = amp > max(55.0, prev_amp + 3.0 * std + 12.0)
                if self.cfg.habituation_enabled and occ > 0.45 and not surprise:
                    w = self.cfg.habituation_suppress
                    self._cell_w_cache[r, c] = w
                    self._last_cell_weights.append((r, w))
        return self._cell_w_cache

    def _cell_weight_map(self, shape: tuple[int, int]) -> np.ndarray:
        sh, sw = shape
        wmap = np.ones((sh, sw), dtype=np.float32)
        cell_px = self._cell_px
        rows, cols = self._grid_shape
        for r in range(rows):
            y0, y1 = r * cell_px, min(sh, (r + 1) * cell_px)
            for c in range(cols):
                x0, x1 = c * cell_px, min(sw, (c + 1) * cell_px)
                wmap[y0:y1, x0:x1] = self._cell_w_cache[r, c]
        return wmap

    def viewport_shift_since(self, seq: int) -> tuple[float, float]:
        if seq in self.viewport_shift_since_seq:
            cur = self.viewport_shift_since_seq[max(self.viewport_shift_since_seq)]
            past = self.viewport_shift_since_seq[seq]
            return (cur[0] - past[0], cur[1] - past[1])
        return (0.0, 0.0)

    def _make_signal(self, frame: Frame, t_ms: float, shift: tuple[float, float], applied: bool,
                     raw_frac: float, ext_frac: float, reaf_frac: float, loc_frac: float,
                     largest: float, modal: bool, orienting: bool, reason: str,
                     ex_boxes: list[BBox], attn: list[BBox], proc_ms: float, quiet_ms: float = 0.0,
                     remapped: int = 0) -> CorollarySignal:
        return CorollarySignal(
            frame_seq=frame.seq, ts_ms=t_ms, global_shift_px=shift, applied_translation=applied,
            raw_change_frac=raw_frac, exafference_frac=ext_frac, reafferent_frac=reaf_frac,
            expected_local_frac=loc_frac, largest_region_frac=largest, modal_suspect=modal,
            orienting_reflex=orienting, epoch=self.epoch, epoch_reason=reason,
            exafference_boxes=ex_boxes, attention_boxes=attn, processing_ms=proc_ms,
            settle_quiet_ms=max(0.0, quiet_ms), remapped_tracks=remapped,
        )


def epoch_recent_motion(engine: CorollaryEngine) -> bool:
    return bool(engine._motor and any(m.kind == "scroll" for m in list(engine._motor)[-2:]))


def _pair_shift_patch(self: CorollaryEngine, ref_frame: Frame, cur_frame: Frame) -> tuple[float, float]:
    """Estimate global content displacement in SCREEN pixels from ref_frame to cur_frame."""
    g0 = ref_frame.gray(max_width=self.cfg.analysis_width).astype(np.float32)
    g1 = cur_frame.gray(max_width=self.cfg.analysis_width).astype(np.float32)
    if g0.shape != g1.shape or g0.size == 0:
        return (0.0, 0.0)
    sh, sw = g0.shape
    hann = self._hann if (self._hann is not None and self._hann.shape == (sh, sw)) else cv2.createHanningWindow((sw, sh), cv2.CV_32F)
    (dx_a, dy_a), _ = cv2.phaseCorrelate(g0, g1, hann)
    return (dx_a * (cur_frame.width / sw), dy_a * (cur_frame.height / sh))


CorollaryEngine.estimate_pair_shift = _pair_shift_patch  # type: ignore[attr-defined]
