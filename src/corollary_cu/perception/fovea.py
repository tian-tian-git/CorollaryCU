from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Optional

from PIL import Image, ImageDraw, ImageFont

from ..config import PerceptionConfig
from ..coords import AffineMap
from ..types import BBox, Candidate, CropEvidence, Frame, ObservationPacket, now_ms
from .budget import ModelTokenProfile
from .corollary import CorollarySignal
from .tracker import text_similarity


@dataclass(slots=True)
class BuiltObservation:
    packet: ObservationPacket
    overview_map: AffineMap
    crop_maps: dict[str, AffineMap]


def _nms_boxes(items: list[tuple[float, BBox, str]], iou_thresh: float = 0.45, limit: int = 3) -> list[tuple[float, BBox, str]]:
    items = sorted(items, key=lambda x: x[0], reverse=True)
    kept: list[tuple[float, BBox, str]] = []
    for item in items:
        _, b, _ = item
        if b.area < 400:
            continue
        if any(b.iou(k[1]) > iou_thresh for k in kept):
            continue
        kept.append(item)
        if len(kept) >= limit:
            break
    return kept


class FoveatedBuilder:
    """Builds compact, position-explicit visual evidence for planner and localizer."""

    def __init__(self, cfg: PerceptionConfig | None = None, token_profile: ModelTokenProfile | None = None):
        self.cfg = cfg or PerceptionConfig()
        self.tp = token_profile or ModelTokenProfile()

    def build(
        self,
        frame: Frame,
        signal: CorollarySignal,
        candidates: list[Candidate],
        task_text: str = "",
        narration: str = "",
        mode: Literal["foveated", "full", "overview"] = "foveated",
        max_tokens: int | None = None,
        include_exafference_only_crops: bool = False,
    ) -> BuiltObservation:
        budget = max_tokens or self.cfg.max_visual_tokens
        # Overview (coarse peripheral vision)
        ov_bytes, ow, oh = frame.encode("jpeg", self.cfg.jpeg_quality, max_side=self.cfg.overview_max_side)
        ov_tokens = self.tp.image_tokens(ow, oh)

        # Candidate relevance ranking (text only sidecar, no stale screenshots)
        cand_scored: list[tuple[float, Candidate]] = []
        for c in candidates:
            if not c.visible or not c.enabled:
                continue
            sim = text_similarity(task_text, c.label) if task_text and c.label else 0.0
            rel = sim * 3.0 + (0.3 if c.source in ("dom", "ax") else 0.1) + min(0.5, c.confidence * 0.3)
            # Candidate overlap with current exafference region
            for eb in signal.exafference_boxes:
                if c.bbox.iou(eb) > 0.05 or eb.contains(c.bbox.center):
                    rel += 0.6
                    break
            cand_scored.append((rel, c))
        cand_scored.sort(key=lambda z: z[0], reverse=True)
        # Registry keeps full candidate pool for programmatic planners; ONLY prompt table text applies row budget
        top_cands = [c for _, c in cand_scored[: max(120, self.cfg.candidate_table_rows)]]

        crops: list[CropEvidence] = []
        crop_maps: dict[str, AffineMap] = {}
        if mode == "foveated":
            # Attention proposals: exafference (0.6 weight) + task-relevant candidates (0.4) + moving tracks
            proposals: list[tuple[float, BBox, str]] = []
            for i, eb in enumerate(signal.exafference_boxes):
                ctx = self._context_crop(eb, frame, mult=2.2, min_side=180)
                proposals.append((2.0 - i * 0.15, ctx, f"exafference_{i}"))
            for rel, c in cand_scored[:12]:
                if rel < 0.5:
                    continue
                ctx = self._context_crop(c.bbox, frame, mult=1.5, min_side=200)
                proposals.append((min(1.8, rel), ctx, f"target_{c.cid}"))
            kept = _nms_boxes(proposals, iou_thresh=0.45, limit=self.cfg.max_crops)

            # Greedy budget selection: estimate tokens, drop lowest value crops first
            tmp: list[tuple[int, CropEvidence, AffineMap]] = []
            for rank, (score, box, label) in enumerate(kept):
                cf, actual_box = frame.crop(box)
                # Preserve native pixel detail up to 720px side
                cbytes, cw, ch = cf.encode("jpeg", 90, max_side=720)
                ctok = self.tp.image_tokens(cw, ch)
                cid = f"r{rank}"
                ce = CropEvidence(cid, actual_box, cw, ch, cbytes, "jpeg", label, ctok)
                amap = AffineMap(actual_box.x0, actual_box.y0, actual_box.w, actual_box.h, cw, ch)
                tmp.append((int(score * 1000), ce, amap))

            # Fit budget: overview shrinks toward 640px before dropping foveal crops
            cur_max_side = self.cfg.overview_max_side
            while ov_tokens + sum(x[1].estimated_tokens for x in tmp) > budget and cur_max_side > 640:
                cur_max_side = max(640, int(cur_max_side * 0.85))
                s = cur_max_side / max(frame.width, frame.height)
                nw, nh = max(1, int(frame.width * s)), max(1, int(frame.height * s))
                ov_im = frame.to_pil().resize((nw, nh), Image.Resampling.LANCZOS)
                import io
                buf = io.BytesIO()
                ov_im.save(buf, format="JPEG", quality=self.cfg.jpeg_quality)
                ow, oh = ov_im.size
                ov_bytes = buf.getvalue()
                ov_tokens = self.tp.image_tokens(ow, oh)

            while tmp and ov_tokens + sum(x[1].estimated_tokens for x in tmp) > budget:
                tmp.pop()  # lowest score last (already sorted by score desc)

            for _, ce, amap in tmp:
                crops.append(ce)
                crop_maps[ce.crop_id] = amap

        transport_bytes = len(ov_bytes) + sum(len(c.image_bytes) for c in crops)
        est_tokens = ov_tokens + sum(c.estimated_tokens for c in crops)
        pkt = ObservationPacket(
            obs_id=f"obs-{frame.seq}",
            seq=frame.seq,
            epoch=signal.epoch,
            capture_ts_ms=frame.timestamp_ms,
            overview_bytes=ov_bytes,
            overview_w=ow,
            overview_h=oh,
            source_w=frame.width,
            source_h=frame.height,
            crops=crops,
            candidates=top_cands,
            estimated_visual_tokens=est_tokens,
            transport_bytes=transport_bytes,
            exafference_summary=signal.summary_text(),
            reafferent_summary=f"reafferent_frac={signal.reafferent_frac:.4f}, shift={signal.global_shift_px[0]:.1f},{signal.global_shift_px[1]:.1f}",
            narration=narration,
            change_regions=signal.exafference_boxes,
            metadata={
                "mode": mode,
                "raw_reafferent_frac": signal.reafferent_frac,
                "exafference_frac": signal.exafference_frac,
            },
        )
        return BuiltObservation(pkt, AffineMap(frame.origin_x, frame.origin_y, frame.width, frame.height, ow, oh), crop_maps)

    @staticmethod
    def _context_crop(box: BBox, frame: Frame, mult: float = 2.0, min_side: float = 200.0) -> BBox:
        c = box.center
        hw = max(min_side / 2.0, box.w * mult / 2.0)
        hh = max(min_side / 2.0, box.h * mult / 2.0)
        return BBox(c.x - hw, c.y - hh, c.x + hw, c.y + hh).clamp(frame.origin_x + frame.width, frame.origin_y + frame.height)

    @staticmethod
    def render_som_overlay(frame: Frame, candidates: list[Candidate]) -> bytes:
        im = frame.to_pil()
        draw = ImageDraw.Draw(im)
        for c in candidates:
            if not c.visible:
                continue
            x0, y0, x1, y1 = c.bbox.x0 - frame.origin_x, c.bbox.y0 - frame.origin_y, c.bbox.x1 - frame.origin_x, c.bbox.y1 - frame.origin_y
            draw.rectangle((x0, y0, x1, y1), outline=(0, 190, 220), width=2)
            tag = c.cid
            draw.rectangle((x0, max(0, y0 - 14), x0 + 10 + 6 * len(tag), max(0, y0 - 14) + 14), fill=(0, 160, 190))
            draw.text((x0 + 2, max(0, y0 - 13)), tag, fill=(255, 255, 255))
        import io
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        return buf.getvalue()
