from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal, Optional

from ..perception.fovea import FoveatedBuilder
from ..perception.tracker import CandidateTracker, text_similarity
from ..types import Action, BBox, Candidate, Frame, Point, now_ms
from ..coords import AffineMap
from ..models.openai_compat import build_single_image_prompt, parse_point_from_text, parse_json_loose
from ..models.base import VisionModel


@dataclass(slots=True)
class GroundingResult:
    point: Optional[Point]
    cid: Optional[str]
    bbox: Optional[BBox]
    method: str
    confidence: float
    calls_vlm: int
    latency_ms: float
    tokens: int
    raw_text: str = ""


class DecoupledGrounder:
    """Spatial localizer with hard architectural isolation from visual history.

    Design rule:
        planner/history -> semantic target descriptor (what)
        current frame ONLY + target descriptor -> spatial location (where)

    Method signature deliberately accepts NO history images or prior screenshots.
    """

    def __init__(
        self,
        model: Optional[VisionModel] = None,
        coord_mode: Literal["pixels", "norm1000"] = "norm1000",
        snap_px: float = 22.0,
        ocr_engine: Any = None,
    ):
        self.model = model
        self.coord_mode = coord_mode
        self.snap_px = snap_px
        self.ocr = ocr_engine

    async def ground_current(
        self,
        frame: Frame,
        target_query: str,
        action_kind: str = "click",
        candidates: Optional[list[Candidate]] = None,
        text_to_type: str = "",
        foveal_fallback: bool = True,
        force_vlm: bool = False,
    ) -> GroundingResult:
        t0 = time.perf_counter()
        cands = candidates or []
        # 1. Fast local lexical + spatial grounding over tracked candidates (zero VLM tokens)
        if not force_vlm and target_query:
            scored = []
            for c in cands:
                if not c.visible or not c.enabled:
                    continue
                s = text_similarity(target_query, c.label)
                scored.append((s * max(0.5, c.confidence), s, c))
            scored.sort(key=lambda z: z[0], reverse=True)
            if scored and scored[0][1] >= 0.72 and (len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.14):
                best = scored[0][2]
                # Live pixel verification: never trust stored label without confirming current frame ROI text
                verified_live = True
                if self.ocr is not None:
                    try:
                        roi_lines = await self.ocr.read_async(frame, best.bbox.expand(4, frame.origin_x + frame.width, frame.origin_y + frame.height), single_line=True)
                        roi_text = " ".join(ln.text for ln in roi_lines if ln.confidence >= 0.4)
                        verified_live = bool(roi_text and (text_similarity(target_query, roi_text) >= 0.58 or target_query.lower() in roi_text.lower()))
                    except Exception:
                        verified_live = False
                if verified_live:
                    pt = best.bbox.center
                    return GroundingResult(pt, best.cid, best.bbox, "local_candidate_verified_live_ocr", scored[0][1], 0, (time.perf_counter() - t0) * 1000, 0)
                # Cached label failed live check -> fall through to fresh button OCR on current frame

        # 1b. Pure-vision colored-button proposals + native ROI OCR (catches white text on colored buttons)
        ocr_used = 0
        if not force_vlm and self.ocr is not None and target_query:
            from ..perception.candidates import cv_button_candidates
            btn_boxes = cv_button_candidates(frame)
            query_has_cjk = any(ord(ch) > 127 for ch in target_query)
            lang = "chi_sim+eng" if query_has_cjk else "eng"
            import asyncio as _asyncio
            ocr_dets: list[Candidate] = []
            roi_results = await _asyncio.gather(
                *[self.ocr.read_async(frame, bb.bbox, single_line=True, lang=lang) for bb in btn_boxes[:16]],
                self.ocr.read_async(frame, lang=lang),
                return_exceptions=True,
            )
            for res in roi_results[:-1]:
                if isinstance(res, Exception):
                    continue
                for ln in res:
                    ocr_dets.append(Candidate("", ln.bbox.expand(6, frame.origin_x + frame.width, frame.origin_y + frame.height), ln.text, "button", "ocr", ln.confidence, last_seen_ms=now_ms()))
            full_lines = roi_results[-1] if not isinstance(roi_results[-1], Exception) else []
            for ln in full_lines:
                ocr_dets.append(Candidate("", ln.bbox.expand(4), ln.text, "text", "ocr", ln.confidence, last_seen_ms=now_ms()))
            ocr_scored = []
            for c in ocr_dets:
                s = text_similarity(target_query, c.label)
                if s >= 0.55:
                    ocr_scored.append((s * max(0.5, c.confidence), s, c))
            ocr_scored.sort(key=lambda z: z[0], reverse=True)
            if ocr_scored and (len(ocr_scored) == 1 or ocr_scored[0][0] - ocr_scored[1][0] >= 0.08 or ocr_scored[0][1] >= 0.85):
                best = ocr_scored[0][2]
                return GroundingResult(best.bbox.center, None, best.bbox, "cv_button_roi_ocr", ocr_scored[0][1], 0, (time.perf_counter() - t0) * 1000, 0)

        # 2. Current-frame-only VLM grounding (single image -> unambiguous coordinate frame)
        vlm_calls = 0
        tokens = 0
        raw_text = ""
        if self.model is not None:
            candidates_summary = cands[:32]
            cand_table = "cid|role|label|bbox_px\n" + "\n".join(c.summary() for c in candidates_summary)
            grounding_mode = "cid" if (cands and not force_vlm and len(cands) <= 40) else "point"
            # Prefer point on single current image for general grounding precision; use cid if requested table small
            grounding_mode = "point"
            ov_bytes, ow, oh = frame.encode("jpeg", 88)
            amap = AffineMap(frame.origin_x, frame.origin_y, frame.width, frame.height, ow, oh)
            msgs = build_single_image_prompt(
                f"Locate the UI element matching this target description: {target_query!r}.",
                ov_bytes, ow, oh, self.coord_mode, grounding=grounding_mode,
            )
            resp = await self.model.complete_messages(msgs, max_tokens=64, temperature=0.0)
            vlm_calls += 1
            tokens += resp.usage.prompt_tokens + resp.usage.completion_tokens
            raw_text = resp.text
            if resp.error:
                return GroundingResult(None, None, None, f"vlm_error:{resp.error[:40]}", 0.0, vlm_calls, (time.perf_counter() - t0) * 1000, tokens, raw_text)
            px_pt, src = parse_point_from_text(resp.text, ow, oh, self.coord_mode)
            if px_pt is not None:
                sp = amap.model_to_screen(px_pt[0], px_pt[1], "pixels")
                # Snap to current candidate bbox if point lands inside or very close
                snapped = self._snap(sp, cands)
                if snapped is not None:
                    return GroundingResult(snapped.bbox.center, snapped.cid, snapped.bbox, f"vlm_point_snapped:{src}", 0.85, vlm_calls, (time.perf_counter() - t0) * 1000, tokens, raw_text)
                # Second-chance local check if target point overlaps high-confidence candidate
                for c in cands:
                    if c.bbox.contains(sp):
                        return GroundingResult(sp, c.cid, c.bbox, f"vlm_point_in_candidate:{src}", 0.8, vlm_calls, (time.perf_counter() - t0) * 1000, tokens, raw_text)
                return GroundingResult(sp, None, BBox(sp.x - 16, sp.y - 16, sp.x + 16, sp.y + 16), f"vlm_point:{src}", 0.65, vlm_calls, (time.perf_counter() - t0) * 1000, tokens, raw_text)

            # Foveal fallback: single crop image centered on best local hint or center
            if foveal_fallback and cands:
                hint = cands[0].bbox if cands else BBox(frame.width * 0.3, frame.height * 0.3, frame.width * 0.7, frame.height * 0.7)
                sub, abox = frame.crop(hint.expand(100), pad=0)
                cb, cw, ch = sub.encode("jpeg", 92)
                camap = AffineMap(abox.x0, abox.y0, abox.w, abox.h, cw, ch)
                msgs2 = build_single_image_prompt(f"Locate {target_query!r} inside this close-up crop.", cb, cw, ch, self.coord_mode, grounding="point")
                r2 = await self.model.complete_messages(msgs2, max_tokens=64, temperature=0.0)
                vlm_calls += 1
                tokens += r2.usage.prompt_tokens + r2.usage.completion_tokens
                raw_text += "\n" + r2.text
                p2, _ = parse_point_from_text(r2.text, cw, ch, self.coord_mode)
                if p2 is not None:
                    sp = camap.model_to_screen(p2[0], p2[1], "pixels")
                    snapped = self._snap(sp, cands)
                    if snapped:
                        return GroundingResult(snapped.bbox.center, snapped.cid, snapped.bbox, "foveal_crop_snapped", 0.8, vlm_calls, (time.perf_counter() - t0) * 1000, tokens, raw_text)
                    return GroundingResult(sp, None, None, "foveal_crop_point", 0.65, vlm_calls, (time.perf_counter() - t0) * 1000, tokens, raw_text)

        return GroundingResult(None, None, None, "no_grounding", 0.0, vlm_calls, (time.perf_counter() - t0) * 1000, tokens, raw_text)

    def _snap(self, sp: Point, cands: list[Candidate]) -> Optional[Candidate]:
        best: tuple[float, Optional[Candidate]] = (1e9, None)
        for c in cands:
            if not c.visible or not c.enabled:
                continue
            if c.bbox.contains(sp):
                # Inside target: prefer smallest box containing point (specific child control)
                area = c.bbox.area
                if area < best[0]:
                    best = (area, c)
            else:
                cx, cy = c.bbox.center.x, c.bbox.center.y
                dist = ((cx - sp.x) ** 2 + (cy - sp.y) ** 2) ** 0.5
                if dist < self.snap_px and dist < best[0]:
                    best = (dist, c)
        return best[1]
