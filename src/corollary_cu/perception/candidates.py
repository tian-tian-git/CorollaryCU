from __future__ import annotations

import json
from typing import Any, Optional

from ..types import BBox, Candidate, Frame, now_ms


class DomCandidateProvider:
    """Optional structured sideband for Playwright pages. Explicitly audited."""

    def __init__(self, page: Any):
        self.page = page
        self.extractions = 0

    async def extract(self, frame: Frame, max_items: int = 120) -> list[Candidate]:
        self.extractions += 1
        raw = await self.page.evaluate(
            """() => {
            const sel = 'button, a[href], input, textarea, select, summary, [role="button"], [role="link"], [role="checkbox"], [contenteditable="true"], [tabindex]';
            const els = Array.from(document.querySelectorAll(sel));
            const out = [];
            for (const el of els.slice(0, 500)) {
                const r = el.getBoundingClientRect();
                if (r.width < 2 || r.height < 2 || r.bottom < 0 || r.right < 0 || r.top > innerHeight || r.left > innerWidth) continue;
                const cs = getComputedStyle(el);
                if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') < 0.15) continue;
                const tag = el.tagName.toLowerCase();
                const role = el.getAttribute('role') || tag;
                const label = (el.getAttribute('aria-label') || el.innerText || el.getAttribute('placeholder') || el.value || '').trim().slice(0, 60);
                out.push({
                    label, role, x0: r.left, y0: r.top, x1: r.right, y1: r.bottom,
                    enabled: !el.disabled, tabindex: el.tabIndex,
                    tag
                });
            }
            return {items: out, innerWidth, innerHeight, dpr: devicePixelRatio, scrollX, scrollY};
        }"""
        )
        items = raw.get("items", [])[:max_items]
        # Convert CSS viewport coords to frame's canonical screen coords
        iw = max(1.0, float(raw.get("innerWidth", frame.width)))
        ih = max(1.0, float(raw.get("innerHeight", frame.height)))
        sx_scale = frame.width / iw
        sy_scale = frame.height / ih
        t = now_ms()
        out: list[Candidate] = []
        for it in items:
            out.append(Candidate(
                cid="",
                bbox=BBox(
                    frame.origin_x + float(it["x0"]) * sx_scale,
                    frame.origin_y + float(it["y0"]) * sy_scale,
                    frame.origin_x + float(it["x1"]) * sx_scale,
                    frame.origin_y + float(it["y1"]) * sy_scale,
                ),
                label=it["label"], role=it["role"], source="dom", confidence=1.0,
                enabled=bool(it.get("enabled", True)), last_seen_ms=t, first_seen_ms=t,
                extra={"css_bbox": [it["x0"], it["y0"], it["x1"], it["y1"]], "scroll_x": raw.get("scrollX", 0), "scroll_y": raw.get("scrollY", 0)},
            ))
        return out


def cv_button_candidates(frame: Frame, max_boxes: int = 24) -> list[Candidate]:
    """Pure-pixel dorsal-stream button proposals for white-on-color controls.

    Finds compact, saturated rounded rectangles (typical UI buttons/badges) so
    local ROI OCR can read them at native resolution with auto-inversion, without
    relying on DOM or whole-screen grayscale OCR.
    """
    import cv2
    import numpy as np
    hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
    # Saturation high enough to distinguish colored controls from white/gray panels
    mask = ((hsv[:, :, 1] > 95) & (hsv[:, :, 2] > 60)).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: list[Candidate] = []
    t = now_ms()
    proposals: list[tuple[int, BBox]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < 1800 or area > 180000 or w < 50 or h < 22 or h > 90:
            continue
        aspect = w / max(1.0, h)
        if aspect < 1.3 or aspect > 10.0:
            continue
        # Reject telemetry bar chart bars / tiny icons by rectangular fill ratio
        rect_area = w * h
        fill = cv2.contourArea(cnt) / max(1.0, rect_area)
        if fill < 0.72:
            continue
        sb = BBox(x + frame.origin_x, y + frame.origin_y, x + w + frame.origin_x, y + h + frame.origin_y)
        proposals.append((area, sb))
    proposals.sort(key=lambda z: z[0], reverse=True)
    for _, sb in proposals[:max_boxes]:
        out.append(Candidate("", sb, "", "button", "cv", 0.7, last_seen_ms=t, first_seen_ms=t))
    return out
