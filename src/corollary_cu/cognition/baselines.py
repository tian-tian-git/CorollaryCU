from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

import numpy as np

from ..capture.stream_hub import StreamHub
from ..types import Frame, now_ms
from ..models.base import VisionModel, ModelUsage
from ..models.openai_compat import b64_data_uri


class Stage1PixelGate:
    """Wraps upstream NightWatch ChangeDetector (or equivalent OpenCV fallback)."""

    def __init__(self, full_size: tuple[int, int], upstream_cls: Any = None, small_width: int = 480, pix_thresh: int = 16, min_frac: float = 0.0004, min_area: int = 6):
        self.full_size = full_size
        if upstream_cls is not None:
            self.det = upstream_cls(full_size, small_width=small_width, pix_thresh=pix_thresh, min_frac=min_frac, min_area=min_area, benign_regions=[])
            self.upstream = True
        else:
            self.det = None
            self.upstream = False
            self.small_w = small_width
            self.scale = full_size[0] / small_width
            self.pix_thresh = pix_thresh
            self.min_frac = min_frac
            self.min_area = min_area

    def compare(self, a_gray_small: np.ndarray, b_gray_small: np.ndarray, scale_to_full: tuple[float, float] | None = None):
        if self.det is not None:
            return self.det.compare(a_gray_small, b_gray_small)
        # Equivalent fallback matching NightWatch diff.py semantics (dilate iter=2, component area on orig mask)
        import scipy.ndimage as ndi
        mask = np.abs(a_gray_small.astype(np.int16) - b_gray_small.astype(np.int16)) > self.pix_thresh
        if not mask.any():
            return type("Ch", (), {"frac": 0.0, "boxes": [], "significant": False, "union": None})()
        lab, _ = ndi.label(ndi.binary_dilation(mask, iterations=2))
        boxes, kept = [], np.zeros_like(mask)
        for i, sl in enumerate(ndi.find_objects(lab), start=1):
            if sl is None:
                continue
            comp = (lab[sl] == i) & mask[sl]
            area = int(comp.sum())
            if area < self.min_area:
                continue
            ys, xs = np.nonzero(comp)
            boxes.append((int(xs.min() + sl[1].start), int(ys.min() + sl[0].start), int(xs.max() + sl[1].start), int(ys.max() + sl[0].start)))
            kept[sl] |= comp
        frac = float(kept.mean())
        full_boxes = boxes
        if scale_to_full is None:
            scale_to_full = (self.full_size[0] / mask.shape[1], self.full_size[1] / mask.shape[0])
        boxes = [(int(x0 * scale_to_full[0]), int(y0 * scale_to_full[1]), int(x1 * scale_to_full[0]), int(y1 * scale_to_full[1])) for x0, y0, x1, y1 in boxes]
        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return type("Ch", (), {"frac": frac, "boxes": boxes, "significant": frac >= self.min_frac and bool(boxes), "union": (min([b[0] for b in boxes]), min([b[1] for b in boxes]), max([b[2] for b in boxes]), max([b[3] for b in boxes])) if boxes else None})()


def small_gray(frame: Frame, width: int = 480) -> np.ndarray:
    import cv2
    h, w = frame.rgb.shape[:2]
    hh = max(1, int(round(h * width / w)))
    r = cv2.resize(frame.rgb, (width, hh), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(r, cv2.COLOR_RGB2GRAY)


async def fixed_post_wait(sleep_s: float = 2.0, action_kind: str = "") -> str:
    """NightWatch fixed branch: sleeps pause * (2 if act.kind == 'wait' else 1)."""
    mult = 2.0 if action_kind == "wait" else 1.0
    await asyncio.sleep(sleep_s * mult)
    return "fixed"


async def nightwatch_pixel_post_wait(
    stream: StreamHub,
    pre: Frame,
    action_kind: str = "",
    gate: Optional[Stage1PixelGate] = None,
    quiet_s: float = 0.6,
    no_effect_timeout_s: float = 0.6,
    max_wait_s: float = 10.0,
    wait_action_s: float = 3.0,
) -> tuple[str, float]:
    """Exact NightWatch `post == "pixel"` branch (loop.py lines 524-589).

    - moving = stage1 significant between consecutive stream frames
    - any_change = stage1 significant between pre (pre-action) and current frame
    - returns pixel_stable when any_change and quiet >= quiet_s
    - returns no_effect_timeout when not any_change and seen_after and elapsed >= no_eff
    """
    t_done = now_ms()
    max_wait = max_wait_s
    no_eff = wait_action_s if action_kind == "wait" else no_effect_timeout_s
    last_idx = pre.seq
    any_change = False
    quiet_since: Optional[float] = None
    seen_after = False
    polls = 0

    # Ensure fresh comparison starting from pre
    prev = pre
    while True:
        f = await stream.wait_new(last_idx, timeout_s=0.1)
        el = (now_ms() - t_done) / 1000.0
        if f is not None:
            last_idx = f.seq
            # Capture start time after action (use metadata if present, else arrival)
            cap_t = float(f.metadata.get("capture_start_ms", f.timestamp_ms))
            seen_after = seen_after or (cap_t >= t_done - 1.0)
            # Frame preceding f in stream
            prev_f = stream.prev_of(f) or prev
            ch_mov = gate.compare(small_gray(prev_f), small_gray(f)) if gate is not None else _simple_sig(prev_f, f)
            moving = bool(ch_mov and ch_mov.significant)
            ch_pre = gate.compare(small_gray(pre), small_gray(f)) if gate is not None else _simple_sig(pre, f)
            any_change = any_change or bool(ch_pre.significant)
            quiet_since = None if moving else (quiet_since if quiet_since is not None else f.timestamp_ms)
            quiet_s_el = max(0.0, (f.timestamp_ms - quiet_since) / 1000.0) if quiet_since is not None else 0.0
            polls += 1
            if any_change and quiet_s_el >= quiet_s:
                return "pixel_stable", (now_ms() - t_done)
        if not any_change and seen_after and el >= no_eff:
            return "no_effect_timeout", (now_ms() - t_done)
        if el >= max_wait:
            return "max_wait", (now_ms() - t_done)
        await asyncio.sleep(0.01)


def _simple_sig(a: Frame, b: Frame) -> Any:
    ga, gb = small_gray(a), small_gray(b)
    mask = np.abs(ga.astype(np.int16) - gb.astype(np.int16)) > 16
    frac = float(mask.mean())
    sig = frac >= 0.0004
    return type("Ch", (), {"significant": sig, "frac": frac})()


class KeyframeCollector:
    """Inter-observation keyframe sampler.

    - mode='pixel': AOI Stage-1 pixel gate (64x64 gray diff>10 fraction>=1%, max 5), explicitly labeled pixel-only.
    - mode='dual' with embed_fn: full AOI two-stage algorithm (pixel gate + cosine CLIP-style gate theta=0.04
      + pixel_capture_threshold=0.03, re-anchoring on emission, at most max_keyframes=5).
    """

    def __init__(self, mode: str = "pixel", pixel_threshold: float = 0.01, theta: float = 0.04, pixel_capture_threshold: float = 0.03, max_keyframes: int = 5, embed_fn: Optional[Callable[[Frame], Awaitable[np.ndarray]]] = None):
        self.mode = mode
        self.pixel_threshold = pixel_threshold
        self.theta = theta
        self.pixel_capture_threshold = pixel_capture_threshold
        self.max_keyframes = max_keyframes
        self.embed_fn = embed_fn
        self._items: list[Frame] = []
        self._last_gray64: Optional[np.ndarray] = None
        self._anchor: Optional[np.ndarray] = None
        self.stats = {"sampled": 0, "pixel_passed": 0, "emitted": 0}

    @staticmethod
    def ratio_64(f: Frame) -> np.ndarray:
        import cv2
        return cv2.resize(f.gray(max_width=64), (64, 64), interpolation=cv2.INTER_LINEAR)

    async def sample(self, f: Frame) -> None:
        self.stats["sampled"] += 1
        g = self.ratio_64(f)
        ratio = 1.0
        if self._last_gray64 is not None:
            ratio = float(np.mean(np.abs(g.astype(np.int16) - self._last_gray64.astype(np.int16)) > 10))
            if ratio < self.pixel_threshold:
                return
        self._last_gray64 = g
        self.stats["pixel_passed"] += 1
        if self.mode == "pixel" or self.embed_fn is None:
            self._items.append(f)
            self.stats["emitted"] += 1
            return
        emb = await self.embed_fn(f)
        emb = emb / (np.linalg.norm(emb) + 1e-9)
        if self._anchor is None:
            self._anchor = emb
            self._items.append(f)
            self.stats["emitted"] += 1
            return
        dist = float(1.0 - np.dot(emb, self._anchor))
        if dist >= self.theta or ratio >= self.pixel_capture_threshold:
            self._anchor = emb
            self._items.append(f)
            self.stats["emitted"] += 1

    def get_and_reset(self) -> list[Frame]:
        # Upstream AOI get_and_reset returns last max_keyframes and clears buffer
        out = self._items[-self.max_keyframes:]
        self._items.clear()
        return out


def build_aoi_messages(
    context_text: str,
    images: list[Any],
    task_instruction: str,
    narration_instruction: str,
    layout: str = "official",
    pil_to_base64_fn: Optional[Callable] = None,
) -> list[dict[str, Any]]:
    """AOI prompt format.

    layout='official': exact _openai_compat_call ordering:
        [context_text, image1..imageN, 'Task: ...' + NARRATION_INSTRUCTION]
    layout='cache_prefix': static Task+NARRATION first, then images, then dynamic context
        (preserves instruction prefix cache when context text changes, same semantic content).
    """
    def enc(im: Any) -> str:
        if isinstance(im, (bytes, bytearray)):
            return b64_data_uri(bytes(im), "jpeg")
        if pil_to_base64_fn is not None:
            return "data:image/png;base64," + pil_to_base64_fn(im)
        import io, base64
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    task_part = {"type": "text", "text": f"Task: {task_instruction}{narration_instruction}"}
    img_parts = [{"type": "image_url", "image_url": {"url": enc(im)}} for im in images]
    if layout == "cache_prefix":
        content = [task_part] + img_parts
        if context_text.strip():
            content.append({"type": "text", "text": context_text})
    else:
        content = []
        if context_text.strip():
            content.append({"type": "text", "text": context_text})
        content += img_parts + [task_part]
    return [{"role": "user", "content": content}]
