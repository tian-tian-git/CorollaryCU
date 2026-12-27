from __future__ import annotations

import asyncio
import hashlib
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from ..types import BBox, Candidate, Frame, now_ms


@dataclass(slots=True)
class OcrLine:
    text: str
    confidence: float
    bbox: BBox  # screen coordinates


def find_tessdata() -> Optional[str]:
    candidates = []
    for env in ("COROLLARY_TESSDATA_DIR", "TESSDATA_PREFIX"):
        if os.environ.get(env):
            candidates.append(Path(os.environ[env]))
    candidates += [
        Path.home() / ".cache" / "corollary_cu" / "tessdata",
        Path("/tmp/tessdata"),
        Path("/usr/share/tesseract-ocr/5/tessdata"),
        Path("/usr/share/tesseract-ocr/4.00/tessdata"),
        Path("/opt/homebrew/share/tessdata"),
        Path("/usr/local/share/tessdata"),
    ]
    for p in candidates:
        if (p / "eng.traineddata").exists():
            return str(p)
    return None


class OcrEngine:
    """Persistent in-process Tesseract OCR (tesserocr) with content-hash caching.

    Falls back to RapidOCR if tesserocr is unavailable. Thread-local C++ API
    instances are used because PyTessBaseAPI is not thread-safe across threads.
    """

    def __init__(self, tessdata_dir: str | None = None, cache_size: int = 1024, prefer_lang: str = "eng"):
        self.tessdata_dir = tessdata_dir or find_tessdata()
        self.cache_size = cache_size
        self.prefer_lang = prefer_lang
        self._local = threading.local()
        self._cache: OrderedDict[str, list[OcrLine]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._sem = asyncio.Semaphore(2)
        self._executor = None  # lazy ThreadPoolExecutor(2) bound per event loop
        self._executor_loop = None
        self._rapid = None
        self.stats = {"calls": 0, "cache_hits": 0, "ocr_ms_total": 0.0, "backend": "none"}

    def _api(self, lang: str, psm: int):
        try:
            from tesserocr import PyTessBaseAPI, PSM
        except Exception:
            return None
        key = f"api_{lang}_{int(psm)}"
        api = getattr(self._local, key, None)
        if api is None:
            api = PyTessBaseAPI(path=self.tessdata_dir, lang=lang)
            api.SetPageSegMode(psm)
            setattr(self._local, key, api)
        return api

    @staticmethod
    def _roi_cache_key(frame: Frame, box: BBox) -> str:
        sub, _ = frame.crop(box)
        g = sub.gray(max_width=32)
        if g.size == 0:
            return "empty"
        q = (g.astype(np.int32) // 8).astype(np.uint8)
        # quantize 8-level luminance for codec-noise robustness
        q = ((g.astype(np.int32) // 32) * 32).clip(0, 255).astype(np.uint8)
        h = hashlib.sha1(q.tobytes()).hexdigest()[:16]
        b = box.to_list()
        return f"{b[0]}:{b[1]}:{b[2]}:{b[3]}:{h}"

    def read_sync(
        self,
        frame: Frame,
        box: BBox | None = None,
        single_line: bool | None = None,
        lang: str | None = None,
        min_conf: float = 35.0,
    ) -> list[OcrLine]:
        t0 = now_ms()
        self.stats["calls"] += 1
        if box is None:
            box = BBox(frame.origin_x, frame.origin_y, frame.origin_x + frame.width, frame.origin_y + frame.height)
        key = self._roi_cache_key(frame, box)
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self.stats["cache_hits"] += 1
                return list(self._cache[key])

        sub, actual_box = frame.crop(box)
        if sub.width < 4 or sub.height < 4:
            return []
        h = sub.height
        if single_line is None:
            single_line = h <= 80
        has_cjk = lang is not None and "chi" in lang
        use_lang = lang or ("chi_sim+eng" if has_cjk else self.prefer_lang)
        tessdata = Path(self.tessdata_dir) if self.tessdata_dir else None
        if tessdata and "chi_sim" in use_lang and not (tessdata / "chi_sim.traineddata").exists():
            use_lang = "eng"

        lines: list[OcrLine] = []
        api = self._api(use_lang, 7 if single_line else 11)
        if api is not None:
            try:
                from tesserocr import PSM, RIL
                g0 = np.asarray(sub.to_pil().convert("L"))
                # Try polarity by mean luminance first; if weak/empty, try opposite polarity (handles bright green/amber buttons)
                polarities = [True, False] if float(g0.mean()) < 135 else [False, True]
                if not single_line:
                    polarities = [float(g0.mean()) < 100]  # full panels keep one polarity for speed
                for inv in polarities:
                    g = (255 - g0) if inv else g0
                    scale = 2.0 if g.shape[0] < 26 else 1.0
                    if scale > 1.0:
                        g = cv2.resize(g, (int(g.shape[1] * scale), int(g.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
                    api.SetPageSegMode(PSM.SINGLE_LINE if single_line else PSM.SPARSE_TEXT)
                    api.SetImage(Image.fromarray(g))
                    api.Recognize()
                    it = api.GetIterator()
                    cand_lines: list[OcrLine] = []
                    while it:
                        raw = it.GetUTF8Text(RIL.TEXTLINE) or ""
                        txt = " ".join(raw.strip().split())
                        conf = float(it.Confidence(RIL.TEXTLINE))
                        bb = it.BoundingBox(RIL.TEXTLINE)
                        if bb and txt and conf >= min_conf:
                            x0, y0, x1, y1 = [float(v) / scale for v in bb]
                            gx0 = actual_box.x0 + x0
                            gy0 = actual_box.y0 + y0
                            gx1 = actual_box.x0 + x1
                            gy1 = actual_box.y0 + y1
                            if gx1 - gx0 >= 3 and gy1 - gy0 >= 4:
                                cand_lines.append(OcrLine(txt, conf / 100.0, BBox(gx0, gy0, gx1, gy1)))
                        if not it.Next(RIL.TEXTLINE):
                            break
                    avg_conf = (sum(x.confidence for x in cand_lines) / len(cand_lines)) if cand_lines else 0.0
                    if cand_lines and (not single_line or avg_conf >= 0.62):
                        lines = cand_lines
                        break
                    if not lines or avg_conf > (sum(x.confidence for x in lines) / max(1, len(lines))):
                        lines = cand_lines
            except Exception:
                lines = []
        else:
            lines = self._rapid_lines(sub.rgb, actual_box)

        self.stats["ocr_ms_total"] += now_ms() - t0
        with self._cache_lock:
            self._cache[key] = list(lines)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return lines

    def _rapid_lines(self, rgb: np.ndarray, origin_box: BBox) -> list[OcrLine]:
        if self._rapid is None:
            from rapidocr_onnxruntime import RapidOCR
            self._rapid = RapidOCR()
        self.stats["backend"] = "rapidocr"
        res, _ = self._rapid(rgb)
        out: list[OcrLine] = []
        for item in res or []:
            pts, text, conf = item[0], item[1], float(item[2])
            if conf < 0.4:
                continue
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            out.append(OcrLine(text, conf, BBox(min(xs) + origin_box.x0, min(ys) + origin_box.y0, max(xs) + origin_box.x0, max(ys) + origin_box.y0)))
        return out

    def _pool(self):
        from concurrent.futures import ThreadPoolExecutor
        import asyncio as _aio
        loop = _aio.get_running_loop()
        if self._executor is None or self._executor_loop is not loop:
            if self._executor is not None:
                self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="corollary-ocr")
            self._executor_loop = loop
        return self._executor, loop

    async def read_async(self, frame: Frame, box: BBox | None = None, single_line: bool | None = None, lang: str | None = None, timeout_s: float = 3.0) -> list[OcrLine]:
        """Bounded, deadlock-safe async OCR on dedicated 2-thread C++ pool.

        - Semaphore acquired BEFORE submitting to pool => at most 2 queued items, zero backlog.
        - Hard timeout releases semaphore even if a native call misbehaves.
        - Thread-local PyTessBaseAPI instances reused on the same 2 threads forever.
        """
        pool, loop = self._pool()
        async with self._sem:
            return await asyncio.wait_for(
                loop.run_in_executor(pool, self.read_sync, frame, box, single_line, lang),
                timeout=timeout_s,
            )

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
            self._executor_loop = None


class OcrCandidateProvider:
    def __init__(self, engine: OcrEngine, max_lines: int = 80):
        self.engine = engine
        self.max_lines = max_lines

    async def extract(self, frame: Frame, focus_boxes: list[BBox] | None = None, query_has_cjk: bool = False) -> list[Candidate]:
        t = now_ms()
        boxes: list[BBox] = list(focus_boxes or [])[:8]
        lang = "chi_sim+eng" if query_has_cjk else None
        if not boxes:
            lines = await self.engine.read_async(frame, lang=lang)
        else:
            # Combine targeted ROI lines plus cached global scan if needed
            lines = []
            for b in boxes:
                lines.extend(await self.engine.read_async(frame, b, single_line=True, lang=lang))
        out: list[Candidate] = []
        for ln in lines[: self.max_lines]:
            out.append(Candidate(
                cid="", bbox=ln.bbox.expand(3, frame.origin_x + frame.width, frame.origin_y + frame.height),
                label=ln.text, role="text", source="ocr", confidence=ln.confidence,
                last_seen_ms=t, first_seen_ms=t,
            ))
        return out
