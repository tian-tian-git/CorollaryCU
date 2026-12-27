from __future__ import annotations

import asyncio
import base64
import io
from collections import deque
from typing import Any, Optional

import numpy as np
from PIL import Image

from ..config import CaptureConfig
from ..types import Frame, now_ms
from .base import CaptureSource, MailboxUpdate
from .mailbox import LatestOnlyMailbox


class CdpScreencastSource(CaptureSource):
    """Chromium CDP Page.startScreencast push stream (async Playwright only).

    Engineering invariants learned from live probes:
    1. Never use blocking time.sleep() around sync Playwright callbacks.
    2. Ack every frame promptly to keep compositor flow control moving.
    3. Drop superseded raw frames before base64/PIL decode if decoder falls behind.
    4. Keep exact compositor metadata (deviceWidth, offsetTop, timestamp).
    """

    name = "cdp_screencast"

    def __init__(self, page: Any, cfg: CaptureConfig | None = None):
        self.page = page
        self.cfg = cfg or CaptureConfig(backend="cdp")
        self.mailbox = LatestOnlyMailbox()
        self._cdp: Any = None
        self._raw_q: deque[dict] = deque(maxlen=3)
        self._wake = asyncio.Event()
        self._decoder_task: Optional[asyncio.Task] = None
        self._running = False
        self._seq = 0
        self._raw_received = 0
        self._raw_dropped_before_decode = 0
        self._bytes_received = 0
        self.nav_epoch = 0

    def _on_frame(self, ev: dict) -> None:
        self._raw_received += 1
        self._bytes_received += int(len(ev.get("data", "")) * 3 / 4)
        if len(self._raw_q) == self._raw_q.maxlen:
            self._raw_dropped_before_decode += 1
        self._raw_q.append(ev)
        self._wake.set()
        if self._cdp is not None:
            try:
                asyncio.get_running_loop().create_task(
                    self._cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
                )
            except RuntimeError:
                pass

    def _on_nav(self, *_args: Any) -> None:
        self.nav_epoch += 1

    async def start(self) -> None:
        if self._running:
            return
        self._cdp = await self.page.context.new_cdp_session(self.page)
        self._running = True
        self._cdp.on("Page.screencastFrame", self._on_frame)
        self.page.on("framenavigated", self._on_nav)
        await self._cdp.send("Page.enable")
        await self._cdp.send("Page.startScreencast", {
            "format": "jpeg",
            "quality": self.cfg.jpeg_quality,
            "maxWidth": self.cfg.max_side if self.cfg.max_side >= 640 else 1920,
            "maxHeight": self.cfg.max_side if self.cfg.max_side >= 640 else 1080,
            "everyNthFrame": self.cfg.every_nth_frame,
        })
        self._decoder_task = asyncio.create_task(self._decode_loop(), name="corollary-cdp-decode")

    async def _decode_loop(self) -> None:
        while self._running:
            if not self._raw_q:
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=0.2)
                except asyncio.TimeoutError:
                    continue
            # Latest-wins drain: keep newest raw event only
            while len(self._raw_q) > 1:
                self._raw_q.popleft()
                self._raw_dropped_before_decode += 1
            ev = self._raw_q.popleft()
            arr_bytes = base64.b64decode(ev["data"])
            im = Image.open(io.BytesIO(arr_bytes)).convert("RGB")
            rgb = np.asarray(im)
            meta = dict(ev.get("metadata") or {})
            # CDP viewport screencast maps to CSS viewport origin
            self._seq += 1
            self.mailbox.put(Frame(
                rgb=rgb,
                timestamp_ms=now_ms(),
                seq=self._seq,
                source="cdp_screencast",
                origin_x=0.0,
                origin_y=0.0,
                metadata={
                    "cdp_timestamp_s": meta.get("timestamp"),
                    "device_width": meta.get("deviceWidth", im.width),
                    "device_height": meta.get("deviceHeight", im.height),
                    "page_scale": meta.get("pageScaleFactor", 1.0),
                    "offset_top": meta.get("offsetTop", 0),
                    "scroll_offset_x": meta.get("scrollOffsetX", 0),
                    "scroll_offset_y": meta.get("scrollOffsetY", 0),
                    "nav_epoch": self.nav_epoch,
                },
            ))

    async def stop(self) -> None:
        self._running = False
        if self._decoder_task:
            self._decoder_task.cancel()
            try:
                await self._decoder_task
            except asyncio.CancelledError:
                pass
            self._decoder_task = None
        if self._cdp is not None:
            try:
                await self._cdp.send("Page.stopScreencast")
            except Exception:
                pass

    async def next_frame(self, after_seq: int, timeout_ms: float = 100.0) -> MailboxUpdate:
        return await self.mailbox.wait_new_async(after_seq, timeout_ms)

    def latest(self) -> Optional[Frame]:
        return self.mailbox.latest()

    def stats(self) -> dict[str, int]:
        return {
            "raw_received": self._raw_received,
            "raw_dropped_before_decode": self._raw_dropped_before_decode,
            "bytes_received": self._bytes_received,
            "decoded_published": self._seq,
        }


class CdpPollingSource(CaptureSource):
    """Baseline fixed-rate page.screenshot polling source."""

    name = "cdp_polling"

    def __init__(self, page: Any, cfg: CaptureConfig | None = None, fmt: str = "png"):
        self.page = page
        self.cfg = cfg or CaptureConfig(backend="cdp")
        self.fmt = fmt
        self.mailbox = LatestOnlyMailbox()
        self._task: Optional[asyncio.Task] = None
        self._running = False
        self._seq = 0
        self._bytes = 0
        self._lat_ms: list[float] = []

    async def start(self) -> None:
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="corollary-cdp-polling")

    async def _loop(self) -> None:
        period = 1.0 / max(1.0, self.cfg.fps)
        loop = asyncio.get_running_loop()
        next_t = loop.time()
        while self._running:
            t0 = now_ms()
            kw: dict[str, Any] = {"type": self.fmt, "full_page": False}
            if self.fmt == "jpeg":
                kw["quality"] = self.cfg.jpeg_quality
            b = await self.page.screenshot(**kw)
            im = Image.open(io.BytesIO(b)).convert("RGB")
            self._seq += 1
            self._bytes += len(b)
            self._lat_ms.append(now_ms() - t0)
            self.mailbox.put(Frame(rgb=np.asarray(im), timestamp_ms=t0, seq=self._seq, source="cdp_polling", metadata={"fmt": self.fmt}))
            next_t += period
            if loop.time() - next_t > period * 3:
                next_t = loop.time()
            await asyncio.sleep(max(0.0, next_t - loop.time()))

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def next_frame(self, after_seq: int, timeout_ms: float = 100.0) -> MailboxUpdate:
        return await self.mailbox.wait_new_async(after_seq, timeout_ms)

    def latest(self) -> Optional[Frame]:
        return self.mailbox.latest()

    def stats(self) -> dict[str, Any]:
        return {"screenshots_taken": self._seq, "bytes_encoded": self._bytes, "mean_capture_ms": sum(self._lat_ms) / max(1, len(self._lat_ms))}
