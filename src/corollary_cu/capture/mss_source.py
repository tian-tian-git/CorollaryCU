from __future__ import annotations

import asyncio
import threading
import time
from typing import Optional

import numpy as np

from ..config import CaptureConfig
from ..types import Frame, now_ms
from .base import CaptureSource, MailboxUpdate
from .mailbox import LatestOnlyMailbox


class MssCaptureSource(CaptureSource):
    """Cross-platform desktop screen capture via mss (X11 / Windows / macOS fallback)."""

    name = "mss"

    def __init__(self, cfg: CaptureConfig | None = None):
        self.cfg = cfg or CaptureConfig(backend="mss")
        self.mailbox = LatestOnlyMailbox()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._seq = 0
        self._error: Optional[str] = None
        self.capture_times_ms: list[float] = []

    def _run(self) -> None:
        import mss
        mss_cls = getattr(mss, "MSS", None) or mss.mss
        period = 1.0 / max(1.0, self.cfg.fps)
        with mss_cls() as sct:
            mon = sct.monitors[self.cfg.monitor]
            next_t = time.perf_counter()
            while not self._stop.is_set():
                t0 = now_ms()
                raw = sct.grab(mon)
                arr = np.asarray(raw)[:, :, [2, 1, 0]]  # BGRA -> RGB contiguous copy
                self._seq += 1
                self.mailbox.put(Frame(
                    rgb=arr,
                    timestamp_ms=t0,
                    seq=self._seq,
                    source="mss",
                    origin_x=float(mon["left"]),
                    origin_y=float(mon["top"]),
                    metadata={"pixel_format": "rgb24", "monitor": self.cfg.monitor},
                ))
                self.capture_times_ms.append(now_ms() - t0)
                next_t += period
                lag = time.perf_counter() - next_t
                if lag > period * 3:
                    next_t = time.perf_counter()  # drop catch-up burst
                else:
                    self._stop.wait(max(0.0, next_t - time.perf_counter()))

    async def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="corollary-mss-capture", daemon=True)
        self._thread.start()

    async def stop(self) -> None:
        self._stop.set()
        if self._thread:
            await asyncio.to_thread(self._thread.join, 2.0)
            self._thread = None

    async def next_frame(self, after_seq: int, timeout_ms: float = 100.0) -> MailboxUpdate:
        return await self.mailbox.wait_new_async(after_seq, timeout_ms)

    def latest(self) -> Optional[Frame]:
        return self.mailbox.latest()
