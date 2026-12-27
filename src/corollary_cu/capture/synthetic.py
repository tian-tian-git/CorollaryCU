from __future__ import annotations

import asyncio
from typing import Any, Optional

from ..types import Frame
from .base import CaptureSource, MailboxUpdate
from .mailbox import LatestOnlyMailbox


class SyntheticCaptureSource(CaptureSource):
    """Drives a CorollaWorld-like async render/advance object at high rate."""

    name = "synthetic"

    def __init__(self, world: Any, fps: float = 60.0):
        self.world = world
        self.fps = fps
        self.mailbox = LatestOnlyMailbox()
        self._task: Optional[asyncio.Task] = None
        self._running = False

    async def start(self) -> None:
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="corollary-synthetic-capture")

    async def _loop(self) -> None:
        period = 1.0 / max(1.0, self.fps)
        loop = asyncio.get_running_loop()
        next_t = loop.time()
        while self._running:
            frame = await self.world.render_async()
            self.mailbox.put(frame)
            next_t += period
            if loop.time() - next_t > period * 4:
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
