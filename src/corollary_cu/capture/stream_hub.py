from __future__ import annotations

import asyncio
from collections import deque
from typing import Optional

from ..types import Frame, now_ms
from .base import CaptureSource


class StreamHub:
    """Async multi-consumer frame stream hub with bounded ring buffer.

    - Producers append into a ring (default 120 frames) in capture order.
    - Consumers can query frames_since(seq) for temporal evidence OR jump straight
      to latest() without inheriting a screenshot FIFO backlog.
    - `wait_new(after_seq, timeout_s)` matches NightWatch's stream.wait_new semantics.
    """

    def __init__(self, maxlen: int = 120):
        self.ring: deque[Frame] = deque(maxlen=maxlen)
        self.cond = asyncio.Condition()
        self._task: Optional[asyncio.Task] = None
        self._running = False
        self._source: Optional[CaptureSource] = None

    async def start_from_source(self, source: CaptureSource, already_started: bool = False) -> None:
        self._source = source
        if not already_started:
            await source.start()
        self._running = True
        self._task = asyncio.create_task(self._pump(), name="corollary-stream-hub")

    def start_manual(self) -> None:
        self._running = True

    async def push(self, frame: Frame) -> None:
        async with self.cond:
            self.ring.append(frame)
            self.cond.notify_all()

    def push_nowait(self, frame: Frame) -> None:
        self.ring.append(frame)
        try:
            loop = asyncio.get_running_loop()
            loop.call_soon_threadsafe(self._notify_sync)
        except RuntimeError:
            pass

    def _notify_sync(self) -> None:
        # Wake async waiters by setting an internal event via condition under no contention
        # Simpler: condition notify inside coroutine scheduled below
        asyncio.create_task(self._notify_async())

    async def _notify_async(self) -> None:
        async with self.cond:
            self.cond.notify_all()

    async def _pump(self) -> None:
        assert self._source is not None
        last_seq = 0
        while self._running:
            upd = await self._source.next_frame(last_seq, timeout_ms=80.0)
            f = upd.frame
            if f is None:
                # Use latest if stream uses wall grab where timestamps repeat
                f_latest = self._source.latest()
                if f_latest is not None and f_latest.seq > last_seq:
                    f = f_latest
                else:
                    continue
            if f.seq <= last_seq:
                continue
            last_seq = f.seq
            async with self.cond:
                self.ring.append(f)
                self.cond.notify_all()

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if self._source is not None:
            await self._source.stop()

    def latest(self) -> Optional[Frame]:
        return self.ring[-1] if self.ring else None

    def at_or_before(self, t_ms: float) -> Optional[Frame]:
        for f in reversed(self.ring):
            if f.timestamp_ms <= t_ms:
                return f
        return self.ring[0] if self.ring else None

    def prev_of(self, frame: Frame) -> Optional[Frame]:
        prev = None
        for f in self.ring:
            if f.seq >= frame.seq:
                break
            prev = f
        return prev

    def frames_since(self, seq: int) -> list[Frame]:
        return [f for f in self.ring if f.seq > seq]

    async def wait_new(self, after_seq: int, timeout_s: float = 0.1) -> Optional[Frame]:
        deadline = asyncio.get_running_loop().time() + max(0.0, timeout_s)
        async with self.cond:
            while not any(f.seq > after_seq for f in self.ring):
                rem = deadline - asyncio.get_running_loop().time()
                if rem <= 0:
                    return None
                try:
                    await asyncio.wait_for(self.cond.wait(), timeout=rem)
                except asyncio.TimeoutError:
                    return None
            for f in reversed(self.ring):
                if f.seq > after_seq:
                    return f
            return None
