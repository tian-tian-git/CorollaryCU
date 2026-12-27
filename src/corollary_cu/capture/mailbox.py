from __future__ import annotations

import threading
import time
from typing import Optional

from ..types import Frame, now_ms
from .base import MailboxUpdate


class LatestOnlyMailbox:
    """Single-slot latest-wins mailbox.

    Unlike a FIFO queue, slow VLM consumers never wake up to a backlog of
    screenshots captured seconds ago. This is a core real-time GUI invariant.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest: Optional[Frame] = None
        self._published = 0
        self._overwritten = 0

    def put(self, frame: Frame) -> None:
        with self._cond:
            if self._latest is not None and self._latest.seq >= frame.seq:
                # Still allow replacement if same seq has fresher timestamp
                if frame.timestamp_ms <= self._latest.timestamp_ms:
                    return
            if self._latest is not None and self._published > 0:
                self._overwritten += 1
            self._latest = frame
            self._published += 1
            self._cond.notify_all()

    def latest(self) -> Optional[Frame]:
        with self._cond:
            return self._latest

    def stats(self) -> dict[str, int]:
        with self._cond:
            return {"published": self._published, "overwritten_before_read": self._overwritten}

    def _wait_new_sync(self, after_seq: int, timeout_ms: float) -> tuple[Optional[Frame], int, float]:
        t0 = now_ms()
        deadline = t0 + max(0.0, timeout_ms)
        with self._cond:
            while self._latest is None or self._latest.seq <= after_seq:
                rem = deadline - now_ms()
                if rem <= 0:
                    return None, 0, now_ms() - t0
                self._cond.wait(min(rem / 1000.0, 0.25))
            f = self._latest
            skipped = max(0, f.seq - after_seq - 1)
            return f, skipped, now_ms() - t0

    async def wait_new_async(self, after_seq: int, timeout_ms: float = 100.0) -> MailboxUpdate:
        import asyncio
        f, skipped, waited = await asyncio.to_thread(self._wait_new_sync, after_seq, timeout_ms)
        return MailboxUpdate(frame=f, skipped=skipped, waited_ms=waited)
