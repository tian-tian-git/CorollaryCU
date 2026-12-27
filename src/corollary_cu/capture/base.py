from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from ..types import Frame


@dataclass(slots=True)
class MailboxUpdate:
    frame: Optional[Frame]
    skipped: int = 0
    waited_ms: float = 0.0


class CaptureSource(ABC):
    name: str = "base"

    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    async def stop(self) -> None: ...

    @abstractmethod
    async def next_frame(self, after_seq: int, timeout_ms: float = 100.0) -> MailboxUpdate:
        """Return a frame with seq > after_seq, or None on timeout.

        Implementations MUST deliver the newest frame, never a FIFO backlog.
        """
        ...

    @abstractmethod
    def latest(self) -> Optional[Frame]: ...

    async def __aenter__(self) -> "CaptureSource":
        await self.start()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.stop()
