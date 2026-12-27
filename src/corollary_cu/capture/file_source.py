from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..types import Frame, now_ms
from .base import CaptureSource, MailboxUpdate
from .mailbox import LatestOnlyMailbox


class VideoFileSource(CaptureSource):
    """Real-time paced video file stream for video-stream replay experiments."""

    name = "video_file"

    def __init__(self, path: str, realtime: bool = True, loop: bool = False):
        self.path = path
        self.realtime = realtime
        self.loop = loop
        self.mailbox = LatestOnlyMailbox()
        self._stop = False
        self._task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        self._stop = False
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        cap = cv2.VideoCapture(self.path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        period = 1.0 / max(1.0, fps)
        loop = asyncio.get_running_loop()
        t_next = loop.time()
        seq = 0
        try:
            while not self._stop:
                ok, bgr = cap.read()
                if not ok:
                    if not self.loop:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                seq += 1
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                self.mailbox.put(Frame(rgb=rgb, timestamp_ms=now_ms(), seq=seq, source="video_file"))
                if self.realtime:
                    t_next += period
                    await asyncio.sleep(max(0.0, t_next - loop.time()))
                else:
                    await asyncio.sleep(0)
        finally:
            cap.release()

    async def stop(self) -> None:
        self._stop = True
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


def encode_h264_mp4(frames: list[np.ndarray], fps: float = 10.0, out_path: str | Path = "/tmp/corollary_clip.mp4", crf: int = 23) -> Path:
    """Encode an RGB frame list to H.264 MP4 using ffmpeg rawvideo pipe."""
    if not frames:
        raise ValueError("No frames to encode")
    out = Path(out_path)
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
    ]
    proc = subprocess.run(cmd, input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode(errors='ignore')[:300]}")
    return out
