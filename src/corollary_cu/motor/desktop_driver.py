from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

from ..types import Action, Frame
from .driver import ActionDriver, DriverReceipt

PG_KEY_MAP = {
    "control": "ctrl", "ctrl": "ctrl", "return": "enter", "enter": "enter",
    "esc": "esc", "escape": "esc", "cmd": "command", "command": "command", "meta": "win", "super": "win",
    "arrowup": "up", "arrowdown": "down", "arrowleft": "left", "arrowright": "right",
    "pageup": "pageup", "pagedown": "pagedown", "space": "space", "backspace": "backspace",
}


class DesktopDriver(ActionDriver):
    """Real desktop input via PyAutoGUI with exception-safe modifier cleanup.

    Explicit unit conversion:
      Action.scroll(amount, direction) is in CSS-equivalent pixels.
      PyAutoGUI scroll() takes wheel NOTCHES where positive scrolls UP (content moves DOWN).
      So down scrolling calls pg.scroll(-notches).
    """

    name = "pyautogui"
    capabilities = {"click": True, "type": True, "key": True, "scroll_notches": True, "drag": True}

    def __init__(self, pg: Any = None, wheel_notch_px: float = 120.0, type_interval_s: float = 0.004):
        if pg is None:
            import pyautogui as pg  # type: ignore
            pg.FAILSAFE = True
            pg.PAUSE = 0.005
        self.pg = pg
        self.wheel_notch_px = max(1.0, wheel_notch_px)
        self.type_interval_s = type_interval_s
        self._held: list[str] = []

    def _pg_key(self, k: str) -> str:
        kl = k.strip().lower()
        return PG_KEY_MAP.get(kl, kl if len(kl) > 1 else kl)

    def _map_point(self, x: float, y: float, frame: Optional[Frame]) -> tuple[int, int]:
        # Screen coordinates from mss already equal OS screen coordinates (origin included)
        w, h = self.pg.size()
        sx = int(round(x))
        sy = int(round(y))
        return max(0, min(int(w) - 1, sx)), max(0, min(int(h) - 1, sy))

    async def execute(self, action: Action, frame: Optional[Frame] = None) -> DriverReceipt:
        t0 = time.perf_counter()
        try:
            k = action.kind
            pg = self.pg
            if k in ("click", "right_click", "double_click"):
                if action.x is None or action.y is None:
                    return DriverReceipt(False, False, error="missing_coordinate")
                sx, sy = self._map_point(action.x, action.y, frame)
                if k == "double_click":
                    await asyncio.to_thread(pg.doubleClick, x=sx, y=sy)
                elif k == "right_click":
                    await asyncio.to_thread(pg.rightClick, x=sx, y=sy)
                else:
                    await asyncio.to_thread(pg.click, x=sx, y=sy, button=action.button)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000, info={"screen_xy": [sx, sy]})

            if k in ("move", "hover"):
                sx, sy = self._map_point(action.x or 0, action.y or 0, frame)
                await asyncio.to_thread(pg.moveTo, sx, sy)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000)

            if k == "drag":
                sx, sy = self._map_point(action.x or 0, action.y or 0, frame)
                ex, ey = self._map_point(action.end_x or 0, action.end_y or 0, frame)
                await asyncio.to_thread(pg.moveTo, sx, sy)
                await asyncio.to_thread(pg.mouseDown)
                self._held.append("__mouse__")
                try:
                    await asyncio.to_thread(pg.moveTo, ex, ey, duration=0.12)
                finally:
                    await asyncio.to_thread(pg.mouseUp)
                    self._held.remove("__mouse__")
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000)

            if k == "scroll":
                mag = abs(action.amount) if action.amount else 360.0
                d = (action.direction or "down").lower()
                if d in ("left", "right"):
                    # PyAutoGUI horizontal scroll is hscroll where supported
                    notches = max(1, int(round(mag / self.wheel_notch_px)))
                    fn = getattr(pg, "hscroll", None)
                    if fn is not None:
                        await asyncio.to_thread(fn, notches if d == "right" else -notches)
                else:
                    notches = max(1, int(round(mag / self.wheel_notch_px)))
                    # Positive pyautogui.scroll scrolls UP -> negate for "down"
                    pg_amount = -notches if d == "down" else notches
                    await asyncio.to_thread(pg.scroll, pg_amount)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000, info={"notch_px": self.wheel_notch_px})

            if k in ("mouse_down", "mouse_up"):
                if k == "mouse_down":
                    await asyncio.to_thread(pg.mouseDown)
                    self._held.append("__mouse__")
                else:
                    await asyncio.to_thread(pg.mouseUp)
                    if "__mouse__" in self._held:
                        self._held.remove("__mouse__")
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000)

            if k == "type":
                await asyncio.to_thread(pg.write, action.text, self.type_interval_s)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000)

            if k == "key":
                keys = [self._pg_key(x) for x in (list(action.keys) or action.text.replace("+", " ").split()) if x]
                if not keys:
                    return DriverReceipt(False, False, error="empty_key_combo")
                pressed: list[str] = []
                try:
                    # Press modifiers/keys in order and guarantee reverse release on ANY exception
                    for kk in keys:
                        await asyncio.to_thread(pg.keyDown, kk)
                        pressed.append(kk)
                finally:
                    for kk in reversed(pressed):
                        await asyncio.to_thread(pg.keyUp, kk)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000, info={"keys": keys})

            if k == "key_down":
                for x in (list(action.keys) or action.text.split()):
                    kk = self._pg_key(x)
                    await asyncio.to_thread(pg.keyDown, kk)
                    self._held.append(kk)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000)

            if k == "key_up":
                for x in (list(action.keys) or action.text.split()):
                    kk = self._pg_key(x)
                    await asyncio.to_thread(pg.keyUp, kk)
                    if kk in self._held:
                        self._held.remove(kk)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000)

            if k == "wait":
                ms = action.duration_ms or action.amount or 200.0
                await asyncio.sleep(min(10_000.0, max(0.0, ms)) / 1000.0)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000)

            if k in ("screenshot", "zoom"):
                im = await asyncio.to_thread(pg.screenshot)
                import io
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000, info={"screenshot_bytes": buf.getvalue()})

            if k in ("done", "abort"):
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000, info={"terminal": True})

            return DriverReceipt(False, False, error=f"unsupported_kind:{k}")
        except Exception as e:
            await self.panic_release()
            return DriverReceipt(False, False, error=f"{type(e).__name__}: {e}", duration_ms=(time.perf_counter() - t0) * 1000)

    async def panic_release(self) -> None:
        for kk in reversed(list(self._held)):
            try:
                if kk == "__mouse__":
                    await asyncio.to_thread(self.pg.mouseUp)
                else:
                    await asyncio.to_thread(self.pg.keyUp, kk)
            except Exception:
                pass
        self._held.clear()

    async def close(self) -> None:
        await self.panic_release()
