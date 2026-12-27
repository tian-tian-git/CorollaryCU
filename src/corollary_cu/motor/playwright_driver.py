from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

from ..types import Action, Frame
from .driver import ActionDriver, DriverReceipt

PW_KEY_MAP = {
    "ctrl": "Control", "control": "Control", "alt": "Alt", "shift": "Shift",
    "meta": "Meta", "cmd": "Meta", "command": "Meta", "super": "Meta", "win": "Meta",
    "return": "Enter", "enter": "Enter", "esc": "Escape", "escape": "Escape",
    "space": "Space", "tab": "Tab", "backspace": "Backspace", "delete": "Delete",
    "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight",
    "pageup": "PageUp", "pagedown": "PageDown", "home": "Home", "end": "End",
}


def normalize_pw_key(k: str) -> str:
    kl = k.strip().lower()
    return PW_KEY_MAP.get(kl, k.strip() if len(k.strip()) > 1 else k.strip().lower())


class PlaywrightDriver(ActionDriver):
    """Real browser input driver. Coordinates mapped from Frame canonical pixels to CSS px."""

    name = "playwright"
    capabilities = {"click": True, "type": True, "key": True, "scroll_px": True, "drag": True, "zoom": True}

    def __init__(self, page: Any, type_delay_ms: float = 4.0):
        self.page = page
        self.type_delay_ms = type_delay_ms
        self._held_keys: set[str] = set()
        self._mouse_down = False

    def _to_css(self, x: float, y: float, frame: Optional[Frame]) -> tuple[float, float]:
        vp = self.page.viewport_size or {"width": frame.width if frame else 1280, "height": frame.height if frame else 720}
        vw, vh = float(vp["width"]), float(vp["height"])
        if frame is None:
            return float(x), float(y)
        cx = (x - frame.origin_x) / max(1.0, frame.width) * vw
        cy = (y - frame.origin_y) / max(1.0, frame.height) * vh
        return cx, cy

    def _parse_keys(self, action: Action) -> list[str]:
        raw = list(action.keys) if action.keys else [k for k in action.text.replace("+", " ").split() if k]
        return [normalize_pw_key(k) for k in raw]

    async def execute(self, action: Action, frame: Optional[Frame] = None) -> DriverReceipt:
        t0 = time.perf_counter()
        try:
            k = action.kind
            if k in ("click", "right_click", "double_click"):
                if action.x is None or action.y is None:
                    return DriverReceipt(False, False, error="missing_coordinate")
                cx, cy = self._to_css(action.x, action.y, frame)
                btn = "right" if k == "right_click" else action.button
                if k == "double_click":
                    await self.page.mouse.dblclick(cx, cy)
                else:
                    await self.page.mouse.click(cx, cy, button=btn)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000, info={"css_xy": [round(cx, 1), round(cy, 1)]})

            if k in ("move", "hover"):
                if action.x is None or action.y is None:
                    return DriverReceipt(False, False, error="missing_coordinate")
                cx, cy = self._to_css(action.x, action.y, frame)
                await self.page.mouse.move(cx, cy)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000)

            if k == "drag":
                if None in (action.x, action.y, action.end_x, action.end_y):
                    return DriverReceipt(False, False, error="missing_drag_coords")
                sx, sy = self._to_css(action.x, action.y, frame)
                ex, ey = self._to_css(action.end_x, action.end_y, frame)
                await self.page.mouse.move(sx, sy)
                await self.page.mouse.down()
                self._mouse_down = True
                try:
                    await self.page.mouse.move(ex, ey, steps=8)
                finally:
                    await self.page.mouse.up()
                    self._mouse_down = False
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000)

            if k == "scroll":
                mag = abs(action.amount) if action.amount else 400.0
                d = (action.direction or "down").lower()
                dx = mag if d == "right" else (-mag if d == "left" else 0.0)
                dy = mag if d == "down" else (-mag if d == "up" else 0.0)
                # Playwright mouse.wheel deltaY > 0 scrolls page DOWN (content moves UP)
                if action.x is not None and action.y is not None:
                    cx, cy = self._to_css(action.x, action.y, frame)
                    await self.page.mouse.move(cx, cy)
                await self.page.mouse.wheel(dx, dy)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000, info={"wheel_css_px": [dx, dy]})

            if k in ("mouse_down", "mouse_up"):
                if k == "mouse_down":
                    await self.page.mouse.down()
                    self._mouse_down = True
                else:
                    await self.page.mouse.up()
                    self._mouse_down = False
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000)

            if k == "type":
                await self.page.keyboard.type(action.text, delay=self.type_delay_ms)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000, info={"chars": len(action.text)})

            if k == "key":
                keys = self._parse_keys(action)
                if not keys:
                    return DriverReceipt(False, False, error="empty_key_combo")
                await self.page.keyboard.press("+".join(keys))
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000, info={"keys": keys})

            if k == "key_down":
                keys = self._parse_keys(action)
                for key in keys:
                    await self.page.keyboard.down(key)
                    self._held_keys.add(key)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000)

            if k == "key_up":
                keys = self._parse_keys(action)
                for key in keys:
                    await self.page.keyboard.up(key)
                    self._held_keys.discard(key)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000)

            if k == "wait":
                ms = action.duration_ms or action.amount or 200.0
                await asyncio.sleep(min(10_000.0, max(0.0, ms)) / 1000.0)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000)

            if k in ("screenshot", "zoom"):
                kw: dict[str, Any] = {"type": "png"}
                if k == "zoom" and action.region is not None:
                    vp = self.page.viewport_size or {"width": 1280, "height": 720}
                    r = action.region
                    kw["clip"] = {"x": max(0.0, r.x0), "y": max(0.0, r.y0), "width": max(1.0, min(vp["width"], r.x1) - max(0.0, r.x0)), "height": max(1.0, min(vp["height"], r.y1) - max(0.0, r.y0))}
                b = await self.page.screenshot(**kw)
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000, info={"screenshot_bytes": b})

            if k in ("done", "abort"):
                return DriverReceipt(True, True, duration_ms=(time.perf_counter() - t0) * 1000, info={"terminal": True})

            return DriverReceipt(False, False, error=f"unsupported_kind:{k}")
        except Exception as e:
            await self.panic_release()
            return DriverReceipt(False, False, error=f"{type(e).__name__}: {e}", duration_ms=(time.perf_counter() - t0) * 1000)

    async def panic_release(self) -> None:
        for key in list(self._held_keys):
            try:
                await self.page.keyboard.up(key)
            except Exception:
                pass
        self._held_keys.clear()
        if self._mouse_down:
            try:
                await self.page.mouse.up()
            except Exception:
                pass
            self._mouse_down = False

    async def close(self) -> None:
        await self.panic_release()
