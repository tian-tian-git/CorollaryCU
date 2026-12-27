from __future__ import annotations

from typing import Any, Optional

from ..types import Action, BBox, Frame


class ReadOnlySpeculator:
    """Speculates ONLY side-effect-free perceptual work (OCR/crop warm-up).

    Never pre-executes clicks, typing, hover, or key presses on the live environment.
    """

    name = "read_only_speculator"

    def __init__(self, ocr_engine: Any = None):
        self.ocr = ocr_engine
        self.jobs = 0
        self.cache_hits = 0

    async def prefetch_expected_regions(self, frame: Frame, action: Action) -> None:
        if self.ocr is None:
            return
        boxes: list[BBox] = []
        if action.x is not None and action.y is not None:
            # Anticipate dropdown/context menu appearing below clicked control (read-only pixels)
            b = BBox(action.x - 120, action.y, action.x + 240, action.y + 320).clamp(frame.origin_x + frame.width, frame.origin_y + frame.height)
            boxes.append(b)
        for b in boxes:
            self.jobs += 1
            await self.ocr.read_async(frame, b, single_line=False)


class BrowserForkSpeculator:
    """Safe speculative GUI execution in an isolated browser context (local origins only).

    Never runs speculative clicks on a live remote account. Only loopback / file origins
    are allowed unless explicitly added by the caller to an isolated test allowlist.
    """

    def __init__(self, browser: Any, origin_allowlist: tuple[str, ...] = ("http://127.0.0.1", "http://localhost", "file://")):
        self.browser = browser
        self.origin_allowlist = origin_allowlist
        self.forks_run = 0
        self.forks_refused = 0

    def allowed_url(self, url: str) -> bool:
        return any(url.startswith(prefix) for prefix in self.origin_allowlist)

    async def speculate(self, url: str, actions: list[Action], viewport: Optional[dict] = None, storage_state: Any = None) -> dict[str, Any]:
        if not self.allowed_url(url):
            self.forks_refused += 1
            raise PermissionError(f"Speculative browser fork refused for non-allowlisted origin: {url[:60]}")
        from .playwright_driver import PlaywrightDriver
        self.forks_run += 1
        ctx = await self.browser.new_context(viewport=viewport or {"width": 1280, "height": 720}, storage_state=storage_state)
        try:
            page = await ctx.new_page()
            await page.goto(url)
            driver = PlaywrightDriver(page)
            executed = 0
            for a in actions:
                f_bytes = await page.screenshot(type="png")
                from PIL import Image
                import io, numpy as np
                from ..types import Frame, now_ms
                rgb = np.asarray(Image.open(io.BytesIO(f_bytes)).convert("RGB"))
                fr = Frame(rgb, now_ms(), executed + 1, "fork")
                r = await driver.execute(a, fr)
                if not r.dispatched:
                    break
                executed += 1
                await page.wait_for_timeout(50)
            result_val = await page.evaluate("window.getTaskResult ? window.getTaskResult() : null")
            shot = await page.screenshot(type="jpeg", quality=80)
            return {"executed_steps": executed, "getTaskResult": result_val, "screenshot_bytes": len(shot)}
        finally:
            await ctx.close()
