from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .types import BBox, Point


@dataclass(frozen=True, slots=True)
class AffineMap:
    """Maps a point in an encoded model image back to screen coordinates.

    Every model request must carry one explicit map. No module may guess scale
    factors from screenshot size after the fact.
    """
    origin_x: float
    origin_y: float
    source_w: float
    source_h: float
    image_w: int
    image_h: int

    def model_to_screen(self, u: float, v: float, coord_mode: Literal["pixels", "norm1000"] = "pixels") -> Point:
        if coord_mode == "norm1000":
            px = u / 1000.0 * self.image_w
            py = v / 1000.0 * self.image_h
        else:
            px, py = u, v
        sx = self.origin_x + (px / max(1, self.image_w)) * self.source_w
        sy = self.origin_y + (py / max(1, self.image_h)) * self.source_h
        return Point(sx, sy)

    def screen_to_model(self, x: float, y: float, coord_mode: Literal["pixels", "norm1000"] = "pixels") -> Point:
        px = (x - self.origin_x) / max(1e-6, self.source_w) * self.image_w
        py = (y - self.origin_y) / max(1e-6, self.source_h) * self.image_h
        if coord_mode == "norm1000":
            return Point(px / self.image_w * 1000.0, py / self.image_h * 1000.0)
        return Point(px, py)


class CoordinateSpace:
    """Canonical screen coordinate space for a frame with non-zero origin / DPR scaling."""

    def __init__(self, origin_x: float, origin_y: float, width: float, height: float, dpr: float = 1.0):
        if width <= 0 or height <= 0 or dpr <= 0:
            raise ValueError("width, height and dpr must be positive")
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.width = float(width)
        self.height = float(height)
        self.dpr = float(dpr)

    def to_viewport_css(self, sx: float, sy: float) -> Point:
        """Canonical frame pixels (width px) -> viewport CSS pixels (width / dpr)."""
        return Point((sx - self.origin_x) / self.dpr, (sy - self.origin_y) / self.dpr)

    def from_viewport_css(self, cx: float, cy: float) -> Point:
        """Viewport CSS pixels -> canonical frame pixels."""
        return Point(self.origin_x + cx * self.dpr, self.origin_y + cy * self.dpr)

    def contains(self, x: float, y: float) -> bool:
        return self.origin_x <= x <= self.origin_x + self.width and self.origin_y <= y <= self.origin_y + self.height

    def clamp(self, x: float, y: float) -> Point:
        return Point(
            min(max(self.origin_x, x), self.origin_x + max(0.0, self.width - 1e-3)),
            min(max(self.origin_y, y), self.origin_y + max(0.0, self.height - 1e-3)),
        )

    def bounds(self) -> BBox:
        return BBox(self.origin_x, self.origin_y, self.origin_x + self.width, self.origin_y + self.height)
