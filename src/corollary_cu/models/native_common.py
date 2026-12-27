from __future__ import annotations

import base64
import io
from typing import Any, Optional

from PIL import Image

from ..coords import AffineMap
from ..types import BBox, Point


def fit_image_for_api(
    img_bytes: bytes,
    max_long_edge: int = 1568,
    max_pixels: int = 1_150_000,
    fmt: str = "png",
) -> tuple[str, str, AffineMap, tuple[float, float, float, float]]:
    """Resize image BEFORE sending (official Anthropic rule: API does not downscale).

    Returns (base64_data, media_type, original_to_image_AffineMap, source_size_wh).
    Source is assumed (0,0,src_w,src_h) full screenshot; caller adjusts origin if needed.
    """
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    sw, sh = im.size
    scale = min(1.0, max_long_edge / max(sw, sh), (max_pixels / float(sw * sh)) ** 0.5)
    if scale < 1.0:
        im = im.resize((max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    fmt_u = fmt.upper()
    if fmt_u in ("JPG", "JPEG"):
        im.save(buf, format="JPEG", quality=88)
        media = "image/jpeg"
    else:
        im.save(buf, format="PNG", compress_level=3)
        media = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    amap = AffineMap(0.0, 0.0, sw, sh, im.width, im.height)
    return b64, media, amap, (0.0, 0.0, float(sw), float(sh))


def anthropic_image_block(b64: str, media_type: str) -> dict[str, Any]:
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}}
