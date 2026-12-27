from __future__ import annotations

import hashlib
import io
import json
import math
import time
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Literal, Optional

import numpy as np
from PIL import Image


def now_ms() -> float:
    """Monotonic clock in milliseconds."""
    return time.monotonic() * 1000.0


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float

    def to_list(self) -> list[float]:
        return [round(self.x, 3), round(self.y, 3)]


@dataclass(frozen=True, slots=True)
class BBox:
    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(f"Invalid BBox ordering: {self}")

    @property
    def w(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def h(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.w * self.h

    @property
    def center(self) -> Point:
        return Point((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    def clamp(self, width: float, height: float) -> "BBox":
        x0 = min(max(0.0, self.x0), width)
        y0 = min(max(0.0, self.y0), height)
        x1 = min(max(x0, self.x1), width)
        y1 = min(max(y0, self.y1), height)
        return BBox(x0, y0, x1, y1)

    def expand(self, pad: float, width: float | None = None, height: float | None = None) -> "BBox":
        b = BBox(self.x0 - pad, self.y0 - pad, self.x1 + pad, self.y1 + pad)
        return b.clamp(width, height) if width is not None and height is not None else b

    def translate(self, dx: float, dy: float) -> "BBox":
        return BBox(self.x0 + dx, self.y0 + dy, self.x1 + dx, self.y1 + dy)

    def intersects(self, other: "BBox") -> bool:
        return self.x1 > other.x0 and self.x0 < other.x1 and self.y1 > other.y0 and self.y0 < other.y1

    def iou(self, other: "BBox") -> float:
        ix0, iy0 = max(self.x0, other.x0), max(self.y0, other.y0)
        ix1, iy1 = min(self.x1, other.x1), min(self.y1, other.y1)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def contains(self, p: Point | tuple[float, float]) -> bool:
        x, y = (p.x, p.y) if isinstance(p, Point) else p
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    def union(self, other: "BBox") -> "BBox":
        return BBox(min(self.x0, other.x0), min(self.y0, other.y0), max(self.x1, other.x1), max(self.y1, other.y1))

    def to_list(self) -> list[int]:
        return [int(round(self.x0)), int(round(self.y0)), int(round(self.x1)), int(round(self.y1))]

    @classmethod
    def from_iter(cls, it: list[float] | tuple[float, ...]) -> "BBox":
        if len(it) != 4:
            raise ValueError(f"BBox needs 4 numbers, got {len(it)}")
        return cls(float(it[0]), float(it[1]), float(it[2]), float(it[3]))


class RiskClass(str, Enum):
    REVERSIBLE = "reversible"
    READ_ONLY = "read_only"
    EXTERNAL_WRITE = "external_write"
    IRREVERSIBLE = "irreversible"


class EvidenceLevel(IntEnum):
    NONE = 0
    L1_DISPATCH = 1      # Input event dispatched without OS/driver exception
    L2_ACK = 2           # Interface acknowledged (CDP ack, HTTP ack, etc.)
    L3_EFFECT = 3        # Local observable effect (focus, input value, component event)
    L4_TARGET = 4        # Declared target postcondition verified
    L5_BUSINESS = 5      # Task-level business/verifier outcome verified

    @property
    def label(self) -> str:
        return self.name


@dataclass(slots=True)
class Candidate:
    cid: str
    bbox: BBox
    label: str = ""
    role: str = ""
    source: str = "cv"  # dom | ax | ocr | cv | track
    confidence: float = 1.0
    visible: bool = True
    enabled: bool = True
    occluded: bool = False
    fingerprint: str = ""
    vx: float = 0.0  # screen px / second
    vy: float = 0.0
    last_seen_ms: float = 0.0
    first_seen_ms: float = 0.0
    miss_count: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def predicted_bbox(self, dt_ms: float) -> BBox:
        dt = max(0.0, dt_ms) / 1000.0
        return self.bbox.translate(self.vx * dt, self.vy * dt)

    def summary(self, max_label: int = 28) -> str:
        lbl = self.label.replace("|", "/").replace("\n", " ")[:max_label]
        x0, y0, x1, y1 = self.bbox.to_list()
        return f"{self.cid}|{self.role[:10]}|{lbl}|{x0},{y0},{x1},{y1}"


@dataclass(slots=True)
class Frame:
    rgb: np.ndarray
    timestamp_ms: float
    seq: int
    source: str = "unknown"
    origin_x: float = 0.0
    origin_y: float = 0.0
    wall_ms: float = field(default_factory=lambda: time.time() * 1000.0)
    dirty_rects: list[BBox] = field(default_factory=list)
    cursor: Optional[Point] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.rgb.dtype != np.uint8:
            self.rgb = self.rgb.astype(np.uint8)
        if self.rgb.ndim == 2:
            self.rgb = np.repeat(self.rgb[:, :, None], 3, axis=2)

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    def to_pil(self) -> Image.Image:
        return Image.fromarray(self.rgb, mode="RGB")

    def gray(self, max_width: int = 640) -> np.ndarray:
        import cv2
        scale = min(1.0, max_width / self.width)
        if scale < 1.0:
            resized = cv2.resize(self.rgb, (max(1, int(self.width * scale)), max(1, int(self.height * scale))), interpolation=cv2.INTER_AREA)
        else:
            resized = self.rgb
        return cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    def crop(self, box: BBox, pad: float = 0.0) -> tuple["Frame", BBox]:
        expanded = box.expand(pad, self.width + self.origin_x, self.height + self.origin_y)
        # Clamp in local pixel coordinates
        lx0 = max(0, int(math.floor(expanded.x0 - self.origin_x)))
        ly0 = max(0, int(math.floor(expanded.y0 - self.origin_y)))
        lx1 = min(self.width, int(math.ceil(expanded.x1 - self.origin_x)))
        ly1 = min(self.height, int(math.ceil(expanded.y1 - self.origin_y)))
        sub = self.rgb[ly0:ly1, lx0:lx1].copy()
        actual_box = BBox(self.origin_x + lx0, self.origin_y + ly0, self.origin_x + lx1, self.origin_y + ly1)
        return (
            Frame(sub, self.timestamp_ms, self.seq, self.source, self.origin_x + lx0, self.origin_y + ly0, self.wall_ms, metadata=self.metadata),
            actual_box,
        )

    def encode(self, fmt: str = "jpeg", quality: int = 85, max_side: int | None = None) -> tuple[bytes, int, int]:
        im = self.to_pil()
        if max_side and max(im.size) > max_side:
            s = max_side / max(im.size)
            im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        fmt_u = fmt.upper()
        if fmt_u in ("JPEG", "JPG"):
            im.save(buf, format="JPEG", quality=quality, optimize=False)
        elif fmt_u == "WEBP":
            im.save(buf, format="WEBP", quality=quality)
        else:
            im.save(buf, format="PNG", compress_level=3)
        return buf.getvalue(), im.width, im.height

    def fingerprint(self, box: BBox | None = None, hash_size: int = 8) -> str:
        """Compact perceptual average-hash for local guard comparison."""
        import cv2
        if box is not None:
            sub, _ = self.crop(box)
            arr = sub.gray(max_width=hash_size * 4)
        else:
            arr = self.gray(max_width=hash_size * 4)
        if arr.size == 0:
            return "0" * (hash_size * hash_size // 4)
        bits_img = cv2.resize(arr, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
        bits = bits_img > bits_img.mean()
        packed = np.packbits(bits.astype(np.uint8)).tobytes()
        return packed.hex()

    def sha256_short(self) -> str:
        return hashlib.sha256(self.rgb.tobytes()).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class Action:
    kind: str
    cid: Optional[str] = None
    x: Optional[float] = None
    y: Optional[float] = None
    end_x: Optional[float] = None
    end_y: Optional[float] = None
    text: str = ""
    keys: tuple[str, ...] = ()
    amount: float = 0.0          # Scroll pixels (positive = scroll down) OR wait ms by kind
    direction: str = "down"
    button: str = "left"
    duration_ms: float = 0.0
    region: Optional[BBox] = None  # For zoom
    risk: RiskClass = RiskClass.REVERSIBLE
    obs_seq: Optional[int] = None  # Capture seq this action was grounded on
    decision_ts_ms: float = 0.0

    VALID_KINDS = frozenset({
        "click", "double_click", "right_click", "move", "hover", "drag", "scroll",
        "type", "key", "key_down", "key_up", "mouse_down", "mouse_up", "wait", "zoom", "screenshot", "done", "abort",
    })

    def __post_init__(self) -> None:
        if self.kind not in self.VALID_KINDS:
            raise ValueError(f"Unsupported action kind: {self.kind}")

    def point(self) -> Optional[Point]:
        if self.x is None or self.y is None:
            return None
        return Point(self.x, self.y)

    def with_updates(self, **kw: Any) -> "Action":
        data = {f.name: getattr(self, f.name) for f in self.__dataclass_fields__.values()}
        data.update(kw)
        return Action(**data)

    def canonical_id(self) -> str:
        s = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(s.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind}
        for k in ("cid", "x", "y", "end_x", "end_y", "text", "direction", "button"):
            v = getattr(self, k)
            if v not in (None, "", "left", "down"):
                d[k] = v
        if self.keys:
            d["keys"] = list(self.keys)
        if self.amount:
            d["amount"] = round(self.amount, 2)
        if self.duration_ms:
            d["duration_ms"] = round(self.duration_ms, 1)
        if self.region is not None:
            d["region"] = self.region.to_list()
        if self.risk != RiskClass.REVERSIBLE:
            d["risk"] = self.risk.value
        if self.obs_seq is not None:
            d["obs_seq"] = self.obs_seq
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Action":
        keys = d.get("keys", ())
        if isinstance(keys, str):
            keys = tuple(k.strip() for k in keys.replace("+", " ").split() if k.strip())
        reg = d.get("region")
        risk_val = d.get("risk", "reversible")
        return cls(
            kind=str(d["kind"]).strip(),
            cid=d.get("cid") or d.get("candidate_id"),
            x=None if d.get("x") is None else float(d["x"]),
            y=None if d.get("y") is None else float(d["y"]),
            end_x=None if d.get("end_x") is None else float(d["end_x"]),
            end_y=None if d.get("end_y") is None else float(d["end_y"]),
            text=str(d.get("text", "")),
            keys=tuple(keys) if isinstance(keys, (list, tuple)) else (),
            amount=float(d.get("amount", 0.0) or 0.0),
            direction=str(d.get("direction", "down")),
            button=str(d.get("button", "left")),
            duration_ms=float(d.get("duration_ms", 0.0) or 0.0),
            region=BBox.from_iter(reg) if reg is not None else None,
            risk=RiskClass(risk_val) if not isinstance(risk_val, RiskClass) else risk_val,
            obs_seq=d.get("obs_seq"),
            decision_ts_ms=float(d.get("decision_ts_ms", 0.0) or 0.0),
        )


@dataclass(slots=True)
class CropEvidence:
    crop_id: str
    source_bbox: BBox
    image_w: int
    image_h: int
    image_bytes: bytes
    fmt: str = "jpeg"
    purpose: str = "fovea"
    estimated_tokens: int = 0


@dataclass(slots=True)
class ObservationPacket:
    obs_id: str
    seq: int
    epoch: int
    capture_ts_ms: float
    overview_bytes: bytes
    overview_w: int
    overview_h: int
    source_w: int
    source_h: int
    crops: list[CropEvidence]
    candidates: list[Candidate]
    estimated_visual_tokens: int
    transport_bytes: int
    exafference_summary: str
    reafferent_summary: str
    narration: str = ""               # Semantic memory for planner only
    change_regions: list[BBox] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def candidate_table(self, max_rows: int = 40) -> str:
        rows = [c.summary() for c in self.candidates[:max_rows]]
        return "cid|role|label|bbox_px\n" + ("\n".join(rows) if rows else "(none)")


@dataclass(slots=True)
class ActionOutcome:
    action: Action
    status: Literal["executed", "verified", "aborted_stale", "aborted_guard", "blocked_risk", "failed", "partial", "skipped", "done"]
    evidence: EvidenceLevel = EvidenceLevel.NONE
    reason: str = ""
    before_seq: Optional[int] = None
    after_seq: Optional[int] = None
    dispatch_ms: float = 0.0
    verify_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status in ("executed", "verified", "done")

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.to_dict(),
            "status": self.status,
            "evidence": self.evidence.name,
            "evidence_level": int(self.evidence),
            "reason": self.reason,
            "before_seq": self.before_seq,
            "after_seq": self.after_seq,
            "dispatch_ms": round(self.dispatch_ms, 2),
            "verify_ms": round(self.verify_ms, 2),
            "extra": self.extra,
        }
