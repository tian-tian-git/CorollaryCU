from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class ModelTokenProfile:
    name: str = "qwen3-vl"
    patch_size: int = 16
    spatial_merge: int = 2
    coord_mode: str = "norm1000"
    # Non-visual fixed prompt/tool overhead estimate (recorded separately from image tokens)
    tool_overhead_tokens: int = 300

    @property
    def effective_patch_px(self) -> int:
        return self.patch_size * self.spatial_merge

    def image_tokens(self, w: int, h: int) -> int:
        ep = self.effective_patch_px
        # Qwen-style smart_resize rounds to effective patch multiples
        hb = max(ep, int(round(h / ep)) * ep)
        wb = max(ep, int(round(w / ep)) * ep)
        return max(1, (hb // ep) * (wb // ep))

    @classmethod
    def claude(cls) -> "ModelTokenProfile":
        return cls(name="claude", patch_size=28, spatial_merge=1, coord_mode="pixels", tool_overhead_tokens=4500)

    def anthropic_estimate(self, w: int, h: int) -> int:
        return int(round(w * h / 750.0))


class LatencyEstimator:
    """Online latency model learned from measured model calls (EWMA)."""

    def __init__(self) -> None:
        self.ttft_ms = 600.0
        self.prefill_ms_per_1k_vis = 450.0
        self.decode_ms_per_tok = 22.0
        self.total_ms_p50 = 1000.0
        self._totals: list[float] = []
        self.samples = 0

    def observe(self, vis_tokens: int, out_tokens: int, ttft_ms: float | None, total_ms: float, out_tokens_reported: int | None = None) -> None:
        n = float(self.samples)
        a = 0.25
        self.samples += 1
        if ttft_ms is not None and ttft_ms > 0:
            if self.samples == 1:
                self.ttft_ms = ttft_ms
            else:
                self.ttft_ms = (1 - a) * self.ttft_ms + a * ttft_ms
            est_prefill = max(50.0, ttft_ms - 150.0)
            rate = est_prefill / max(0.2, vis_tokens / 1000.0)
            if 20.0 <= rate <= 20000.0:
                self.prefill_ms_per_1k_vis = (1 - a) * self.prefill_ms_per_1k_vis + a * rate
        real_out = out_tokens_reported if out_tokens_reported and out_tokens_reported > 0 else out_tokens
        decode_time = max(1.0, total_ms - (ttft_ms or total_ms * 0.5))
        if real_out > 0:
            rate_d = decode_time / real_out
            if 1.0 <= rate_d <= 2000.0:
                self.decode_ms_per_tok = (1 - a) * self.decode_ms_per_tok + a * rate_d
        self._totals.append(total_ms)
        if len(self._totals) > 100:
            self._totals.pop(0)
        s = sorted(self._totals)
        self.total_ms_p50 = s[len(s) // 2]

    def predict_ms(self, vis_tokens: int, out_tokens: int = 40) -> float:
        return self.ttft_ms + (vis_tokens / 1000.0) * self.prefill_ms_per_1k_vis + out_tokens * self.decode_ms_per_tok

    @property
    def p95_ms(self) -> float:
        if not self._totals:
            return self.total_ms_p50
        s = sorted(self._totals)
        return s[min(len(s) - 1, int(len(s) * 0.95))]
