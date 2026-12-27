from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal
import json
import yaml


@dataclass
class CaptureConfig:
    backend: Literal["mss", "cdp", "synthetic", "file"] = "synthetic"
    fps: float = 60.0
    monitor: int = 1
    jpeg_quality: int = 82
    max_side: int = 1280
    every_nth_frame: int = 1


@dataclass
class PerceptionConfig:
    analysis_width: int = 640
    motion_px_threshold: int = 14
    min_external_change_frac: float = 0.004
    orienting_change_frac: float = 0.018
    orienting_reflex_enabled: bool = True
    habituation_enabled: bool = True
    habituation_lr: float = 0.06
    habituation_suppress: float = 0.35
    suppress_self_translation: bool = True
    translation_response_min: float = 0.25
    saccadic_suppression_ms: float = 90.0
    max_crops: int = 3
    crop_size_px: int = 360
    overview_max_side: int = 1024
    jpeg_quality: int = 85
    max_visual_tokens: int = 1400
    candidate_table_rows: int = 32
    allow_dom_candidates: bool = False  # Pure-pixel benchmark default is False
    ocr_enabled: bool = True
    ocr_max_hz: float = 8.0


@dataclass
class MotorConfig:
    max_decision_age_ms: float = 15000.0
    soft_decision_age_ms: float = 1500.0
    stale_patch_max_change: float = 0.25
    target_remap_max_shift_px: float = 180.0
    min_guard_confidence: float = 0.45
    snap_to_candidate_px: float = 22.0
    post_action_quiet_ms: float = 90.0
    post_action_max_wait_ms: float = 900.0
    post_action_initial_grace_ms: float = 45.0
    post_action_no_effect_ms: float = 220.0
    static_probe_ms: float = 350.0
    use_fixed_sleep_instead_of_wake: bool = False
    fixed_sleep_ms: float = 1000.0


@dataclass
class RiskConfig:
    mode: Literal["strict", "sandbox", "allow"] = "strict"
    approval_ttl_ms: float = 30_000.0
    sandbox_origin_allowlist: tuple[str, ...] = ("http://127.0.0.1", "http://localhost", "file://")
    injection_guard: bool = True


@dataclass
class ContingencyConfig:
    enabled: bool = True
    max_nodes: int = 8
    max_depth: int = 2
    default_cover_ms: float = 3000.0
    coverage_margin_ms: float = 400.0
    async_refresh: bool = True
    router_max_tokens: int = 64


@dataclass
class ModelConfig:
    provider: Literal["none", "openai_compat", "anthropic", "openai_responses", "llama_cpp", "smolvlm"] = "none"
    model: str = "qwen3-vl-2b"
    base_url: str = "http://127.0.0.1:8080/v1"
    api_key_env: str = "OPENAI_API_KEY"
    coord_mode: Literal["pixels", "norm1000"] = "norm1000"
    patch_size: int = 16
    spatial_merge: int = 2
    max_tokens: int = 128
    temperature: float = 0.0
    timeout_s: float = 60.0
    enable_thinking: bool = False
    transport_fmt: str = "jpeg"


@dataclass
class RuntimeConfig:
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    motor: MotorConfig = field(default_factory=MotorConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    contingency: ContingencyConfig = field(default_factory=ContingencyConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    seed: int = 0
    trace_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RuntimeConfig":
        cfg = cls()
        for k, v in d.items():
            sub = getattr(cfg, k, None)
            if hasattr(sub, "__dataclass_fields__") and isinstance(v, dict):
                for sk, sv in v.items():
                    if hasattr(sub, sk):
                        if sk in ("sandbox_origin_allowlist",) and isinstance(sv, list):
                            sv = tuple(sv)
                        setattr(sub, sk, sv)
            elif hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> "RuntimeConfig":
        p = Path(path)
        data = yaml.safe_load(p.read_text(encoding="utf-8")) if p.suffix in (".yaml", ".yml") else json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data or {})

    def save(self, path: str | Path) -> None:
        p = Path(path)
        if p.suffix in (".yaml", ".yml"):
            p.write_text(yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False), encoding="utf-8")
        else:
            p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
