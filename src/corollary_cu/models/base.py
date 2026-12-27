from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(slots=True)
class ModelUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    prompt_ms: float = 0.0
    predict_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy() if hasattr(self, "__dict__") else {
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens, "cached_tokens": self.cached_tokens,
            "prompt_ms": self.prompt_ms, "predict_ms": self.predict_ms,
        }


@dataclass(slots=True)
class ModelResponse:
    text: str
    model: str = ""
    usage: ModelUsage = field(default_factory=ModelUsage)
    ttft_ms: float | None = None        # First visible content token
    first_chunk_ms: float | None = None # First SSE chunk (may be empty role delta)
    first_output_ms: float | None = None # First reasoning or content token
    total_ms: float = 0.0
    cancelled: bool = False
    error: Optional[str] = None
    raw: Optional[dict[str, Any]] = None

    @property
    def ok(self) -> bool:
        return self.error is None and not self.cancelled and bool(self.text.strip())


class VisionModel(ABC):
    name: str = "model"

    @abstractmethod
    async def complete_messages(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        response_format: Optional[dict[str, Any]] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> ModelResponse:
        ...
