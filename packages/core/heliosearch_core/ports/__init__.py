"""Ports shared by the API and the pipeline (spec 5.3; clean-architecture skill: shared kernel).

Only contracts both apps use (or will use) live here: the text/image embedder (BEiT-3 serves
search and ingestion) and the LLM gateway (ADR-009; query translation now, captions in G2b).
Ports used by one app only live in that app's `application/` layer.

Contract for every adapter: on a failure or timeout of the external service raise
`heliosearch_core.domain.errors.GatewayError` (never the SDK exception, never a URL or secret
in the message); every call is bounded by HELIO_BRANCH_TIMEOUT_S.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

Vector = Sequence[float]
"""An L2-normalised embedding. Adapters may pass any float sequence (list, numpy array)."""


@runtime_checkable
class TextImageEmbedder(Protocol):
    """Maps text and images into the same space (BEiT-3 in G2a, 768 dimensions)."""

    dimension: int

    def encode_text(self, text: str) -> Vector: ...

    def encode_image(self, image: bytes) -> Vector: ...


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class LlmResult:
    text: str
    model: str  # the model that actually served the request (spec 6.6: log it)
    prompt_tokens: int | None
    completion_tokens: int | None


@runtime_checkable
class LlmClient(Protocol):
    """Every call to an AI model API goes through this port (OpenRouter adapter; ADR-009)."""

    def complete(
        self, messages: list[ChatMessage], max_tokens: int = 256, temperature: float = 0.0
    ) -> LlmResult: ...


__all__ = [
    "ChatMessage",
    "LlmClient",
    "LlmResult",
    "TextImageEmbedder",
    "Vector",
]
