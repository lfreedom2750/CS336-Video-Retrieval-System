"""Ports used by the G2a search use cases (spec 5.3, 9.1). Adapters live in infrastructure.

Contract for every adapter: on a failure or timeout of the external service raise
`heliosearch_core.domain.errors.GatewayError` (never the SDK exception, never a URL or secret
in the message); every call is bounded by HELIO_BRANCH_TIMEOUT_S.
Ports for segments, object tags, LLM and media come with the tasks that need them (G2b, G3).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from heliosearch_core.domain.search import KeyframeHit, KeyframeRef, SearchFilters

Vector = Sequence[float]
"""An L2-normalised embedding. Adapters may pass any float sequence (list, numpy array)."""


@runtime_checkable
class TextImageEmbedder(Protocol):
    """Maps text and images into the same space (BEiT-3 in G2a, 768 dimensions)."""

    dimension: int

    def encode_text(self, text: str) -> Vector: ...

    def encode_image(self, image: bytes) -> Vector: ...


@runtime_checkable
class KeyframeRepository(Protocol):
    """Vector search over the `keyframes` collection (ADR-002)."""

    def search(self, vector: Vector, top_k: int, filters: SearchFilters) -> list[KeyframeHit]:
        """Best first; at most `top_k` hits, all allowed by `filters`."""
        ...


@runtime_checkable
class QueryTranslator(Protocol):
    def to_english(self, text: str) -> str: ...


@runtime_checkable
class QueryRewriter(Protocol):
    """Optional LLM rewrite of the visual query (legacy "expanded prompt")."""

    def refine(self, text: str) -> str: ...


@runtime_checkable
class KeyframeCatalog(Protocol):
    """Keyframes known for a video, for the frame context view (GetFrameContext)."""

    def list_keyframes(self, video_id: str) -> Sequence[KeyframeRef]:
        """Sorted by time. Raises FrameNotFoundError for an unknown video."""
        ...


@runtime_checkable
class KeyframeImageSource(Protocol):
    """Where the image of a keyframe lives (local file in G2a; R2 signed URL later, N8)."""

    def image_file(self, ref: KeyframeRef) -> str:
        """Local path of the keyframe image. Raises FrameNotFoundError when unknown."""
        ...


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


@runtime_checkable
class HealthProbe(Protocol):
    """Readiness check of one dependency (/readyz)."""

    name: str

    def check(self) -> None:
        """Returns when the dependency answers; raises GatewayError otherwise."""
        ...


__all__ = [
    "ChatMessage",
    "HealthProbe",
    "KeyframeCatalog",
    "KeyframeImageSource",
    "KeyframeRepository",
    "LlmClient",
    "LlmResult",
    "QueryRewriter",
    "QueryTranslator",
    "TextImageEmbedder",
    "Vector",
]
