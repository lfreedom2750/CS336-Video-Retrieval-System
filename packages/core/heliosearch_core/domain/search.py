"""Search value objects shared by use cases and adapters (spec 5.3, 9.2)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from heliosearch_core.domain.errors import InvalidQueryError
from heliosearch_core.domain.ids import (
    collection_group,
    keyframe_id,
    parse_keyframe_id,
    validate_group,
    validate_video_id,
)

MIN_TOP_K = 1
MAX_TOP_K = 1000
DEFAULT_TOP_K = 500  # legacy API default (spec 9.2)
MAX_QUERY_CHARS = 1000


@dataclass(frozen=True, order=True)
class KeyframeRef:
    """A keyframe identified by video and timestamp (ADR-003)."""

    video_id: str
    timestamp_ms: int

    def __post_init__(self) -> None:
        validate_video_id(self.video_id)
        keyframe_id(self.video_id, self.timestamp_ms)  # range check

    @property
    def keyframe_id(self) -> str:
        return keyframe_id(self.video_id, self.timestamp_ms)

    @property
    def collection_group(self) -> str:
        return collection_group(self.video_id)

    @property
    def legacy_path(self) -> str:
        """`path` field of the legacy API (spec 9.2): `<video_id>/<9-digit ms>.jpg`."""
        return f"{self.video_id}/{self.timestamp_ms:09d}.jpg"

    @classmethod
    def parse(cls, value: str) -> KeyframeRef:
        video_id, ms = parse_keyframe_id(value)
        return cls(video_id, ms)


def _clean(text: str) -> str:
    cleaned = text.strip()
    if len(cleaned) > MAX_QUERY_CHARS:
        raise InvalidQueryError(f"query too long ({len(cleaned)} > {MAX_QUERY_CHARS} characters)")
    return cleaned


@dataclass(frozen=True)
class SearchQuery:
    """Input of SearchByText. Mirrors the legacy form fields (spec 9.2)."""

    text: str = ""
    next_queries: tuple[str, ...] = ()
    ocr_query: str = ""
    audio_query: str = ""
    objects: tuple[str, ...] = ()
    require_all: bool = False
    top_k: int = DEFAULT_TOP_K
    use_expanded_prompt: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", _clean(self.text))
        object.__setattr__(self, "ocr_query", _clean(self.ocr_query))
        object.__setattr__(self, "audio_query", _clean(self.audio_query))
        object.__setattr__(
            self, "next_queries", tuple(q for q in map(_clean, self.next_queries) if q)
        )
        object.__setattr__(self, "objects", tuple(o.strip() for o in self.objects if o.strip()))
        if not MIN_TOP_K <= self.top_k <= MAX_TOP_K:
            raise InvalidQueryError(
                f"top_k must be within {MIN_TOP_K}..{MAX_TOP_K}, got {self.top_k}"
            )
        if not (self.text or self.ocr_query or self.audio_query or self.next_queries):
            raise InvalidQueryError(
                "empty query: give text, next_queries, ocr_query or audio_query"
            )

    @property
    def has_visual_query(self) -> bool:
        return bool(self.text or self.next_queries)


@dataclass(frozen=True)
class SearchFilters:
    """Restrictions applied inside the vector search (spec 8.3; objects from G2b)."""

    collection_groups: frozenset[str] = frozenset()
    video_ids: frozenset[str] = frozenset()
    objects: tuple[str, ...] = ()
    require_all: bool = False

    def __post_init__(self) -> None:
        for group in self.collection_groups:
            try:
                validate_group(group)
            except ValueError as exc:
                raise InvalidQueryError(str(exc)) from exc
        for video_id in self.video_ids:
            try:
                validate_video_id(video_id)
            except ValueError as exc:
                raise InvalidQueryError(str(exc)) from exc

    def allows(self, ref: KeyframeRef) -> bool:
        if self.collection_groups and ref.collection_group not in self.collection_groups:
            return False
        return not (self.video_ids and ref.video_id not in self.video_ids)


@dataclass(frozen=True)
class KeyframeHit:
    """One result of a single branch (e.g. the image vector search)."""

    ref: KeyframeRef
    score: float


@dataclass(frozen=True)
class ScoredKeyframe:
    """A fused result: combined score plus the score of each branch that matched."""

    ref: KeyframeRef
    combined_score: float
    components: Mapping[str, float] = field(default_factory=dict)
    ocr_text: str | None = None
    asr_text: str | None = None


@dataclass(frozen=True)
class SearchOutcome:
    results: tuple[ScoredKeyframe, ...]
    warnings: tuple[str, ...] = ()
    translated_query: str | None = None
    expanded_prompt: str | None = None

    @classmethod
    def ranked(
        cls,
        results: Iterable[ScoredKeyframe],
        warnings: Iterable[str] = (),
        translated_query: str | None = None,
        expanded_prompt: str | None = None,
    ) -> SearchOutcome:
        ordered = sorted(results, key=lambda r: (-r.combined_score, r.ref))
        return cls(tuple(ordered), tuple(warnings), translated_query, expanded_prompt)
