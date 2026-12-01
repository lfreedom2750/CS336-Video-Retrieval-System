"""Legacy weighted-sum fusion (G2a keeps the old behaviour; RRF per shot comes in G2c, spec 5.5).

Rules of the old demo (backend/milvus/milvus_beit3v2.py `run_search`), now pure and tested:
- main visual query: score = vector weight (0.7) x similarity;
- each next-query: only hits with similarity > 0.5 count; an existing keyframe gets +0.5,
  a new keyframe enters with 0.4 x similarity; similarity of the keyframe keeps the maximum;
- one keyframe appears once (duplicates inside a branch keep the maximum).
OCR / ASR (0.15 each) join in G2b when their data exist. The CPU demo ignored next-queries (H4);
here they always apply.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from heliosearch_core.domain.search import KeyframeHit, KeyframeRef, ScoredKeyframe


@dataclass(frozen=True)
class LegacyWeights:
    vector: float = 0.7
    ocr: float = 0.15
    asr: float = 0.15
    next_min_similarity: float = 0.5
    next_boost: float = 0.5
    next_new: float = 0.4

    def __post_init__(self) -> None:
        for name in ("vector", "ocr", "asr", "next_boost", "next_new"):
            if getattr(self, name) < 0:
                raise ValueError(f"weight {name} must be >= 0")


def _best(hits: Sequence[KeyframeHit]) -> dict[KeyframeRef, float]:
    best: dict[KeyframeRef, float] = {}
    for h in hits:
        if h.score > best.get(h.ref, float("-inf")):
            best[h.ref] = h.score
    return best


def fuse_legacy(
    main: Sequence[KeyframeHit],
    next_queries: Sequence[Sequence[KeyframeHit]],
    weights: LegacyWeights = LegacyWeights(),
) -> list[ScoredKeyframe]:
    combined: dict[KeyframeRef, float] = {}
    components: dict[KeyframeRef, dict[str, float]] = {}
    for ref, sim in _best(main).items():
        combined[ref] = weights.vector * sim
        components[ref] = {"vector": sim}

    for hits in next_queries:
        for ref, sim in _best(hits).items():
            if sim <= weights.next_min_similarity:
                continue
            parts = components.setdefault(ref, {})
            if ref in combined:
                combined[ref] += weights.next_boost
                if "vector" in parts:
                    parts["vector"] = max(parts["vector"], sim)
            else:
                combined[ref] = weights.next_new * sim
            parts["next"] = max(parts.get("next", 0.0), sim)

    results = [ScoredKeyframe(ref, combined[ref], dict(components[ref])) for ref in combined]
    return sorted(results, key=lambda r: (-r.combined_score, r.ref))
