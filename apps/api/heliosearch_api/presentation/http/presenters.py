"""Use case output -> JSON bodies of the legacy contract (spec 9.2). Every body has a trace_id."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from heliosearch_core.domain.search import KeyframeRef, ScoredKeyframe, SearchOutcome
from heliosearch_core.tracing import get_trace_id


def media_url(ref: KeyframeRef) -> str:
    return f"/media/keyframes/{ref.video_id}/{ref.keyframe_id}.webp"


def present_result(r: ScoredKeyframe) -> dict[str, Any]:
    ref = r.ref
    return {
        "frame_id": ref.keyframe_id,
        "keyframe_id": ref.keyframe_id,
        "video_id": ref.video_id,
        "timestamp_ms": ref.timestamp_ms,
        "path": ref.legacy_path,
        "url": media_url(ref),
        "combined_score": r.combined_score,
        "components": dict(r.components),
    }


def present_outcome(outcome: SearchOutcome) -> dict[str, Any]:
    return {
        "status": "ok",
        "results": [present_result(r) for r in outcome.results],
        "warnings": list(outcome.warnings),
        "translated_query": outcome.translated_query,
        "expanded_prompt": outcome.expanded_prompt,
        "trace_id": get_trace_id(),
    }


def present_neighbors(refs: Sequence[KeyframeRef]) -> dict[str, Any]:
    neighbors = [
        {"frame_id": r.keyframe_id, "path": r.legacy_path, "url": media_url(r)} for r in refs
    ]
    return {"status": "ok", "neighbors": neighbors, "trace_id": get_trace_id()}
