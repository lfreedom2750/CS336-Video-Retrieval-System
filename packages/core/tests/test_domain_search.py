"""P2a.1: search value objects (spec 5.3, 9.2; ADR-003)."""

from __future__ import annotations

import pytest

from heliosearch_core.domain.errors import InvalidIdError, InvalidQueryError
from heliosearch_core.domain.search import (
    KeyframeHit,
    KeyframeRef,
    ScoredKeyframe,
    SearchFilters,
    SearchOutcome,
    SearchQuery,
)


def test_keyframe_ref_ids_and_legacy_path() -> None:
    ref = KeyframeRef("K01_V001", 412_800)

    assert ref.keyframe_id == "K01_V001_000412800"
    assert ref.collection_group == "K01"
    assert ref.legacy_path == "K01_V001/000412800.jpg"  # old API `path` (spec 9.2)
    assert KeyframeRef.parse("K01_V001_000412800") == ref
    assert KeyframeRef("K01_V001", 5) < KeyframeRef("K01_V001", 6)  # ordered by time


def test_keyframe_ref_validates() -> None:
    with pytest.raises(InvalidIdError):
        KeyframeRef("K1_V001", 0)
    with pytest.raises(InvalidIdError):
        KeyframeRef("K01_V001", -5)


def test_search_query_defaults_and_normalisation() -> None:
    q = SearchQuery(text="  xe cứu hoả  ", next_queries=("", " cảnh sau "))  # allow-vietnamese

    assert q.text == "xe cứu hoả"  # allow-vietnamese
    assert q.next_queries == ("cảnh sau",)  # allow-vietnamese
    assert q.top_k == 500
    assert q.use_expanded_prompt is True
    assert q.has_visual_query


@pytest.mark.parametrize("top_k", [0, 1001])
def test_search_query_rejects_top_k(top_k: int) -> None:
    with pytest.raises(InvalidQueryError, match="top_k"):
        SearchQuery(text="a", top_k=top_k)


def test_search_query_needs_some_input() -> None:
    with pytest.raises(InvalidQueryError, match="empty"):
        SearchQuery(text=" ")
    assert SearchQuery(ocr_query="bang chu").has_visual_query is False


def test_search_query_limits_text_length() -> None:
    with pytest.raises(InvalidQueryError, match="long"):
        SearchQuery(text="a" * 1001)


def test_search_filters() -> None:
    f = SearchFilters(
        collection_groups=frozenset({"K01"}), objects=("person", "car"), require_all=True
    )

    assert f.allows(KeyframeRef("K01_V002", 0))
    assert not f.allows(KeyframeRef("K02_V001", 0))
    assert SearchFilters().allows(KeyframeRef("L30_V001", 0))
    with pytest.raises(InvalidQueryError):
        SearchFilters(collection_groups=frozenset({"K1"}))


def test_scored_results_sort_best_first() -> None:
    a = ScoredKeyframe(KeyframeRef("K01_V001", 0), 0.4, {"vector": 0.4})
    b = ScoredKeyframe(KeyframeRef("K01_V001", 40), 0.9, {"vector": 0.9})
    outcome = SearchOutcome.ranked([a, b], warnings=("ocr: not available",))

    assert [r.combined_score for r in outcome.results] == [0.9, 0.4]
    assert outcome.warnings == ("ocr: not available",)
    assert KeyframeHit(a.ref, 0.4).score == 0.4


def test_gateway_error_names_service_and_type_only() -> None:
    from heliosearch_core.domain.errors import GatewayError

    err = GatewayError("zilliz", "TimeoutError")

    assert str(err) == "zilliz failed (TimeoutError)"
    assert (err.service, err.error_type) == ("zilliz", "TimeoutError")
