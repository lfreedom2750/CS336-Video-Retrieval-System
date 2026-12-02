"""P2a.5: the Zilliz keyframes adapter (fake client, no network)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest

from heliosearch_api.infrastructure.zilliz.keyframe_repository import (
    ZillizKeyframeRepository,
    build_filter,
)
from heliosearch_core.domain.errors import GatewayError
from heliosearch_core.domain.search import KeyframeHit, KeyframeRef, SearchFilters

NO_FILTERS = SearchFilters()


class FakeClient:
    def __init__(self, hits: list[dict[str, Any]] | None = None, error: Exception | None = None):
        self.hits = hits or []
        self.error = error
        self.kwargs: dict[str, Any] = {}
        self.collection = ""

    def search(self, collection_name: str, **kwargs: Any) -> list[list[dict[str, Any]]]:
        self.collection = collection_name
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return [self.hits]


def test_search_maps_hits_in_order() -> None:
    client = FakeClient(
        [
            {"id": "K01_V001_000004000", "distance": 0.9},
            {"id": "K01_V002_000000000", "distance": 0.7},
        ]
    )
    repo = ZillizKeyframeRepository(client, "keyframes", timeout_s=2.0)

    hits = repo.search([0.1] * 4, top_k=2, filters=NO_FILTERS)

    assert hits == [
        KeyframeHit(KeyframeRef("K01_V001", 4000), 0.9),
        KeyframeHit(KeyframeRef("K01_V002", 0), 0.7),
    ]


def test_search_parameters() -> None:
    client = FakeClient()
    repo = ZillizKeyframeRepository(client, "keyframes", timeout_s=2.0, ef=128)

    repo.search([0.5, 0.5], top_k=500, filters=NO_FILTERS)

    assert client.collection == "keyframes"
    assert client.kwargs["anns_field"] == "image_vec"
    assert client.kwargs["limit"] == 500
    assert client.kwargs["search_params"] == {"metric_type": "IP", "params": {"ef": 500}}
    assert client.kwargs["timeout"] == 2.0
    assert client.kwargs["filter"] == ""
    assert client.kwargs["data"][0].dtype == np.float16


def test_bad_ids_are_dropped_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    client = FakeClient(
        [{"id": "not-an-id", "distance": 0.8}, {"id": "K01_V001_000000000", "distance": 0.5}]
    )
    repo = ZillizKeyframeRepository(client, "keyframes", timeout_s=2.0)

    with caplog.at_level(logging.WARNING):
        hits = repo.search([1.0], top_k=5, filters=NO_FILTERS)

    assert [h.ref.keyframe_id for h in hits] == ["K01_V001_000000000"]
    assert any(r.getMessage() == "zilliz.bad_id" for r in caplog.records)


def test_sdk_errors_become_gateway_errors_without_the_message() -> None:
    secret_uri = "https://in01-" + "x" * 12 + ".zillizcloud.com"
    client = FakeClient(error=RuntimeError(f"cannot reach {secret_uri}"))
    repo = ZillizKeyframeRepository(client, "keyframes", timeout_s=2.0)

    with pytest.raises(GatewayError) as info:
        repo.search([1.0], top_k=5, filters=NO_FILTERS)

    assert info.value.service == "zilliz"
    assert info.value.error_type == "RuntimeError"
    assert secret_uri not in str(info.value)


def test_filter_uses_validated_values_only() -> None:
    filters = SearchFilters(
        collection_groups=frozenset({"K01", "L21"}),
        video_ids=frozenset({"K01_V001"}),
        objects=("person", 'car" or 1==1'),
        require_all=True,
    )

    expr = build_filter(filters)

    assert expr == (
        'collection_group in ["K01", "L21"] and video_id in ["K01_V001"] and '
        'ARRAY_CONTAINS_ALL(objects, ["person", "car\\" or 1==1"])'
    )


def test_any_object_filter() -> None:
    assert build_filter(SearchFilters(objects=("bus",))) == 'ARRAY_CONTAINS_ANY(objects, ["bus"])'


def test_repr_hides_the_client() -> None:
    assert repr(ZillizKeyframeRepository(FakeClient(), "keyframes", 1.0)) == (
        "ZillizKeyframeRepository(collection='keyframes')"
    )
