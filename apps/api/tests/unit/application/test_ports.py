"""P2a.1: API ports are structural Protocols; simple fakes satisfy them (spec 5.3, 9.1)."""

from __future__ import annotations

from collections.abc import Sequence

from heliosearch_api.application.common.ports import (
    HealthProbe,
    KeyframeCatalog,
    KeyframeRepository,
    QueryRewriter,
    QueryTranslator,
)
from heliosearch_core.domain.search import KeyframeHit, KeyframeRef, SearchFilters
from heliosearch_core.ports import Vector


class FakeRepository:
    def search(self, vector: Vector, top_k: int, filters: SearchFilters) -> list[KeyframeHit]:
        return [KeyframeHit(KeyframeRef("K01_V001", 0), 0.5)][:top_k]


class FakeTranslator:
    def to_english(self, text: str) -> str:
        return text


class FakeRewriter:
    def refine(self, text: str) -> str:
        return text


class FakeCatalog:
    def list_keyframes(self, video_id: str) -> Sequence[KeyframeRef]:
        return [KeyframeRef(video_id, 0)]


class FakeProbe:
    name = "zilliz"

    def check(self) -> None:
        return None


def test_fakes_satisfy_ports() -> None:
    assert isinstance(FakeRepository(), KeyframeRepository)
    assert isinstance(FakeTranslator(), QueryTranslator)
    assert isinstance(FakeRewriter(), QueryRewriter)
    assert isinstance(FakeCatalog(), KeyframeCatalog)
    assert isinstance(FakeProbe(), HealthProbe)


def test_incomplete_class_does_not_satisfy_port() -> None:
    class NoSearch:
        pass

    assert not isinstance(NoSearch(), KeyframeRepository)
