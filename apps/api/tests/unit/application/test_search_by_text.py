"""P2a.8: SearchByText - legacy flow with failing branches turned into warnings (spec 5.5, S3)."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from heliosearch_api.application.search import SearchByText
from heliosearch_core.domain.errors import GatewayError
from heliosearch_core.domain.search import KeyframeHit, KeyframeRef, SearchFilters, SearchQuery
from heliosearch_core.ports import Vector

A, B, C = KeyframeRef("K01_V001", 0), KeyframeRef("K01_V001", 4000), KeyframeRef("K01_V002", 0)


class FakeTranslator:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[str] = []

    def to_english(self, text: str) -> str:
        self.calls.append(text)
        if self.fail:
            raise GatewayError("translator", "TimeoutError")
        return f"en:{text}"


class FakeRewriter:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def refine(self, text: str) -> str:
        if self.fail:
            raise GatewayError("query_rewriter", "ValueError")
        return f"expanded:{text}"


class FakeEmbedder:
    dimension = 2

    def __init__(self) -> None:
        self.texts: list[str] = []

    def encode_text(self, text: str) -> Vector:
        self.texts.append(text)
        return [1.0, 0.0] if "next" not in text else [0.0, 1.0]

    def encode_image(self, image: bytes) -> Vector:
        return [1.0, 0.0]


class FakeRepository:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[Sequence[float], int, SearchFilters]] = []

    def search(self, vector: Vector, top_k: int, filters: SearchFilters) -> list[KeyframeHit]:
        self.calls.append((vector, top_k, filters))
        if self.fail:
            raise GatewayError("zilliz", "TimeoutError")
        if list(vector) == [1.0, 0.0]:
            return [KeyframeHit(A, 0.9), KeyframeHit(B, 0.6)][:top_k]
        return [KeyframeHit(B, 0.8), KeyframeHit(C, 0.7)][:top_k]


def make(**kw: object) -> tuple[SearchByText, FakeTranslator, FakeEmbedder, FakeRepository]:
    translator = kw.get("translator") or FakeTranslator()
    embedder = FakeEmbedder()
    repo = kw.get("repo") or FakeRepository()
    use_case = SearchByText(translator, kw.get("rewriter") or FakeRewriter(), embedder, repo)  # type: ignore[arg-type]
    return use_case, translator, embedder, repo  # type: ignore[return-value]


def test_main_query_is_translated_expanded_embedded_and_scored() -> None:
    use_case, translator, embedder, repo = make()

    out = use_case.execute(SearchQuery(text="xe cuu hoa", top_k=10))

    assert translator.calls == ["xe cuu hoa"]
    assert embedder.texts == ["expanded:en:xe cuu hoa"]
    assert out.translated_query == "en:xe cuu hoa"
    assert out.expanded_prompt == "expanded:en:xe cuu hoa"
    assert [(r.ref, round(r.combined_score, 3)) for r in out.results] == [(A, 0.63), (B, 0.42)]
    assert out.warnings == ()
    assert repo.calls[0][1] == 10


def test_without_expansion_the_translation_is_embedded() -> None:
    use_case, _, embedder, _ = make()

    out = use_case.execute(SearchQuery(text="a car", use_expanded_prompt=False))

    assert embedder.texts == ["en:a car"]
    assert out.expanded_prompt is None


def test_next_queries_are_searched_and_fused() -> None:
    use_case, _, embedder, _ = make()

    out = use_case.execute(SearchQuery(text="main", next_queries=("next scene",), top_k=10))

    assert sorted(embedder.texts) == ["expanded:en:main", "expanded:en:next scene"]
    scores = {r.ref: round(r.combined_score, 3) for r in out.results}
    assert scores == {A: 0.63, B: 0.92, C: 0.28}  # B boosted +0.5, C enters at 0.4 * 0.7


def test_top_k_cuts_the_fused_list() -> None:
    use_case, _, _, _ = make()

    out = use_case.execute(SearchQuery(text="main", next_queries=("next scene",), top_k=2))

    assert [r.ref for r in out.results] == [B, A]


def test_translator_failure_falls_back_to_original_text_with_warning() -> None:
    use_case, _, embedder, _ = make(translator=FakeTranslator(fail=True))

    out = use_case.execute(SearchQuery(text="xe cuu hoa", use_expanded_prompt=False))

    assert embedder.texts == ["xe cuu hoa"]
    assert out.translated_query is None
    assert out.warnings == ("translator unavailable (TimeoutError); searched the original text",)
    assert len(out.results) == 2


def test_rewriter_failure_falls_back_to_translation_with_warning() -> None:
    use_case, _, embedder, _ = make(rewriter=FakeRewriter(fail=True))

    out = use_case.execute(SearchQuery(text="car"))

    assert embedder.texts == ["en:car"]
    assert out.expanded_prompt is None
    assert out.warnings == ("query_rewriter unavailable (ValueError); used the translated query",)


def test_vector_store_failure_returns_empty_results_with_warning() -> None:
    use_case, _, _, _ = make(repo=FakeRepository(fail=True))

    out = use_case.execute(SearchQuery(text="car"))

    assert out.results == ()
    assert out.warnings == ("vector search failed (zilliz: TimeoutError)",)


def test_branches_without_data_are_reported() -> None:
    use_case, _, _, _ = make()

    out = use_case.execute(
        SearchQuery(text="car", ocr_query="bien bao", audio_query="gia xang", objects=("car",))
    )

    assert out.warnings == (
        "ocr: no data yet (G2b); ocr_query ignored",
        "asr: no data yet (G2b); audio_query ignored",
        "objects: no data yet (G2b); object filter ignored",
    )
    assert len(out.results) == 2


def test_text_only_branches_without_visual_query_return_nothing_but_warnings() -> None:
    use_case, _, embedder, _ = make()

    out = use_case.execute(SearchQuery(ocr_query="bien bao"))

    assert embedder.texts == []
    assert out.results == ()
    assert out.warnings == ("ocr: no data yet (G2b); ocr_query ignored",)


@pytest.mark.parametrize("bad", ["", "   "])
def test_search_query_still_validates(bad: str) -> None:
    from heliosearch_core.domain.errors import InvalidQueryError

    with pytest.raises(InvalidQueryError):
        SearchQuery(text=bad)
