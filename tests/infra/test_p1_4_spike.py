"""P1.4: Vietnamese full-text spike on Zilliz (spec 3.4, D6, ADR-002 condition 2).

Unit tests use the local reference backend or a fake Zilliz client; no network.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "infra" / "spikes" / "data"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "p1_4_zilliz_vi", REPO / "infra" / "spikes" / "p1_4_zilliz_vi.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["p1_4_zilliz_vi"] = module
    spec.loader.exec_module(module)
    return module


sp = _load()

# Vietnamese test strings are written as escapes (AGENTS.md: English-only code).
DA_NANG = "\u0110\u00e0 N\u1eb5ng"  # "Da Nang" with diacritics and capital D-stroke
DONG_BANG = "\u0110\u1ed2NG B\u1eb0NG"  # upper case, D-stroke
DAK_LAK = "\u0111\u1eafk l\u1eafk"


# ------------------------------------------------------------------ helpers


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (DA_NANG, "Da Nang"),
        (DONG_BANG, "DONG BANG"),
        (DAK_LAK, "dak lak"),
        ("TP.HCM 76,5", "TP.HCM 76,5"),
    ],
)
def test_strip_diacritics_maps_d_stroke_and_tone_marks(text: str, expected: str) -> None:
    assert sp.strip_diacritics(text) == expected


def test_score_hit_at_k_and_mrr_by_type() -> None:
    queries = [
        sp.Query("a", "x", "t1", ("d1",)),
        sp.Query("b", "y", "t1", ("d2",)),
        sp.Query("c", "z", "t2", ("d3",)),
    ]
    rankings = {"a": ["d1", "d9"], "b": ["d7", "d8", "d2"], "c": ["d9"]}

    result = sp.score(queries, rankings)

    assert result["overall"] == {"queries": 3, "hit@1": 0.333, "hit@5": 0.667, "mrr": 0.444}
    assert result["by_type"]["t1"] == {"queries": 2, "hit@1": 0.5, "hit@5": 1.0, "mrr": 0.667}
    assert result["by_type"]["t2"] == {"queries": 1, "hit@1": 0.0, "hit@5": 0.0, "mrr": 0.0}
    assert result["misses"] == ["c"]


def test_load_rejects_unknown_relevant_ids_and_duplicate_ids(tmp_path: Path) -> None:
    corpus = tmp_path / "c.jsonl"
    corpus.write_text('{"id": "d1", "source": "asr", "text": "a"}\n', encoding="utf-8")
    bad = tmp_path / "q.jsonl"
    bad.write_text(
        '{"id": "q1", "type": "t", "query": "a", "relevant": ["d2"]}\n', encoding="utf-8"
    )
    dup = tmp_path / "q2.jsonl"
    dup.write_text(
        '{"id": "q1", "type": "t", "query": "a", "relevant": ["d1"]}\n'
        '{"id": "q1", "type": "t", "query": "b", "relevant": ["d1"]}\n',
        encoding="utf-8",
    )
    docs = sp.load_corpus(corpus)

    with pytest.raises(sp.SpikeInputError, match="d2"):
        sp.load_queries(bad, docs)
    with pytest.raises(sp.SpikeInputError, match="duplicate"):
        sp.load_queries(dup, docs)


def test_shipped_data_is_valid() -> None:
    docs = sp.load_corpus(DATA / "p1_4_corpus.jsonl")
    queries = sp.load_queries(DATA / "p1_4_queries.jsonl", docs)

    assert len(docs) == 30
    assert len(queries) == 30
    assert {q.query_type for q in queries} >= {"diacritics", "no_diacritics", "d_stroke"}


# ------------------------------------------------------------------ local reference backend


def test_local_backend_folding_makes_unaccented_queries_match() -> None:
    backend = sp.LocalBm25Backend()
    docs = [
        sp.Doc("d1", "ocr", f"{DA_NANG} du l\u1ecbch"),
        sp.Doc("d2", "asr", "gi\u00e1 x\u0103ng"),
    ]
    plain = backend.build_index("standard", sp.CONFIGS["standard"].params, docs)
    folded = backend.build_index("standard_fold", sp.CONFIGS["standard_fold"].params, docs)

    assert backend.analyze([DA_NANG], sp.CONFIGS["standard"].params) == [
        ["\u0111\u00e0", "n\u1eb5ng"]
    ]
    assert backend.analyze([DA_NANG], sp.CONFIGS["icu_fold"].params) == [["da", "nang"]]
    assert backend.search(plain, "da nang", 5) == []
    assert backend.search(folded, "da nang", 5) == ["d1"]


def test_run_spike_locally_on_shipped_data() -> None:
    docs = sp.load_corpus(DATA / "p1_4_corpus.jsonl")
    queries = sp.load_queries(DATA / "p1_4_queries.jsonl", docs)

    report = sp.run_spike(sp.LocalBm25Backend(), docs, queries, ranking=True)

    assert report["backend"] == "local"
    assert report["fold_checks"]["standard"] is False
    assert report["fold_checks"]["icu_fold"] is True
    ranking = report["ranking"]
    # Without folding, unaccented queries cannot match accented text; with folding they can.
    plain = ranking["standard"]["by_type"]["no_diacritics"]["hit@5"]
    folded = ranking["code_fold"]["by_type"]["no_diacritics"]["hit@5"]
    assert folded > 0.8
    assert folded - plain >= 0.3  # plain matches only words that carry no marks ("xe", "kon tum")
    assert ranking["code_fold"]["overall"]["hit@5"] >= ranking["standard"]["overall"]["hit@5"]


# ------------------------------------------------------------------ Zilliz backend, fake client


class FakeAnalyzeResult:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens


class FakeMilvus:
    def __init__(self, fail_search: bool = False) -> None:
        self.created: list[str] = []
        self.dropped: list[str] = []
        self.inserted: dict[str, list[dict[str, Any]]] = {}
        self.fail_search = fail_search
        self.timeouts: list[Any] = []

    def run_analyzer(
        self, texts: list[str], analyzer_params: dict[str, Any], timeout: float
    ) -> list[Any]:
        self.timeouts.append(timeout)
        return [FakeAnalyzeResult(t.lower().split()) for t in texts]

    def prepare_index_params(self) -> Any:
        class IndexParams:
            def __init__(self) -> None:
                self.indexes: list[dict[str, Any]] = []

            def add_index(self, **kwargs: Any) -> None:
                self.indexes.append(kwargs)

        return IndexParams()

    def create_collection(self, collection_name: str, **_: Any) -> None:
        self.created.append(collection_name)

    def insert(self, collection_name: str, data: list[dict[str, Any]], timeout: float) -> None:
        self.inserted[collection_name] = data

    def search(self, collection_name: str, data: list[str], **_: Any) -> list[list[dict[str, Any]]]:
        if self.fail_search:
            raise RuntimeError("search failed")
        rows = self.inserted[collection_name]
        hits = [r for r in rows if set(data[0].split()) & set(r["text"].lower().split())]
        return [[{"id": r["id"], "entity": {"id": r["id"]}} for r in hits]]

    def drop_collection(self, collection_name: str, timeout: float) -> None:
        self.dropped.append(collection_name)


def test_zilliz_backend_uses_prefixed_temp_collections_and_drops_them() -> None:
    fake = FakeMilvus()
    backend = sp.ZillizBackend(fake, timeout_s=7.0)
    docs = [sp.Doc("d1", "asr", "a b"), sp.Doc("d2", "asr", "c d")]
    queries = [sp.Query("q1", "c", "t", ("d2",))]

    report = sp.run_spike(backend, docs, queries, ranking=True)

    assert report["ranking"]["standard"]["overall"]["hit@1"] == 1.0
    assert len(fake.created) == len(sp.CONFIGS)
    assert all(name.startswith(sp.TEMP_PREFIX) for name in fake.created)
    assert sorted(fake.dropped) == sorted(fake.created)
    assert set(fake.timeouts) == {7.0}


def test_zilliz_backend_drops_its_collection_when_search_fails() -> None:
    fake = FakeMilvus(fail_search=True)
    backend = sp.ZillizBackend(fake, timeout_s=5.0)

    with pytest.raises(RuntimeError):
        sp.run_spike(
            backend, [sp.Doc("d1", "asr", "a")], [sp.Query("q", "a", "t", ("d1",))], ranking=True
        )

    assert fake.created
    assert sorted(fake.dropped) == sorted(fake.created)


def test_zilliz_backend_refuses_to_drop_a_collection_it_did_not_create() -> None:
    backend = sp.ZillizBackend(FakeMilvus(), timeout_s=5.0)

    with pytest.raises(ValueError, match="not created by this run"):
        backend.drop("keyframes")


# ------------------------------------------------------------------ CLI


def test_cli_local_writes_reports(tmp_path: Path) -> None:
    out_json, out_md = tmp_path / "r.json", tmp_path / "r.md"

    code = sp.main(["--local", "--out-json", str(out_json), "--out-md", str(out_md)])

    assert code == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["backend"] == "local"
    assert len(report["inputs"]) == 2
    assert "| code_fold |" in out_md.read_text(encoding="utf-8")


def test_cli_skips_without_zilliz_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("HELIO_ZILLIZ_URI", raising=False)
    monkeypatch.delenv("HELIO_ZILLIZ_TOKEN", raising=False)

    code = sp.main(["--out-json", str(tmp_path / "r.json"), "--out-md", str(tmp_path / "r.md")])

    assert code == 0
    assert "SKIP" in capsys.readouterr().err
    assert not (tmp_path / "r.json").exists()
