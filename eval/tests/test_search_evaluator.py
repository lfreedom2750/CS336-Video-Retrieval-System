"""P1.7: search evaluator (spec 4, 12). Expected values are computed by hand in comments.

Fixture (tau = 2000 ms):
  q1 description: answer V1 [10000, 20000]
     results V2@15000, V1@21500 -> first hit rank 2
  q2 speech: answers V2 [5000, 6000], V3 [0, 1000]
     results V3@3500 (> 1000+2000), V2@2999 (< 5000-2000), V2@3000 -> first hit rank 3
  q3 ocr: answer V1 [50000, 60000]
     results 100 misses, then a hit at rank 101 -> no hit (ranks cut at 100)
  q4 no_answer: no answers -> excluded from recall/MRR
Answerable = 3. Recall@1 = 0, Recall@5 = Recall@20 = Recall@100 = 2/3.
MRR = (1/2 + 1/3 + 0) / 3 = 5/18.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from heliosearch_eval.search import (
    Answer,
    EvaluationInputError,
    GoldenQuery,
    QueryRun,
    QueryType,
    RetrievedItem,
    evaluate,
    first_hit_rank,
    is_hit,
    load_golden,
    load_runs,
    mrr,
    percentile,
    recall_at_k,
)
from heliosearch_eval.search_cli import main

TAU = 2000


def _golden() -> list[GoldenQuery]:
    return [
        GoldenQuery("q1", "a red car", QueryType.DESCRIPTION, (Answer("V1", 10_000, 20_000),)),
        GoldenQuery(
            "q2",
            "spoken words",
            QueryType.SPEECH,
            (Answer("V2", 5_000, 6_000), Answer("V3", 0, 1_000)),
        ),
        GoldenQuery("q3", "text on screen", QueryType.OCR, (Answer("V1", 50_000, 60_000),)),
        GoldenQuery("q4", "nothing like this exists", QueryType.NO_ANSWER, ()),
    ]


def _runs() -> list[QueryRun]:
    q3 = (*(RetrievedItem("V9", i) for i in range(100)), RetrievedItem("V1", 55_000))
    return [
        QueryRun("q1", (RetrievedItem("V2", 15_000), RetrievedItem("V1", 21_500)), 100.0),
        QueryRun(
            "q2",
            (RetrievedItem("V3", 3_500), RetrievedItem("V2", 2_999), RetrievedItem("V2", 3_000)),
            200.0,
        ),
        QueryRun("q3", q3, 300.0),
        QueryRun("q4", (RetrievedItem("V1", 1),), 400.0),
    ]


# ---------------------------------------------------------------- hit and rank


@pytest.mark.parametrize(
    ("time_ms", "expected"),
    [
        (8_000, True),  # start - tau, inclusive
        (7_999, False),
        (22_000, True),  # end + tau, inclusive
        (22_001, False),
        (15_000, True),
    ],
)
def test_hit_window_includes_tau_on_both_sides(time_ms: int, expected: bool) -> None:
    answers = (Answer("V1", 10_000, 20_000),)
    assert is_hit(RetrievedItem("V1", time_ms), answers, TAU) is expected


def test_hit_requires_same_video() -> None:
    assert not is_hit(RetrievedItem("V2", 15_000), (Answer("V1", 10_000, 20_000),), TAU)


def test_first_hit_rank_is_one_based_and_cut_at_max_rank() -> None:
    golden, runs = _golden(), _runs()
    assert first_hit_rank(runs[0].results, golden[0].answers, TAU) == 2
    assert first_hit_rank(runs[1].results, golden[1].answers, TAU) == 3
    assert first_hit_rank(runs[2].results, golden[2].answers, TAU) is None
    assert first_hit_rank(runs[2].results, golden[2].answers, TAU, max_rank=101) == 101


# ---------------------------------------------------------------- aggregate metrics


def test_recall_and_mrr_on_ranks() -> None:
    ranks = [2, 3, None]
    assert recall_at_k(ranks, 1) == 0.0
    assert recall_at_k(ranks, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranks, 3) == pytest.approx(2 / 3)
    assert mrr(ranks) == pytest.approx(5 / 18)


def test_metrics_on_empty_input_are_undefined() -> None:
    assert recall_at_k([], 5) is None
    assert mrr([]) is None


@pytest.mark.parametrize(
    ("values", "p", "expected"),
    [
        ([1.0, 2.0, 3.0, 4.0], 0.5, 2.5),
        ([1.0, 2.0, 3.0, 4.0], 0.95, 3.85),  # pos = 3 * 0.95 = 2.85 -> 3 + 0.85 * 1
        ([4.0, 1.0, 3.0, 2.0], 0.0, 1.0),
        ([7.0], 0.95, 7.0),
    ],
)
def test_percentile_linear_interpolation(values: list[float], p: float, expected: float) -> None:
    assert percentile(values, p) == pytest.approx(expected)


# ---------------------------------------------------------------- evaluate


def test_evaluate_overall_and_by_type() -> None:
    report = evaluate(_golden(), _runs(), tau_ms=TAU, warmup=1)

    assert report.overall.queries == 3
    assert report.overall.recall == {
        1: 0.0,
        5: pytest.approx(2 / 3),
        20: pytest.approx(2 / 3),
        100: pytest.approx(2 / 3),
    }
    assert report.overall.mrr == pytest.approx(5 / 18)
    assert report.no_answer_queries == 1

    assert set(report.by_type) == {QueryType.DESCRIPTION, QueryType.SPEECH, QueryType.OCR}
    description = report.by_type[QueryType.DESCRIPTION]
    assert (description.queries, description.recall[1], description.recall[5]) == (1, 0.0, 1.0)
    assert description.mrr == pytest.approx(0.5)
    assert report.by_type[QueryType.SPEECH].mrr == pytest.approx(1 / 3)
    assert report.by_type[QueryType.OCR].mrr == 0.0


def test_evaluate_latency_skips_warmup_runs_in_file_order() -> None:
    # warmup=1 drops q1 (100); remaining 200, 300, 400.
    latency = evaluate(_golden(), _runs(), tau_ms=TAU, warmup=1).latency_ms
    assert latency is not None
    assert latency.count == 3
    assert latency.p50 == pytest.approx(300.0)
    assert latency.p95 == pytest.approx(390.0)  # pos = 2 * 0.95 = 1.9 -> 300 + 0.9 * 100
    assert latency.max == pytest.approx(400.0)


def test_evaluate_latency_is_none_when_only_warmup_runs() -> None:
    assert evaluate(_golden(), _runs(), tau_ms=TAU, warmup=4).latency_ms is None


def test_missing_run_counts_as_miss_and_unknown_runs_are_reported() -> None:
    runs = [r for r in _runs() if r.query_id != "q1"]
    runs.append(QueryRun("q-extra", (), 1.0))

    report = evaluate(_golden(), runs, tau_ms=TAU, warmup=0)

    assert report.missing_runs == ("q1",)
    assert report.unknown_runs == ("q-extra",)
    assert report.overall.queries == 3
    assert report.overall.mrr == pytest.approx((0 + 1 / 3 + 0) / 3)


# ---------------------------------------------------------------- loading and validation


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _golden_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "q1",
        "query": "a red car",
        "type": "description",
        "answers": [{"video_id": "V1", "start_ms": 10_000, "end_ms": 20_000}],
    }
    row.update(overrides)
    return row


def test_load_golden_round_trip(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "g.jsonl",
        [_golden_row(), _golden_row(id="q2", type="no_answer", answers=[])],
    )
    golden = load_golden(path)
    assert golden[0] == GoldenQuery(
        "q1", "a red car", QueryType.DESCRIPTION, (Answer("V1", 10_000, 20_000),)
    )
    assert golden[1].query_type is QueryType.NO_ANSWER


def test_load_golden_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    path.write_text(json.dumps(_golden_row()) + "\n\n", encoding="utf-8")
    assert len(load_golden(path)) == 1


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([_golden_row(), _golden_row()], "duplicate id 'q1'"),
        ([_golden_row(type="vibes")], "unknown type 'vibes'"),
        ([_golden_row(answers=[])], "needs at least one answer"),
        ([_golden_row(type="no_answer")], "must not have answers"),
        (
            [_golden_row(answers=[{"video_id": "V1", "start_ms": 5, "end_ms": 4}])],
            "start_ms > end_ms",
        ),
        (
            [_golden_row(answers=[{"video_id": "V1", "start_ms": -1, "end_ms": 4}])],
            "non-negative integer",
        ),
        ([_golden_row(query="  ")], "empty query"),
        ([{"id": "q1"}], "missing field"),
    ],
)
def test_load_golden_rejects_invalid_rows(
    tmp_path: Path, rows: list[dict[str, Any]], message: str
) -> None:
    path = _write_jsonl(tmp_path / "g.jsonl", rows)
    with pytest.raises(EvaluationInputError, match=message):
        load_golden(path)


def test_load_errors_name_the_line(tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    path.write_text(json.dumps(_golden_row()) + "\n{not json\n", encoding="utf-8")
    with pytest.raises(EvaluationInputError, match=r"g\.jsonl:2"):
        load_golden(path)


def test_load_runs_keeps_file_order_and_validates(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "r.jsonl",
        [
            {"id": "q2", "results": [{"video_id": "V2", "time_ms": 3000}], "latency_ms": 12.5},
            {"id": "q1", "results": [], "latency_ms": None},
        ],
    )
    runs = load_runs(path)
    assert [r.query_id for r in runs] == ["q2", "q1"]
    assert runs[0].results == (RetrievedItem("V2", 3000),)
    assert runs[1].latency_ms is None

    bad = _write_jsonl(tmp_path / "bad.jsonl", [{"id": "q1", "results": [{"video_id": "V1"}]}])
    with pytest.raises(EvaluationInputError, match="missing field 'time_ms'"):
        load_runs(bad)

    dup = _write_jsonl(tmp_path / "dup.jsonl", [{"id": "q1", "results": []}] * 2)
    with pytest.raises(EvaluationInputError, match="duplicate id 'q1'"):
        load_runs(dup)


# ---------------------------------------------------------------- CLI


def _cli_inputs(tmp_path: Path) -> tuple[Path, Path]:
    golden = _write_jsonl(
        tmp_path / "golden.jsonl",
        [
            _golden_row(),
            _golden_row(
                id="q2",
                type="speech",
                answers=[{"video_id": "V2", "start_ms": 5000, "end_ms": 6000}],
            ),
        ],
    )
    results = _write_jsonl(
        tmp_path / "results.jsonl",
        [
            {"id": "q1", "results": [{"video_id": "V1", "time_ms": 12000}], "latency_ms": 50},
            {"id": "q2", "results": [{"video_id": "V9", "time_ms": 1}], "latency_ms": 70},
        ],
    )
    return golden, results


def test_cli_writes_json_and_markdown_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    golden, results = _cli_inputs(tmp_path)
    out_json, out_md = tmp_path / "report.json", tmp_path / "report.md"

    code = main(
        [
            "--golden", str(golden),
            "--results", str(results),
            "--warmup", "0",
            "--label", "unit-test",
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ]
    )  # fmt: skip

    assert code == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["label"] == "unit-test"
    assert report["tau_ms"] == 2000
    assert report["overall"] == {
        "queries": 2,
        "recall": {"1": 0.5, "5": 0.5, "20": 0.5, "100": 0.5},
        "mrr": 0.5,
    }
    assert report["by_type"]["speech"]["mrr"] == 0.0
    assert report["latency_ms"] == {"count": 2, "p50": 60.0, "p95": 69.0, "max": 70.0}
    assert len(report["inputs"]["golden_sha256"]) == 64
    markdown = out_md.read_text(encoding="utf-8")
    assert "| overall | 2 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |" in markdown
    assert markdown in capsys.readouterr().out


def test_cli_reports_input_errors_with_exit_code_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = _write_jsonl(tmp_path / "golden.jsonl", [_golden_row(type="vibes")])
    results = _write_jsonl(tmp_path / "results.jsonl", [])

    assert main(["--golden", str(golden), "--results", str(results)]) == 2
    assert "unknown type 'vibes'" in capsys.readouterr().err
