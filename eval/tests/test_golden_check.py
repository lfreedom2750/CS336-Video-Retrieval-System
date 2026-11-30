"""P1.6: checks on the hand-labelled search golden set (spec 12), independent of system code."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from heliosearch_eval.golden_check import DEFAULT_TARGETS, check_golden, load_durations, main
from heliosearch_eval.search import Answer, GoldenQuery, QueryType

DURATIONS = {"K01_V001": 600_000, "K01_V002": 900_000, "K02_V001": 700_000}


def q(qid: str, text: str, qtype: QueryType, *answers: tuple[str, int, int]) -> GoldenQuery:
    return GoldenQuery(qid, text, qtype, tuple(Answer(v, s, e) for v, s, e in answers))


def test_clean_set_has_no_errors_and_counts_coverage() -> None:
    queries = [
        q("k01-001", "a red truck on a bridge", QueryType.DESCRIPTION, ("K01_V001", 1000, 5000)),
        q("k01-002", "cat on a skateboard", QueryType.NO_ANSWER),
    ]

    report = check_golden(
        queries, DURATIONS, group="K01", targets={"description": 1}, min_queries=2
    )

    assert report.errors == []
    assert report.coverage == {"description": 1, "no_answer": 1}
    assert report.answers_per_video == {"K01_V001": 1}
    assert report.total == 2
    assert report.warnings == []


def test_errors_for_unknown_video_and_answer_past_the_end() -> None:
    queries = [
        q("a", "x", QueryType.DESCRIPTION, ("K01_V999", 0, 1000)),
        q("b", "y", QueryType.SPEECH, ("K01_V001", 590_000, 610_000)),
    ]

    report = check_golden(queries, DURATIONS, group=None, targets={})

    assert report.errors == [
        "a: video K01_V999 is not in the manifest",
        "b: answer K01_V001 ends at 610000 ms, after the video end (600000 ms)",
    ]


def test_warnings_for_other_batch_long_span_duplicates_and_targets() -> None:
    queries = [
        q("a", "Flood in the city", QueryType.DESCRIPTION, ("K02_V001", 0, 1000)),
        q("b", "  flood IN the city ", QueryType.DESCRIPTION, ("K01_V002", 0, 120_000)),
    ]

    report = check_golden(queries, DURATIONS, group="K01", targets={"description": 3, "ocr": 1})

    assert report.errors == []
    assert report.warnings == [
        "a: video K02_V001 is outside batch K01",
        "b: answer K01_V002 spans 120000 ms (> 60000 ms); narrow it to the moment that matches",
        "b: same query text as a",
        "coverage: description has 2 of 3",
        "coverage: ocr has 0 of 1",
        "total: 2 queries, target 50",
    ]


def test_default_targets_sum_to_the_v0_minimum() -> None:
    assert sum(DEFAULT_TARGETS.values()) == 50
    assert set(DEFAULT_TARGETS) == {t.value for t in QueryType}


# ------------------------------------------------------------------ files and CLI


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_load_durations_dedupes_by_video_id(tmp_path: Path) -> None:
    manifest = write_jsonl(
        tmp_path / "m.jsonl",
        [
            {"video_id": "K01_V001", "duration_ms": 600_000},
            {"video_id": "K01_V001", "duration_ms": 600_000},
            {"video_id": None, "duration_ms": 1},
            {"video_id": "K01_V002", "duration_ms": None},
        ],
    )

    assert load_durations([manifest]) == {"K01_V001": 600_000}


def test_cli_exit_codes(tmp_path: Path) -> None:
    manifest = write_jsonl(tmp_path / "m.jsonl", [{"video_id": "K01_V001", "duration_ms": 600_000}])
    good = write_jsonl(
        tmp_path / "good.jsonl",
        [{"id": "a", "query": "x", "type": "description",
          "answers": [{"video_id": "K01_V001", "start_ms": 0, "end_ms": 10}]}],
    )  # fmt: skip
    bad = write_jsonl(
        tmp_path / "bad.jsonl",
        [{"id": "a", "query": "x", "type": "description",
          "answers": [{"video_id": "K09_V001", "start_ms": 0, "end_ms": 10}]}],
    )  # fmt: skip
    broken = tmp_path / "broken.jsonl"
    broken.write_text("{not json\n", encoding="utf-8")
    common = ["--manifest", str(manifest), "--group", "K01"]

    assert main(["--golden", str(good), *common]) == 0  # warnings only (coverage)
    assert main(["--golden", str(bad), *common]) == 1
    assert main(["--golden", str(broken), *common]) == 2
    assert main(["--golden", str(tmp_path / "missing.jsonl"), *common]) == 2


@pytest.mark.parametrize("flag", ["--strict"])
def test_cli_strict_fails_on_warnings(tmp_path: Path, flag: str) -> None:
    manifest = write_jsonl(tmp_path / "m.jsonl", [{"video_id": "K01_V001", "duration_ms": 600_000}])
    good = write_jsonl(
        tmp_path / "good.jsonl",
        [{"id": "a", "query": "x", "type": "description",
          "answers": [{"video_id": "K01_V001", "start_ms": 0, "end_ms": 10}]}],
    )  # fmt: skip

    assert main(["--golden", str(good), "--manifest", str(manifest), flag]) == 1
