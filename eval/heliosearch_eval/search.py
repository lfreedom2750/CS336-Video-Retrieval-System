"""Search evaluator: golden set + system results -> Recall@K, MRR, latency (spec 4, 12).

Written independently of system code (import-linter forbids importing it), so the scorer
cannot inherit the system's own notion of a correct result.

Definitions (spec 4):
- Hit: same `video_id` as an answer and `start_ms - tau <= time_ms <= end_ms + tau`.
- Recall@K: share of answerable queries with at least one hit in the top K.
- MRR: mean of 1 / rank of the first hit; 0 when there is no hit in the top `max_rank`.
- Latency: p50 / p95 / max over runs in file order, after dropping `warmup` runs.

Queries of type `no_answer` are excluded from Recall and MRR and only counted; how to score
them is part of the metric definitions decided at P1.8 (D14).
"""

from __future__ import annotations

import enum
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_TAU_MS = 2_000
DEFAULT_KS = (1, 5, 20, 100)
DEFAULT_MAX_RANK = 100
DEFAULT_WARMUP = 3


class EvaluationInputError(ValueError):
    """A golden or results file is malformed; the message names file and line."""


class QueryType(enum.Enum):
    DESCRIPTION = "description"
    SPEECH = "speech"
    OCR = "ocr"
    FILTER = "filter"
    NO_DIACRITICS = "no_diacritics"
    NO_ANSWER = "no_answer"


@dataclass(frozen=True)
class Answer:
    video_id: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class GoldenQuery:
    query_id: str
    query: str
    query_type: QueryType
    answers: tuple[Answer, ...]


@dataclass(frozen=True)
class RetrievedItem:
    video_id: str
    time_ms: int


@dataclass(frozen=True)
class QueryRun:
    query_id: str
    results: tuple[RetrievedItem, ...]
    latency_ms: float | None


@dataclass(frozen=True)
class GroupMetrics:
    queries: int
    recall: dict[int, float | None]
    mrr: float | None


@dataclass(frozen=True)
class LatencySummary:
    count: int
    p50: float
    p95: float
    max: float


@dataclass(frozen=True)
class SearchReport:
    tau_ms: int
    ks: tuple[int, ...]
    max_rank: int
    warmup: int
    overall: GroupMetrics
    by_type: dict[QueryType, GroupMetrics]
    no_answer_queries: int
    missing_runs: tuple[str, ...]
    unknown_runs: tuple[str, ...]
    latency_ms: LatencySummary | None


# ---------------------------------------------------------------- metrics


def is_hit(item: RetrievedItem, answers: Sequence[Answer], tau_ms: int) -> bool:
    return any(
        item.video_id == a.video_id and a.start_ms - tau_ms <= item.time_ms <= a.end_ms + tau_ms
        for a in answers
    )


def first_hit_rank(
    results: Sequence[RetrievedItem],
    answers: Sequence[Answer],
    tau_ms: int,
    max_rank: int = DEFAULT_MAX_RANK,
) -> int | None:
    """1-based rank of the first hit within the top `max_rank`, else None."""
    for rank, item in enumerate(results[:max_rank], start=1):
        if is_hit(item, answers, tau_ms):
            return rank
    return None


def recall_at_k(ranks: Sequence[int | None], k: int) -> float | None:
    if not ranks:
        return None
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: Sequence[int | None]) -> float | None:
    if not ranks:
        return None
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


def percentile(values: Sequence[float], p: float) -> float:
    """Linear interpolation between closest ranks (numpy's default method)."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be within [0, 1], got {p}")
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _group(ranks: Sequence[int | None], ks: Sequence[int]) -> GroupMetrics:
    return GroupMetrics(len(ranks), {k: recall_at_k(ranks, k) for k in ks}, mrr(ranks))


def evaluate(
    golden: Sequence[GoldenQuery],
    runs: Sequence[QueryRun],
    *,
    tau_ms: int = DEFAULT_TAU_MS,
    ks: Sequence[int] = DEFAULT_KS,
    max_rank: int = DEFAULT_MAX_RANK,
    warmup: int = DEFAULT_WARMUP,
) -> SearchReport:
    """Score `runs` against `golden`. A golden query without a run counts as a miss."""
    if max(ks) > max_rank:
        raise ValueError(f"largest K ({max(ks)}) exceeds max_rank ({max_rank})")
    run_by_id = {run.query_id: run for run in runs}
    golden_ids = {q.query_id for q in golden}

    ranks: list[int | None] = []
    ranks_by_type: dict[QueryType, list[int | None]] = {}
    missing: list[str] = []
    no_answer = 0
    for query in golden:
        if query.query_type is QueryType.NO_ANSWER:
            no_answer += 1
            continue
        run = run_by_id.get(query.query_id)
        if run is None:
            missing.append(query.query_id)
            rank = None
        else:
            rank = first_hit_rank(run.results, query.answers, tau_ms, max_rank)
        ranks.append(rank)
        ranks_by_type.setdefault(query.query_type, []).append(rank)

    latencies = [r.latency_ms for r in runs if r.latency_ms is not None][warmup:]
    latency = (
        LatencySummary(
            count=len(latencies),
            p50=percentile(latencies, 0.50),
            p95=percentile(latencies, 0.95),
            max=max(latencies),
        )
        if latencies
        else None
    )

    return SearchReport(
        tau_ms=tau_ms,
        ks=tuple(ks),
        max_rank=max_rank,
        warmup=warmup,
        overall=_group(ranks, ks),
        by_type={t: _group(r, ks) for t, r in ranks_by_type.items()},
        no_answer_queries=no_answer,
        missing_runs=tuple(missing),
        unknown_runs=tuple(r.query_id for r in runs if r.query_id not in golden_ids),
        latency_ms=latency,
    )


# ---------------------------------------------------------------- loading


def _jsonl(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield (location, object) per non-blank line; location is `file:line` for errors."""
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            where = f"{path.name}:{number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvaluationInputError(f"{where}: invalid JSON ({exc.msg})") from exc
            if not isinstance(row, dict):
                raise EvaluationInputError(f"{where}: expected a JSON object")
            yield where, row


def _field(row: Mapping[str, Any], name: str, where: str) -> Any:
    if name not in row:
        raise EvaluationInputError(f"{where}: missing field '{name}'")
    return row[name]


def _text(row: Mapping[str, Any], name: str, where: str) -> str:
    value = _field(row, name, where)
    if not isinstance(value, str) or not value.strip():
        raise EvaluationInputError(f"{where}: '{name}' must be a non-empty string")
    return value


def _ms(row: Mapping[str, Any], name: str, where: str) -> int:
    value = _field(row, name, where)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise EvaluationInputError(f"{where}: '{name}' must be a non-negative integer (ms)")
    return value


def _list(row: Mapping[str, Any], name: str, where: str) -> list[Any]:
    value = _field(row, name, where)
    if not isinstance(value, list):
        raise EvaluationInputError(f"{where}: '{name}' must be a list")
    return value


def _check_unique(query_id: str, seen: set[str], where: str) -> None:
    if query_id in seen:
        raise EvaluationInputError(f"{where}: duplicate id '{query_id}'")
    seen.add(query_id)


def load_golden(path: Path) -> list[GoldenQuery]:
    queries: list[GoldenQuery] = []
    seen: set[str] = set()
    for where, row in _jsonl(path):
        query_id = _text(row, "id", where)
        _check_unique(query_id, seen, where)
        query = _field(row, "query", where)
        if not isinstance(query, str) or not query.strip():
            raise EvaluationInputError(f"{where}: empty query")
        raw_type = _field(row, "type", where)
        try:
            query_type = QueryType(raw_type)
        except ValueError as exc:
            raise EvaluationInputError(f"{where}: unknown type '{raw_type}'") from exc
        answers = []
        for raw in _list(row, "answers", where):
            if not isinstance(raw, dict):
                raise EvaluationInputError(f"{where}: each answer must be a JSON object")
            answer = Answer(_text(raw, "video_id", where), _ms(raw, "start_ms", where),
                            _ms(raw, "end_ms", where))  # fmt: skip
            if answer.start_ms > answer.end_ms:
                raise EvaluationInputError(f"{where}: answer has start_ms > end_ms")
            answers.append(answer)
        if query_type is QueryType.NO_ANSWER and answers:
            raise EvaluationInputError(f"{where}: type 'no_answer' must not have answers")
        if query_type is not QueryType.NO_ANSWER and not answers:
            raise EvaluationInputError(f"{where}: type '{raw_type}' needs at least one answer")
        queries.append(GoldenQuery(query_id, query, query_type, tuple(answers)))
    return queries


def load_runs(path: Path) -> list[QueryRun]:
    """Runs in file order (the order matters for dropping warm-up latencies)."""
    runs: list[QueryRun] = []
    seen: set[str] = set()
    for where, row in _jsonl(path):
        query_id = _text(row, "id", where)
        _check_unique(query_id, seen, where)
        items = []
        for raw in _list(row, "results", where):
            if not isinstance(raw, dict):
                raise EvaluationInputError(f"{where}: each result must be a JSON object")
            items.append(RetrievedItem(_text(raw, "video_id", where), _ms(raw, "time_ms", where)))
        latency = row.get("latency_ms")
        if latency is not None and (
            isinstance(latency, bool) or not isinstance(latency, int | float) or latency < 0
        ):
            raise EvaluationInputError(f"{where}: 'latency_ms' must be a non-negative number")
        runs.append(QueryRun(query_id, tuple(items), None if latency is None else float(latency)))
    return runs
