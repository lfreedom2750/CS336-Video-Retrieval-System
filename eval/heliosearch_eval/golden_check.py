"""Checks on the hand-labelled search golden set (P1.6, spec 12).

    uv run python -m heliosearch_eval.golden_check --golden eval/search_golden.jsonl \\
        --manifest docs/data/manifest/video_manifest.jsonl --group K01

Format errors are those of `load_golden` (the same rules the evaluator applies). On top of that:
- errors: an answer points to a video missing from the manifest, or ends after the video ends;
- warnings: a video outside --group, an answer span longer than MAX_SPAN_MS, the same query text
  twice, coverage below the per-type targets, fewer queries than --min-queries.

Exit code: 0 no errors (warnings allowed unless --strict), 1 errors (or warnings with --strict),
2 unreadable input. Written independently of system code: reads only JSONL files.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from heliosearch_eval.search import EvaluationInputError, GoldenQuery, QueryType, load_golden

MAX_SPAN_MS = 60_000
MIN_QUERIES = 50
# v0 coverage (labeling guide, docs/evaluation/labeling_guide.md); sums to MIN_QUERIES.
DEFAULT_TARGETS: dict[str, int] = {
    QueryType.DESCRIPTION.value: 20,
    QueryType.SPEECH.value: 8,
    QueryType.OCR.value: 8,
    QueryType.FILTER.value: 5,
    QueryType.NO_DIACRITICS.value: 5,
    QueryType.NO_ANSWER.value: 4,
}


@dataclass
class CheckReport:
    total: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    coverage: dict[str, int] = field(default_factory=dict)
    answers_per_video: dict[str, int] = field(default_factory=dict)


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def check_golden(
    queries: Sequence[GoldenQuery],
    durations: Mapping[str, int],
    group: str | None,
    targets: Mapping[str, int] = DEFAULT_TARGETS,
    min_queries: int = MIN_QUERIES,
) -> CheckReport:
    report = CheckReport(total=len(queries))
    seen_text: dict[str, str] = {}
    per_video: Counter[str] = Counter()
    for query in queries:
        qid = query.query_id
        for answer in query.answers:
            per_video[answer.video_id] += 1
            duration = durations.get(answer.video_id)
            if duration is None:
                report.errors.append(f"{qid}: video {answer.video_id} is not in the manifest")
                continue
            if answer.end_ms > duration:
                report.errors.append(
                    f"{qid}: answer {answer.video_id} ends at {answer.end_ms} ms, "
                    f"after the video end ({duration} ms)"
                )
            if group and not answer.video_id.startswith(f"{group}_"):
                report.warnings.append(f"{qid}: video {answer.video_id} is outside batch {group}")
            span = answer.end_ms - answer.start_ms
            if span > MAX_SPAN_MS:
                report.warnings.append(
                    f"{qid}: answer {answer.video_id} spans {span} ms (> {MAX_SPAN_MS} ms); "
                    "narrow it to the moment that matches"
                )
        key = _normalize(query.query)
        if key in seen_text:
            report.warnings.append(f"{qid}: same query text as {seen_text[key]}")
        else:
            seen_text[key] = qid

    report.coverage = dict(Counter(q.query_type.value for q in queries))
    report.answers_per_video = dict(sorted(per_video.items()))
    for qtype, target in targets.items():
        have = report.coverage.get(qtype, 0)
        if have < target:
            report.warnings.append(f"coverage: {qtype} has {have} of {target}")
    if report.total < min_queries:
        report.warnings.append(f"total: {report.total} queries, target {min_queries}")
    return report


def load_durations(paths: Iterable[Path]) -> dict[str, int]:
    """video_id -> duration_ms from P1.1b manifests (copies collapse to one entry)."""
    durations: dict[str, int] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("video_id") and row.get("duration_ms"):
                durations[row["video_id"]] = int(row["duration_ms"])
    return durations


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--group", default=None, help="batch the set is labelled on, e.g. K01")
    parser.add_argument("--min-queries", type=int, default=MIN_QUERIES)
    parser.add_argument("--strict", action="store_true", help="warnings also fail")
    args = parser.parse_args(argv)

    try:
        queries = load_golden(args.golden)
        durations = load_durations(args.manifest)
    except (EvaluationInputError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = check_golden(queries, durations, args.group, min_queries=args.min_queries)
    print(f"{report.total} queries; coverage: {report.coverage}")
    print(f"answers per video: {len(report.answers_per_video)} videos")
    for message in report.errors:
        print(f"ERROR {message}")
    for message in report.warnings:
        print(f"WARN  {message}")
    if report.errors or (args.strict and report.warnings):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
