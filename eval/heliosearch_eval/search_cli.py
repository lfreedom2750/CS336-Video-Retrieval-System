"""CLI for the search evaluator.

    uv run python -m heliosearch_eval.search_cli \\
        --golden eval/search_golden.jsonl --results run.jsonl \\
        --label baseline --commit <git sha> --out-json report.json --out-md report.md

Input formats (one JSON object per line):
- golden:  {"id", "query", "type", "answers": [{"video_id", "start_ms", "end_ms"}]}
           type is one of: description, speech, ocr, filter, no_diacritics, no_answer.
- results: {"id", "results": [{"video_id", "time_ms"}], "latency_ms"}, ranked best first,
           lines in the order the queries were run.

Exit code: 0 on success, 2 on invalid input (the message names file and line).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from heliosearch_eval.search import (
    DEFAULT_KS,
    DEFAULT_MAX_RANK,
    DEFAULT_TAU_MS,
    DEFAULT_WARMUP,
    EvaluationInputError,
    GroupMetrics,
    QueryType,
    SearchReport,
    evaluate,
    load_golden,
    load_runs,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _group_json(group: GroupMetrics) -> dict[str, Any]:
    return {
        "queries": group.queries,
        "recall": {str(k): v for k, v in group.recall.items()},
        "mrr": group.mrr,
    }


def report_to_json(report: SearchReport, meta: dict[str, Any]) -> dict[str, Any]:
    latency = report.latency_ms
    return {
        **meta,
        "tau_ms": report.tau_ms,
        "ks": list(report.ks),
        "max_rank": report.max_rank,
        "warmup": report.warmup,
        "overall": _group_json(report.overall),
        "by_type": {t.value: _group_json(g) for t, g in report.by_type.items()},
        "no_answer_queries": report.no_answer_queries,
        "missing_runs": list(report.missing_runs),
        "unknown_runs": list(report.unknown_runs),
        "latency_ms": None
        if latency is None
        else {"count": latency.count, "p50": latency.p50, "p95": latency.p95, "max": latency.max},
    }


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _row(name: str, group: GroupMetrics, ks: Sequence[int]) -> str:
    cells = [name, str(group.queries), *(_fmt(group.recall[k]) for k in ks), _fmt(group.mrr)]
    return "| " + " | ".join(cells) + " |"


def report_to_markdown(report: SearchReport, meta: dict[str, Any]) -> str:
    ks = report.ks
    lines = [
        f"# Search evaluation: {meta.get('label') or 'unlabeled'}",
        "",
        f"- Generated (UTC): {meta['generated_at']}",
        f"- Commit: {meta.get('commit') or 'not given'}",
        f"- Golden: `{meta['inputs']['golden']}` (sha256 {meta['inputs']['golden_sha256'][:12]})",
        f"- Results: `{meta['inputs']['results']}` "
        f"(sha256 {meta['inputs']['results_sha256'][:12]})",
        f"- tau = {report.tau_ms} ms; ranks cut at {report.max_rank}; "
        f"latency skips the first {report.warmup} runs",
        "",
        "| group | queries | " + " | ".join(f"R@{k}" for k in ks) + " | MRR |",
        "|---|---:|" + "---:|" * len(ks) + "---:|",
        _row("overall", report.overall, ks),
    ]
    lines += [_row(t.value, report.by_type[t], ks) for t in QueryType if t in report.by_type]
    latency = report.latency_ms
    lines += [
        "",
        f"- `no_answer` queries (excluded from Recall/MRR): {report.no_answer_queries}",
        f"- Golden queries without a run (scored as misses): {len(report.missing_runs)}"
        + (f" ({', '.join(report.missing_runs)})" if report.missing_runs else ""),
        f"- Runs not in the golden set (ignored): {len(report.unknown_runs)}"
        + (f" ({', '.join(report.unknown_runs)})" if report.unknown_runs else ""),
        "- Latency (ms): "
        + (
            "n/a (no runs left after warm-up)"
            if latency is None
            else f"p50 {latency.p50:.1f}, p95 {latency.p95:.1f}, max {latency.max:.1f} "
            f"over {latency.count} runs"
        ),
    ]
    return "\n".join(lines) + "\n"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score search results against a golden set.")
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--tau-ms", type=int, default=DEFAULT_TAU_MS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--max-rank", type=int, default=DEFAULT_MAX_RANK)
    parser.add_argument("--label", default=None, help="Run name, e.g. 'baseline'")
    parser.add_argument("--commit", default=None, help="System commit that produced the results")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        golden = load_golden(args.golden)
        runs = load_runs(args.results)
        report = evaluate(
            golden,
            runs,
            tau_ms=args.tau_ms,
            ks=DEFAULT_KS,
            max_rank=args.max_rank,
            warmup=args.warmup,
        )
    except (EvaluationInputError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    meta: dict[str, Any] = {
        "label": args.label,
        "commit": args.commit,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs": {
            "golden": args.golden.as_posix(),
            "golden_sha256": _sha256(args.golden),
            "results": args.results.as_posix(),
            "results_sha256": _sha256(args.results),
        },
    }
    markdown = report_to_markdown(report, meta)
    if args.out_json is not None:
        payload = json.dumps(report_to_json(report, meta), indent=2, ensure_ascii=False)
        args.out_json.write_text(payload + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.write_text(markdown, encoding="utf-8")
    # The default Windows console (cp1252) cannot print every character of a label.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
