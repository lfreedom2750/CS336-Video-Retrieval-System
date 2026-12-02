"""Command-line interface of the pipeline (spec 5.4: presentation = cli.py).

    uv run python -m heliosearch_pipeline select \\
        --manifest p1=docs/data/manifest/video_manifest.jsonl --group K01
    uv run python -m heliosearch_pipeline run \\
        --manifest p1=docs/data/manifest/video_manifest.jsonl \\
        --videos-root p1=D:/heliosearch-data/HTV-Dataset-p1 \\
        --group K01 --out artifacts --stages source_check
    uv run --env-file .env python -m heliosearch_pipeline load \
        --artifacts D:/heliosearch-data/artifacts --group K01

`load` writes to Zilliz with HELIO_ZILLIZ_URI + HELIO_ZILLIZ_LOADER_TOKEN (a user with write
rights; never the read-only serving user). Credentials come from the environment only.
The run report is JSON on stdout; logs are JSON lines on stderr.
Exit code: 0 all selected videos done, 1 some videos failed (listed), 2 bad input.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from heliosearch_pipeline.application.ingest.ingest_batch import RunReport
from heliosearch_pipeline.application.ingest.select_videos import Selection
from heliosearch_pipeline.application.load.load_keyframes import LoadReport


class UsageError(ValueError):
    """Bad command-line input (exit code 2)."""


@dataclass(frozen=True)
class CliArgs:
    command: str
    manifests: dict[str, Path]
    videos_roots: dict[str, Path]
    groups: set[str] | None
    video_ids: set[str] | None
    limit: int | None
    out: Path | None
    stages: tuple[str, ...]
    pipeline_version: str
    verify_checksum: bool
    force: bool
    shot_detector: str
    device: str
    keyframe_max_side: int
    beit3_dir: Path | None
    log_level: str
    artifacts: Path | None = None
    log: Path | None = None
    out_json: Path | None = None
    out_md: Path | None = None
    corpus_hours: float = 324.82
    collection: str = "keyframes"
    timeout_s: float = 30.0


def _pairs(values: Sequence[str], flag: str) -> dict[str, Path]:
    pairs: dict[str, Path] = {}
    for value in values:
        name, sep, raw = value.partition("=")
        if not sep or not name or not raw:
            raise UsageError(f"{flag} must be name=path, got {value!r}")
        pairs[name] = Path(raw)
    return pairs


def parse_args(argv: Sequence[str] | None = None) -> CliArgs:
    parser = argparse.ArgumentParser(
        prog="heliosearch-pipeline",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("select", "run"):
        p = sub.add_parser(name)
        p.add_argument(
            "--manifest",
            action="append",
            default=[],
            required=True,
            help="dataset=path, repeatable",
        )
        p.add_argument(
            "--group", action="append", default=[], help="collection_group, e.g. K01; repeatable"
        )
        p.add_argument("--video", action="append", default=[], help="video_id; repeatable")
        p.add_argument("--limit", type=int)
        p.add_argument("--log-level", default="INFO")
        if name == "run":
            p.add_argument(
                "--videos-root", action="append", default=[], help="dataset=dir, repeatable"
            )
            p.add_argument("--out", type=Path, required=True, help="artifact root directory")
            p.add_argument("--stages", default="source_check", help="comma-separated stage names")
            p.add_argument("--pipeline-version", default="1")
            p.add_argument("--verify-checksum", action="store_true")
            p.add_argument(
                "--shot-detector", choices=["transnetv2", "histogram"], default="transnetv2"
            )
            p.add_argument("--device", default="cpu", help="torch device for models, e.g. cuda")
            p.add_argument("--keyframe-max-side", type=int, default=640)
            p.add_argument("--beit3-dir", type=Path, help="BEiT-3 checkpoint + beit3.spm")
            p.add_argument(
                "--force", action="store_true", help="rebuild artifacts that already exist"
            )
    s = sub.add_parser("summarize", help="measurements of a finished run")
    s.add_argument("--artifacts", type=Path, required=True)
    s.add_argument("--log", type=Path, required=True, help="JSON log (stderr) of the run")
    s.add_argument("--out-json", type=Path, required=True)
    s.add_argument("--out-md", type=Path, required=True)
    s.add_argument("--corpus-hours", type=float, default=324.82)
    s.add_argument("--pipeline-version", default="1")
    s.add_argument("--log-level", default="INFO")
    ld = sub.add_parser("load", help="upsert keyframe artifacts into Zilliz (P2a.4)")
    ld.add_argument("--artifacts", type=Path, required=True)
    ld.add_argument("--group", action="append", default=[], help="collection_group; repeatable")
    ld.add_argument("--video", action="append", default=[], help="video_id; repeatable")
    ld.add_argument("--collection", default="keyframes")
    ld.add_argument("--pipeline-version", default="1")
    ld.add_argument("--timeout", type=float, default=30.0, help="seconds per Zilliz call")
    ld.add_argument("--log-level", default="INFO")
    ns = parser.parse_args(argv)
    manifests = _pairs(getattr(ns, "manifest", []), "--manifest")
    roots = _pairs(getattr(ns, "videos_root", []), "--videos-root")
    if ns.command == "run":
        missing = sorted(set(manifests) - set(roots))
        if missing:
            raise UsageError(f"--videos-root missing for dataset(s) {missing}")
    return CliArgs(
        command=ns.command,
        manifests=manifests,
        videos_roots=roots,
        groups=set(getattr(ns, "group", [])) or None,
        video_ids=set(getattr(ns, "video", [])) or None,
        limit=getattr(ns, "limit", None),
        out=getattr(ns, "out", None),
        stages=tuple(s.strip() for s in getattr(ns, "stages", "").split(",") if s.strip()),
        pipeline_version=getattr(ns, "pipeline_version", "1"),
        verify_checksum=getattr(ns, "verify_checksum", False),
        force=getattr(ns, "force", False),
        shot_detector=getattr(ns, "shot_detector", "transnetv2"),
        device=getattr(ns, "device", "cpu"),
        keyframe_max_side=getattr(ns, "keyframe_max_side", 640),
        beit3_dir=getattr(ns, "beit3_dir", None),
        log_level=ns.log_level,
        artifacts=getattr(ns, "artifacts", None),
        log=getattr(ns, "log", None),
        out_json=getattr(ns, "out_json", None),
        out_md=getattr(ns, "out_md", None),
        corpus_hours=getattr(ns, "corpus_hours", 324.82),
        collection=getattr(ns, "collection", "keyframes"),
        timeout_s=getattr(ns, "timeout", 30.0),
    )


def selection_json(selection: Selection) -> str:
    return json.dumps(
        {
            "videos": [v.video_id for v in selection.videos],
            "skipped": [{"key": s.key, "reason": s.reason} for s in selection.skipped],
        },
        ensure_ascii=False,
        indent=2,
    )


def report_json(selection: Selection, report: RunReport) -> str:
    data: dict[str, Any] = {
        "selected": len(selection.videos),
        "succeeded": list(report.succeeded),
        "already_done": list(report.already_done),
        "failed": [
            {
                "video_id": f.video_id,
                "stage": f.stage,
                "error_type": f.error_type,
                "detail": f.detail,
            }
            for f in report.failed
        ],
        "skipped": [{"key": s.key, "reason": s.reason} for s in selection.skipped],
    }
    return json.dumps(data, ensure_ascii=False, indent=2)


def load_report_json(collection: str, report: LoadReport) -> str:
    return json.dumps(
        {
            "collection": collection,
            "created": report.created,
            "dimension": report.dimension,
            "videos": len(report.loaded),
            "keyframes": report.keyframes,
            "deleted": report.deleted,
            "failed": [{"video_id": f.video_id, "error_type": f.error_type} for f in report.failed],
        },
        indent=2,
    )
