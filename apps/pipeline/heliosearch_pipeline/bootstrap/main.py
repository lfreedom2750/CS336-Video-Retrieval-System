"""Composition root of the pipeline: builds stages and adapters, runs the CLI command (spec 5.3)."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Sequence
from typing import Any

from heliosearch_core.domain.errors import DomainError
from heliosearch_pipeline.application.ports import ImageEmbedder, ShotDetector
from heliosearch_pipeline.application.runner import IngestBatch
from heliosearch_pipeline.application.selection import VideoSource, select_videos
from heliosearch_pipeline.application.stages import Stage
from heliosearch_pipeline.infrastructure.artifact_store import LocalArtifactStore
from heliosearch_pipeline.infrastructure.logging import configure_logging
from heliosearch_pipeline.infrastructure.manifests import ManifestError, read_manifest
from heliosearch_pipeline.infrastructure.run_summary import render_markdown, summarize_run
from heliosearch_pipeline.infrastructure.shots import HistogramShotDetector
from heliosearch_pipeline.infrastructure.stages.embedding import ImageEmbeddingStage
from heliosearch_pipeline.infrastructure.stages.keyframes import KeyframeStage
from heliosearch_pipeline.infrastructure.stages.source_check import SourceCheckStage
from heliosearch_pipeline.presentation.cli import (
    CliArgs,
    UsageError,
    parse_args,
    report_json,
    selection_json,
)

StageFactory = Callable[[CliArgs], Stage]


def build_shot_detector(args: CliArgs) -> ShotDetector:
    if args.shot_detector == "histogram":
        return HistogramShotDetector()
    from heliosearch_models.transnetv2 import TransNetV2ShotDetector  # torch: import only when used

    return TransNetV2ShotDetector(device=args.device)


def build_image_embedder(args: CliArgs) -> ImageEmbedder:
    if args.beit3_dir is None:
        raise UsageError("stage image_embedding needs --beit3-dir")
    from heliosearch_models.beit3 import Beit3Embedder  # torch: import only when used

    return Beit3Embedder(args.beit3_dir, device=args.device)


STAGES: dict[str, StageFactory] = {
    "source_check": lambda args: SourceCheckStage(verify_checksum=args.verify_checksum),
    "keyframes": lambda args: KeyframeStage(
        build_shot_detector(args), max_side=args.keyframe_max_side
    ),
    "image_embedding": lambda args: ImageEmbeddingStage(build_image_embedder(args)),
}


def build_stages(args: CliArgs) -> list[Stage]:
    unknown = [s for s in args.stages if s not in STAGES]
    if unknown:
        raise UsageError(f"unknown stage(s) {unknown}; known: {sorted(STAGES)}")
    return [STAGES[name](args) for name in args.stages]


def _summarize(args: CliArgs) -> int:
    if not (args.artifacts and args.log and args.out_json and args.out_md):
        raise UsageError("summarize needs --artifacts, --log, --out-json and --out-md")
    summary = summarize_run(args.artifacts, args.log, args.corpus_hours, args.pipeline_version)
    for path in (args.out_json, args.out_md):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(summary), encoding="utf-8")
    print(f"{summary['totals']['videos']} videos summarised -> {args.out_md}", file=sys.stderr)
    return 0


LOADER_ENV = ("HELIO_ZILLIZ_URI", "HELIO_ZILLIZ_LOADER_TOKEN")


def _load(args: CliArgs) -> int:
    """P2a.4: upsert every finished artifact of the selection into the Zilliz collection."""
    from heliosearch_pipeline.infrastructure.zilliz_loader import (
        artifact_dirs,
        ensure_collection,
        load_video,
        read_video_rows,
    )

    if args.artifacts is None:
        raise UsageError("load needs --artifacts")
    missing = [name for name in LOADER_ENV if not os.environ.get(name)]
    if missing:
        raise UsageError(f"load needs the environment variables {missing}")
    dirs = artifact_dirs(args.artifacts, args.pipeline_version, args.groups)
    if args.video_ids:
        dirs = [d for d in dirs if d.parent.name in args.video_ids]
    if not dirs:
        raise UsageError(f"no finished artifacts under {args.artifacts}")

    from pymilvus import MilvusClient

    client = MilvusClient(
        uri=os.environ["HELIO_ZILLIZ_URI"],
        token=os.environ["HELIO_ZILLIZ_LOADER_TOKEN"],
        timeout=args.timeout_s,
    )
    first = read_video_rows(dirs[0])
    dim = int(first.rows[0]["image_vec"].shape[0])
    created = ensure_collection(client, args.collection, dim, args.timeout_s)
    loaded: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    for final in dirs:
        try:
            video = first if final == dirs[0] else read_video_rows(final)
            result = load_video(client, args.collection, video, args.timeout_s)
            loaded.append({"video_id": result.video_id, "upserted": result.upserted,
                           "deleted": result.deleted})  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - one bad video must not stop the batch; reported
            failed.append({"video_id": final.parent.name, "error_type": type(exc).__name__})
    report = {
        "collection": args.collection,
        "created": created,
        "dimension": dim,
        "videos": len(loaded),
        "keyframes": sum(v["upserted"] for v in loaded),
        "deleted": sum(v["deleted"] for v in loaded),
        "failed": failed,
    }
    print(json.dumps(report, indent=2))
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        configure_logging(args.log_level)
        if args.command == "summarize":
            return _summarize(args)
        if args.command == "load":
            return _load(args)
        manifests = {name: read_manifest(path) for name, path in args.manifests.items()}
        selection = select_videos(manifests, args.groups, args.video_ids, args.limit)
        if args.command == "select":
            print(selection_json(selection))
            return 0
        stages = build_stages(args)
    except (UsageError, ManifestError, DomainError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.out is None:  # argparse requires --out for `run`; keeps the type checker honest
        print("error: --out is required", file=sys.stderr)
        return 2
    roots = args.videos_roots

    def resolve(video: VideoSource) -> str:
        return str(roots[video.dataset] / video.relative_path)

    batch = IngestBatch(stages, LocalArtifactStore(args.out), args.pipeline_version)
    report = batch.execute(selection.videos, resolve, force=args.force)
    print(report_json(selection, report))
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
