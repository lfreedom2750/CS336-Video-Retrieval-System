"""Composition root of the pipeline: builds stages and adapters, runs the CLI command (spec 5.3)."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence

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
    from heliosearch_models.shots import TransNetV2ShotDetector  # torch: import only when used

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


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        configure_logging(args.log_level)
        if args.command == "summarize":
            return _summarize(args)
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
