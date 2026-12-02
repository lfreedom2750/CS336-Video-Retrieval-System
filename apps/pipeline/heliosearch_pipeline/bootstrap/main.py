"""Pipeline entrypoint: parses the CLI, runs the command with adapters from the container."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence

from heliosearch_core.domain.errors import DomainError
from heliosearch_pipeline.application.ingest.ingest_batch import IngestBatch
from heliosearch_pipeline.application.ingest.select_videos import VideoSource, select_videos
from heliosearch_pipeline.application.load.load_keyframes import LoadKeyframes
from heliosearch_pipeline.bootstrap.container import (
    build_keyframe_writer,
    build_stages,
    check_loader_env,
)
from heliosearch_pipeline.infrastructure.logging import configure_logging
from heliosearch_pipeline.infrastructure.manifests import ManifestError, read_manifest
from heliosearch_pipeline.infrastructure.reporting.run_summary import render_markdown, summarize_run
from heliosearch_pipeline.infrastructure.storage.artifact_store import LocalArtifactStore
from heliosearch_pipeline.presentation.cli import (
    CliArgs,
    UsageError,
    load_report_json,
    parse_args,
    report_json,
    selection_json,
)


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


def _load(args: CliArgs) -> int:
    """P2a.4: upsert every finished artifact of the selection into the Zilliz collection."""
    from heliosearch_pipeline.infrastructure.zilliz.keyframe_loader import artifact_dirs

    if args.artifacts is None:
        raise UsageError("load needs --artifacts")
    check_loader_env()
    dirs = artifact_dirs(args.artifacts, args.pipeline_version, args.groups)
    if args.video_ids:
        dirs = [d for d in dirs if d.parent.name in args.video_ids]
    if not dirs:
        raise UsageError(f"no finished artifacts under {args.artifacts}")
    report = LoadKeyframes(build_keyframe_writer(args)).execute(
        [(d.parent.name, str(d)) for d in dirs]
    )
    print(load_report_json(args.collection, report))
    return 1 if report.failed else 0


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
