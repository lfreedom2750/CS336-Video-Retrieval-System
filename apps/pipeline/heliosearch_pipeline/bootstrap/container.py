"""Composition root of the pipeline: the only place that builds real adapters (spec 5.3)."""

from __future__ import annotations

import os
from collections.abc import Callable

from heliosearch_pipeline.application.ports import ImageEmbedder, KeyframeIndexWriter, ShotDetector
from heliosearch_pipeline.application.stages import Stage
from heliosearch_pipeline.infrastructure.detection.histogram_shot_detector import (
    HistogramShotDetector,
)
from heliosearch_pipeline.infrastructure.stages.embedding import ImageEmbeddingStage
from heliosearch_pipeline.infrastructure.stages.keyframes import KeyframeStage
from heliosearch_pipeline.infrastructure.stages.source_check import SourceCheckStage
from heliosearch_pipeline.presentation.cli import CliArgs, UsageError

StageFactory = Callable[[CliArgs], Stage]
LOADER_ENV = ("HELIO_ZILLIZ_URI", "HELIO_ZILLIZ_LOADER_TOKEN")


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


def check_loader_env() -> None:
    missing = [name for name in LOADER_ENV if not os.environ.get(name)]
    if missing:
        raise UsageError(f"load needs the environment variables {missing}")


def build_keyframe_writer(args: CliArgs) -> KeyframeIndexWriter:
    """Zilliz writer with the loader user (write rights; never the read-only serving user)."""
    check_loader_env()
    from pymilvus import MilvusClient

    from heliosearch_pipeline.infrastructure.zilliz.keyframe_loader import ZillizKeyframeWriter

    client = MilvusClient(
        uri=os.environ["HELIO_ZILLIZ_URI"],
        token=os.environ["HELIO_ZILLIZ_LOADER_TOKEN"],
        timeout=args.timeout_s,
    )
    return ZillizKeyframeWriter(client, args.collection, args.timeout_s)
