"""P2a.2 / P2a.3: image_vecs.npy aligned with keyframes.parquet (spec 3.5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from heliosearch_pipeline.application.ingest.select_videos import VideoSource
from heliosearch_pipeline.application.stages import StageError, VideoContext
from heliosearch_pipeline.infrastructure.detection.histogram_shot_detector import (
    HistogramShotDetector,
)
from heliosearch_pipeline.infrastructure.stages.embedding import ImageEmbeddingStage
from heliosearch_pipeline.infrastructure.stages.keyframes import KeyframeStage
from heliosearch_pipeline.infrastructure.storage.artifact_store import LocalArtifactStore


class MeanColourEmbedder:
    """Deterministic fake: the normalised mean RGB of the image, padded to 4 dims."""

    dimension = 4

    def __init__(self) -> None:
        self.batches: list[int] = []

    def encode_images(self, images: Any) -> np.ndarray[Any, Any]:
        self.batches.append(len(images))
        rows = []
        for img in images:
            mean = np.asarray(img.convert("RGB"), dtype=np.float64).reshape(-1, 3).mean(axis=0)
            v = np.append(mean, 1.0)
            rows.append(v / np.linalg.norm(v))
        return np.asarray(rows, dtype=np.float32)


def keyframe_ctx(tmp_path: Path, clip_writer: Any) -> VideoContext:
    clip = clip_writer(tmp_path / "c.mp4", [("red", 25), ("blue", 25)])
    store = LocalArtifactStore(tmp_path / "artifacts")
    source = VideoSource("p1", "K01_V001", "c.mp4", clip.stat().st_size, None, None, "25/1")
    ctx = VideoContext(source, str(clip), store.open_workspace("K01_V001", "1"))
    KeyframeStage(HistogramShotDetector(), max_side=96).run(ctx)
    return ctx


def test_writes_float16_vectors_in_keyframe_order(tmp_path: Path, clip_writer: Any) -> None:
    ctx = keyframe_ctx(tmp_path, clip_writer)
    embedder = MeanColourEmbedder()

    ImageEmbeddingStage(embedder, batch_size=1).run(ctx)

    root = Path(ctx.workspace.path_for("image_vecs.npy")).parent
    vecs = np.load(root / "image_vecs.npy")
    keyframes = pq.read_table(root / "keyframes.parquet").to_pylist()
    assert vecs.dtype == np.float16
    assert vecs.shape == (len(keyframes), 4)
    assert embedder.batches == [1] * len(keyframes)
    assert vecs[0][0] > vecs[0][2]  # first keyframe is red
    assert vecs[-1][2] > vecs[-1][0]  # last keyframe is blue
    assert ctx.outputs["image_embedding"] == {
        "dimension": 4,
        "count": len(keyframes),
        "dtype": "float16",
    }


def test_requires_the_keyframes_stage_first(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "a")
    source = VideoSource("p1", "K01_V001", "x.mp4", 1, None, None, "25/1")
    ctx = VideoContext(source, "x.mp4", store.open_workspace("K01_V001", "1"))

    with pytest.raises(StageError, match="keyframes"):
        ImageEmbeddingStage(MeanColourEmbedder()).run(ctx)


def test_wrong_embedding_width_is_an_error(tmp_path: Path, clip_writer: Any) -> None:
    ctx = keyframe_ctx(tmp_path, clip_writer)
    embedder = MeanColourEmbedder()
    embedder.dimension = 768

    with pytest.raises(StageError, match="DimensionMismatch"):
        ImageEmbeddingStage(embedder).run(ctx)
