"""P2a.3: decode, shot detection, keyframes on synthetic clips (Q5, Q6, Q12; ADR-003)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest
from PIL import Image

from heliosearch_pipeline.application.ingest.select_videos import VideoSource
from heliosearch_pipeline.application.stages import StageError, VideoContext
from heliosearch_pipeline.infrastructure.detection.histogram_shot_detector import (
    HistogramShotDetector,
)
from heliosearch_pipeline.infrastructure.stages.keyframes import (
    KeyframeStage,
    decode_small_frames,
    dhash,
    hamming,
)
from heliosearch_pipeline.infrastructure.storage.artifact_store import LocalArtifactStore


def ctx_for(
    tmp_path: Path, clip: Path, video_id: str = "K01_V001", rate: str = "25/1"
) -> VideoContext:
    store = LocalArtifactStore(tmp_path / "artifacts")
    source = VideoSource("p1", video_id, clip.name, clip.stat().st_size, None, None, rate)
    return VideoContext(source, str(clip), store.open_workspace(video_id, "1"))


def test_decode_small_frames_gives_exact_ms_timestamps(tmp_path: Path, clip_writer: Any) -> None:
    clip = clip_writer(tmp_path / "c.mp4", [("red", 10)], rate=Fraction(30000, 1001))

    frames, times_ms, info = decode_small_frames(clip)

    assert frames.shape == (10, 27, 48, 3)
    assert times_ms[:4] == [0, 33, 67, 100]  # 1001/30 ms per frame, rounded half up (Q6)
    assert info["codec"] == "h264"
    assert info["width"] == 320


def test_histogram_detector_finds_colour_cuts(tmp_path: Path, clip_writer: Any) -> None:
    clip = clip_writer(tmp_path / "c.mp4", [("red", 20), ("blue", 15), ("green", 25)])
    frames, _, _ = decode_small_frames(clip)

    shots = HistogramShotDetector().detect(frames)

    assert shots == [(0, 19), (20, 34), (35, 59)]


@pytest.mark.parametrize("codec", ["libx264", "libsvtav1"])
def test_keyframe_stage_writes_shots_keyframes_and_images(
    tmp_path: Path, codec: str, clip_writer: Any
) -> None:
    clip = clip_writer(tmp_path / f"{codec}.mp4", [("red", 25), ("blue", 150)], codec=codec)
    ctx = ctx_for(tmp_path, clip)

    KeyframeStage(HistogramShotDetector(), max_side=160).run(ctx)

    root = Path(ctx.workspace.path_for("shots.parquet")).parent
    shots = pq.read_table(root / "shots.parquet").to_pylist()
    assert [(s["shot_id"], s["start_ms"], s["end_ms"]) for s in shots] == [
        ("K01_V001_s0001", 0, 1000),
        ("K01_V001_s0002", 1000, 7000),
    ]
    keyframes = pq.read_table(root / "keyframes.parquet").to_pylist()
    # shot 1 (1 s): middle frame only; shot 2 (6 s): middle + three-quarter frame if they differ
    assert [k["shot_id"] for k in keyframes][:1] == ["K01_V001_s0001"]
    assert keyframes[0]["timestamp_ms"] == 480  # frame 12 of 25 at 25 fps
    assert keyframes[0]["keyframe_id"] == "K01_V001_000000480"
    assert keyframes[0]["image_key"] == "keyframes/K01_V001_000000480.webp"
    for k in keyframes:
        image = Image.open(root / k["image_key"])
        assert image.format == "WEBP"
        assert max(image.size) == 160
        assert k["objects"] == []
    assert ctx.outputs["keyframes"] == [k["keyframe_id"] for k in keyframes]
    assert ctx.outputs["decode"]["codec"] == ("av1" if codec == "libsvtav1" else "h264")
    timings = ctx.outputs["decode"]["timings_s"]
    assert set(timings) == {
        "decode_small",
        "detect_shots",
        "decode_keyframes",
        "save_images",
        "write_tables",
    }
    assert all(isinstance(v, float) and v >= 0 for v in timings.values())


def test_near_duplicate_second_keyframe_is_dropped(tmp_path: Path, clip_writer: Any) -> None:
    clip = clip_writer(tmp_path / "c.mp4", [("white", 200)])  # one long, almost static shot
    ctx = ctx_for(tmp_path, clip)

    KeyframeStage(HistogramShotDetector(), max_side=160, second_after_ms=2000).run(ctx)

    root = Path(ctx.workspace.path_for("keyframes.parquet")).parent
    assert len(pq.read_table(root / "keyframes.parquet")) == 1


def test_corrupt_file_raises_stage_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video at all" * 100)

    with pytest.raises(StageError) as exc:
        KeyframeStage(HistogramShotDetector()).run(ctx_for(tmp_path, bad))

    assert exc.value.stage == "keyframes"
    assert exc.value.error_type == "DecodeError"


def test_dhash_distance() -> None:
    a = Image.new("RGB", (64, 64), (0, 0, 0))
    b = a.copy()
    b.paste((255, 255, 255), (32, 0, 64, 64))  # dark -> bright edge in every row

    assert hamming(dhash(a), dhash(a.copy())) == 0
    assert hamming(dhash(a), dhash(b)) > 6
