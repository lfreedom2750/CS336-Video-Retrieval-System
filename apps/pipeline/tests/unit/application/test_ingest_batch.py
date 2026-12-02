"""P2a.3: stages per video; a broken video never stops the batch or leaves output (Q12, S14)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from heliosearch_pipeline.application.ingest.ingest_batch import IngestBatch
from heliosearch_pipeline.application.ingest.select_videos import VideoSource
from heliosearch_pipeline.application.stages import StageError, VideoContext
from heliosearch_pipeline.infrastructure.storage.artifact_store import LocalArtifactStore


def source(video_id: str) -> VideoSource:
    return VideoSource(
        dataset="p1",
        video_id=video_id,
        relative_path=f"Videos_K01/video/{video_id}.mp4",
        size_bytes=10,
        sha256=f"sha-{video_id}",
        duration_ms=60_000,
        r_frame_rate="25/1",
    )


class WriteStage:
    name = "write"
    version = "2"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def run(self, ctx: VideoContext) -> None:
        self.calls.append(ctx.source.video_id)
        ctx.workspace.write_json("write.json", {"video_id": ctx.source.video_id})
        ctx.outputs["written"] = True


class FailOn:
    name = "decode"
    version = "1"

    def __init__(self, video_id: str) -> None:
        self.video_id = video_id

    def run(self, ctx: VideoContext) -> None:
        ctx.workspace.write_json("partial.json", {})
        if ctx.source.video_id == self.video_id:
            raise StageError(self.name, "DecodeError", "cannot decode AV1 frame 12")


class Bug:
    name = "bug"
    version = "1"

    def run(self, ctx: VideoContext) -> None:
        raise KeyError("programming error")


def run(tmp_path: Path, stages: list[object], videos: list[VideoSource], force: bool = False):  # type: ignore[no-untyped-def]
    store = LocalArtifactStore(tmp_path / "artifacts")
    batch = IngestBatch(stages=stages, store=store, pipeline_version="1")  # type: ignore[arg-type]
    return batch.execute(
        videos, resolve_path=lambda v: f"/data/{v.relative_path}", force=force
    ), store


def test_successful_video_is_committed_with_manifest(tmp_path: Path) -> None:
    stage = WriteStage()

    report, _ = run(tmp_path, [stage], [source("K01_V001")])

    assert report.succeeded == ("K01_V001",)
    final = tmp_path / "artifacts" / "K01_V001" / "v1"
    manifest = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["video_id"] == "K01_V001"
    assert manifest["collection_group"] == "K01"
    assert manifest["pipeline_version"] == "1"
    assert manifest["source"] == {
        "dataset": "p1",
        "relative_path": "Videos_K01/video/K01_V001.mp4",
        "sha256": "sha-K01_V001",
        "size_bytes": 10,
        "duration_ms": 60_000,
        "r_frame_rate": "25/1",
    }
    assert manifest["stages"] == [{"name": "write", "version": "2"}]
    assert set(manifest["files"]) == {"write.json"}
    assert len(manifest["files"]["write.json"]) == 64  # sha256
    assert not list((tmp_path / "artifacts").glob(".tmp-*"))


def test_failing_video_is_reported_and_leaves_nothing(tmp_path: Path) -> None:
    report, _ = run(
        tmp_path, [FailOn("K01_V002"), WriteStage()], [source("K01_V001"), source("K01_V002")]
    )

    assert report.succeeded == ("K01_V001",)
    assert [(f.video_id, f.stage, f.error_type) for f in report.failed] == [
        ("K01_V002", "decode", "DecodeError")
    ]
    assert not (tmp_path / "artifacts" / "K01_V002").exists()
    assert not list((tmp_path / "artifacts").glob(".tmp-*"))


def test_rerun_skips_committed_videos_unless_forced(tmp_path: Path) -> None:
    stage = WriteStage()
    run(tmp_path, [stage], [source("K01_V001")])

    report, _ = run(tmp_path, [stage], [source("K01_V001")])
    forced, _ = run(tmp_path, [stage], [source("K01_V001")], force=True)

    assert report.already_done == ("K01_V001",)
    assert stage.calls == ["K01_V001", "K01_V001"]
    assert forced.succeeded == ("K01_V001",)
    assert len(list((tmp_path / "artifacts" / "K01_V001").iterdir())) == 1


def test_unexpected_errors_are_not_swallowed(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        run(tmp_path, [Bug()], [source("K01_V001")])
    assert not list((tmp_path / "artifacts").glob(".tmp-*"))


def test_stage_names_must_be_unique(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unique"):
        run(tmp_path, [WriteStage(), WriteStage()], [source("K01_V001")])


def test_workspace_rejects_paths_outside_itself(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "a")
    ws = store.open_workspace("K01_V001", "1")
    try:
        with pytest.raises(ValueError, match="inside"):
            ws.path_for("../escape.json")
    finally:
        store.discard(ws)
