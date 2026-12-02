"""P2a.4: idempotent loading of keyframe artifacts into the Zilliz `keyframes` collection (S14)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from heliosearch_pipeline.infrastructure.stages.keyframes import KEYFRAMES_SCHEMA, SHOTS_SCHEMA
from heliosearch_pipeline.infrastructure.zilliz.keyframe_loader import (
    SchemaMismatchError,
    ZillizKeyframeWriter,
    artifact_dirs,
    ensure_collection,
    load_video,
    read_video_rows,
)


class FakeClient:
    """In-memory stand-in for MilvusClient: a dict of rows keyed by primary key."""

    def __init__(self, dim: int | None = None) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.dim = dim
        self.calls: list[str] = []

    def has_collection(self, collection_name: str, timeout: float | None = None) -> bool:
        return self.dim is not None

    def describe_collection(
        self, collection_name: str, timeout: float | None = None
    ) -> dict[str, Any]:
        return {"fields": [{"name": "image_vec", "params": {"dim": self.dim}}]}

    def create_collection(self, collection_name: str, **kwargs: Any) -> None:
        self.calls.append("create")

    def load_collection(self, collection_name: str, timeout: float | None = None) -> None:
        self.calls.append("load")

    def upsert(
        self, collection_name: str, data: list[dict[str, Any]], timeout: float | None = None
    ) -> Any:
        for row in data:
            self.rows[row["keyframe_id"]] = row

    def query(self, collection_name: str, **kwargs: Any) -> list[dict[str, Any]]:
        video = json.loads(kwargs["filter"].split("==", 1)[1])
        return [{"keyframe_id": k} for k, r in self.rows.items() if r["video_id"] == video]

    def delete(self, collection_name: str, **kwargs: Any) -> Any:
        for key in kwargs["ids"]:
            self.rows.pop(key, None)


def write_artifact(root: Path, video_id: str, times: list[int], dim: int = 4) -> Path:
    final = root / video_id / "v1"
    final.mkdir(parents=True)
    shot = f"{video_id}_s0001"
    pq.write_table(
        pa.Table.from_pylist(
            [{"shot_id": shot, "start_ms": 0, "end_ms": 10_000, "shot_type": None}],
            schema=SHOTS_SCHEMA,
        ),
        final / "shots.parquet",
    )
    rows: list[dict[str, Any]] = [
        {
            "keyframe_id": f"{video_id}_{t:09d}",
            "shot_id": shot,
            "timestamp_ms": t,
            "objects": [],
            "object_counts": None,
            "image_key": f"keyframes/{video_id}_{t:09d}.webp",
        }
        for t in times
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=KEYFRAMES_SCHEMA), final / "keyframes.parquet")
    vecs = np.eye(len(times), dim, dtype=np.float32)
    np.save(final / "image_vecs.npy", vecs.astype(np.float16))
    return final


def test_rows_follow_the_adr_002_schema(tmp_path: Path) -> None:
    final = write_artifact(tmp_path, "K01_V001", [0, 4000])

    video = read_video_rows(final)

    assert video.video_id == "K01_V001"
    first = video.rows[0]
    assert first["keyframe_id"] == "K01_V001_000000000"
    assert first["collection_group"] == "K01"
    assert first["shot_id"] == "K01_V001_s0001"
    assert first["timestamp_ms"] == 0
    assert first["objects"] == []
    assert first["object_counts"] is None
    assert first["shot_type"] is None
    assert first["image_vec"].dtype == np.float16
    assert first["image_vec"].shape == (4,)


def test_loading_twice_keeps_the_same_rows(tmp_path: Path) -> None:
    final = write_artifact(tmp_path, "K01_V001", [0, 4000, 8000])
    client = FakeClient(dim=4)

    first = load_video(client, "keyframes", read_video_rows(final))
    snapshot = dict(client.rows)
    second = load_video(client, "keyframes", read_video_rows(final))

    assert (first.upserted, first.deleted) == (3, 0)
    assert (second.upserted, second.deleted) == (3, 0)
    assert client.rows.keys() == snapshot.keys()


def test_reload_removes_keyframes_the_artifact_no_longer_has(tmp_path: Path) -> None:
    client = FakeClient(dim=4)
    load_video(
        client,
        "keyframes",
        read_video_rows(write_artifact(tmp_path / "a", "K01_V001", [0, 4000, 8000])),
    )
    load_video(
        client, "keyframes", read_video_rows(write_artifact(tmp_path / "a", "K01_V002", [0]))
    )

    result = load_video(
        client, "keyframes", read_video_rows(write_artifact(tmp_path / "b", "K01_V001", [0, 5000]))
    )

    assert result.deleted == 2
    assert sorted(client.rows) == [
        "K01_V001_000000000",
        "K01_V001_000005000",
        "K01_V002_000000000",
    ]


def test_mismatched_vectors_are_rejected(tmp_path: Path) -> None:
    final = write_artifact(tmp_path, "K01_V001", [0, 4000])
    np.save(final / "image_vecs.npy", np.zeros((3, 4), dtype=np.float16))

    with pytest.raises(ValueError, match="2 keyframes but vectors"):
        read_video_rows(final)


def test_existing_collection_with_other_dimension_is_an_error() -> None:
    with pytest.raises(SchemaMismatchError):
        ensure_collection(FakeClient(dim=1152), "keyframes", dim=768)


def test_existing_collection_is_loaded_not_recreated() -> None:
    client = FakeClient(dim=768)

    created = ensure_collection(client, "keyframes", dim=768)

    assert created is False
    assert client.calls == ["load"]


def test_artifact_dirs_filters_by_group(tmp_path: Path) -> None:
    write_artifact(tmp_path, "K01_V001", [0])
    write_artifact(tmp_path, "L21_V001", [0])
    (tmp_path / "K02_V001" / "v1").mkdir(parents=True)  # unfinished: no keyframes

    dirs = artifact_dirs(tmp_path, "1", {"K01"})

    assert [d.parent.name for d in dirs] == ["K01_V001"]


def test_writer_creates_the_collection_and_loads_each_video(tmp_path: Path) -> None:
    first = write_artifact(tmp_path, "K01_V001", [0, 4000])
    second = write_artifact(tmp_path, "K01_V002", [0])
    client = FakeClient()
    writer = ZillizKeyframeWriter(client, "keyframes", timeout_s=5.0)

    assert writer.prepare(str(first)) == (True, 4)
    assert writer.load(str(first)) == (2, 0)
    assert writer.load(str(second)) == (1, 0)
    assert "create" in client.calls
    assert sorted(client.rows) == ["K01_V001_000000000", "K01_V001_000004000", "K01_V002_000000000"]
