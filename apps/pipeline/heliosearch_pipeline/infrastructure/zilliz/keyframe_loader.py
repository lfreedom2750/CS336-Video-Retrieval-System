"""Loads keyframe artifacts into the Zilliz `keyframes` collection (P2a.4; ADR-002, spec 3.4).

Schema (ADR-002): `keyframe_id` (primary key), `video_id`, `shot_id`, `collection_group`
(partition key), `timestamp_ms`, `objects` (ARRAY<VARCHAR>), `object_counts` (JSON, nullable),
`shot_type` (nullable), `image_key`, `image_vec` (FLOAT16_VECTOR). HNSW + inner product: the
vectors are L2-normalised, so IP equals cosine.

Idempotent per video (S14): rows are upserted by `keyframe_id`, then rows of that video that the
artifact no longer has are deleted. Loading the same artifact twice leaves the same rows.
The client is a pymilvus `MilvusClient` (or a fake in tests); it needs a user with write rights,
never the read-only serving user.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from heliosearch_core.domain.ids import collection_group

log = logging.getLogger(__name__)

MAX_ID = 64
MAX_OBJECTS = 64
BATCH = 500
HNSW = {"M": 16, "efConstruction": 200}


class MilvusClientLike(Protocol):
    def has_collection(self, collection_name: str, timeout: float | None = None) -> bool: ...
    def describe_collection(
        self, collection_name: str, timeout: float | None = None
    ) -> dict[str, Any]: ...
    def create_collection(self, collection_name: str, **kwargs: Any) -> None: ...
    def load_collection(self, collection_name: str, timeout: float | None = None) -> None: ...
    def upsert(
        self, collection_name: str, data: list[dict[str, Any]], timeout: float | None = None
    ) -> Any: ...
    def query(self, collection_name: str, **kwargs: Any) -> list[dict[str, Any]]: ...
    def delete(self, collection_name: str, **kwargs: Any) -> Any: ...


class SchemaMismatchError(RuntimeError):
    """The existing collection does not have the expected vector dimension."""


def _vector_dim(description: dict[str, Any]) -> int | None:
    for f in description.get("fields", []):
        if f.get("name") == "image_vec":
            dim = (f.get("params") or {}).get("dim")
            return int(dim) if dim is not None else None
    return None


def ensure_collection(
    client: MilvusClientLike, name: str, dim: int, timeout_s: float = 30.0
) -> bool:
    """Creates the collection with its index when missing; returns True when it was created."""
    if client.has_collection(name, timeout=timeout_s):
        found = _vector_dim(client.describe_collection(name, timeout=timeout_s))
        if found != dim:
            raise SchemaMismatchError(f"collection {name} has image_vec dim {found}, need {dim}")
        client.load_collection(name, timeout=timeout_s)
        return False

    from pymilvus import DataType, MilvusClient

    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("keyframe_id", DataType.VARCHAR, is_primary=True, max_length=MAX_ID)
    schema.add_field("video_id", DataType.VARCHAR, max_length=16)
    schema.add_field("shot_id", DataType.VARCHAR, max_length=MAX_ID)
    schema.add_field("collection_group", DataType.VARCHAR, max_length=8, is_partition_key=True)
    schema.add_field("timestamp_ms", DataType.INT64)
    schema.add_field(
        "objects",
        DataType.ARRAY,
        element_type=DataType.VARCHAR,
        max_capacity=MAX_OBJECTS,
        max_length=MAX_ID,
    )
    schema.add_field("object_counts", DataType.JSON, nullable=True)
    schema.add_field("shot_type", DataType.VARCHAR, max_length=32, nullable=True)
    schema.add_field("image_key", DataType.VARCHAR, max_length=256)
    schema.add_field("image_vec", DataType.FLOAT16_VECTOR, dim=dim)

    index = MilvusClient.prepare_index_params()
    index.add_index(field_name="image_vec", index_type="HNSW", metric_type="IP", params=HNSW)
    index.add_index(field_name="video_id", index_type="INVERTED")
    client.create_collection(name, schema=schema, index_params=index, timeout=timeout_s)
    client.load_collection(name, timeout=timeout_s)
    log.info("zilliz.collection_created", extra={"collection": name, "dim": dim})
    return True


@dataclass(frozen=True)
class VideoRows:
    video_id: str
    rows: list[dict[str, Any]]

    @property
    def ids(self) -> set[str]:
        return {r["keyframe_id"] for r in self.rows}


def read_video_rows(final_dir: Path) -> VideoRows:
    """Rows of one video from `<artifacts>/<video_id>/v<version>/` (spec 3.5)."""
    video_id = final_dir.parent.name
    keyframes = pq.read_table(final_dir / "keyframes.parquet").to_pylist()
    vecs = np.load(final_dir / "image_vecs.npy").astype(np.float16)
    if vecs.ndim != 2 or len(vecs) != len(keyframes):
        raise ValueError(f"{video_id}: {len(keyframes)} keyframes but vectors {vecs.shape}")
    shot_types: dict[str, str | None] = {}
    shots_file = final_dir / "shots.parquet"
    if shots_file.exists():
        for s in pq.read_table(shots_file, columns=["shot_id", "shot_type"]).to_pylist():
            shot_types[s["shot_id"]] = s["shot_type"]
    group = collection_group(video_id)
    rows = []
    for k, vec in zip(keyframes, vecs, strict=True):
        counts = k.get("object_counts")
        rows.append(
            {
                "keyframe_id": k["keyframe_id"],
                "video_id": video_id,
                "shot_id": k["shot_id"],
                "collection_group": group,
                "timestamp_ms": int(k["timestamp_ms"]),
                "objects": list(k.get("objects") or [])[:MAX_OBJECTS],
                "object_counts": json.loads(counts) if counts else None,
                "shot_type": shot_types.get(k["shot_id"]),
                "image_key": k["image_key"],
                "image_vec": vec,
            }
        )
    return VideoRows(video_id, rows)


def _batches(rows: Sequence[dict[str, Any]], size: int) -> Iterator[list[dict[str, Any]]]:
    for start in range(0, len(rows), size):
        yield list(rows[start : start + size])


@dataclass(frozen=True)
class LoadResult:
    video_id: str
    upserted: int
    deleted: int


def load_video(
    client: MilvusClientLike, name: str, video: VideoRows, timeout_s: float = 30.0
) -> LoadResult:
    for batch in _batches(video.rows, BATCH):
        client.upsert(name, data=batch, timeout=timeout_s)
    existing = client.query(
        name,
        filter=f"video_id == {json.dumps(video.video_id)}",
        output_fields=["keyframe_id"],
        timeout=timeout_s,
    )
    stale = sorted({r["keyframe_id"] for r in existing} - video.ids)
    for start in range(0, len(stale), BATCH):
        client.delete(name, ids=stale[start : start + BATCH], timeout=timeout_s)
    log.info(
        "zilliz.video_loaded",
        extra={"video_id": video.video_id, "upserted": len(video.rows), "deleted": len(stale)},
    )
    return LoadResult(video.video_id, len(video.rows), len(stale))


def artifact_dirs(root: Path, version: str, groups: set[str] | None = None) -> list[Path]:
    dirs = sorted(p.parent for p in root.glob(f"*/v{version}/keyframes.parquet"))
    if groups:
        dirs = [d for d in dirs if collection_group(d.parent.name) in groups]
    return [d for d in dirs if (d / "image_vecs.npy").exists()]


class ZillizKeyframeWriter:
    """KeyframeIndexWriter over a pymilvus client (or a fake in tests)."""

    def __init__(self, client: MilvusClientLike, collection: str, timeout_s: float = 30.0) -> None:
        self.client = client
        self.collection = collection
        self.timeout_s = timeout_s
        self._first: tuple[str, VideoRows] | None = None  # read once, reused by load()

    def prepare(self, first_artifact: str) -> tuple[bool, int]:
        video = read_video_rows(Path(first_artifact))
        self._first = (first_artifact, video)
        dim = int(video.rows[0]["image_vec"].shape[0])
        return ensure_collection(self.client, self.collection, dim, self.timeout_s), dim

    def load(self, artifact: str) -> tuple[int, int]:
        if self._first is not None and self._first[0] == artifact:
            video = self._first[1]
        else:
            video = read_video_rows(Path(artifact))
        result = load_video(self.client, self.collection, video, self.timeout_s)
        return result.upserted, result.deleted
