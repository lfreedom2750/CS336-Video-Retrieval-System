"""Local KeyframeRepository / KeyframeCatalog over pipeline artifacts (dev and offline baseline)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from heliosearch_api.application.common.ports import KeyframeCatalog, KeyframeRepository
from heliosearch_api.infrastructure.artifacts.keyframe_repository import ArtifactKeyframeRepository
from heliosearch_core.domain.errors import FrameNotFoundError
from heliosearch_core.domain.search import KeyframeRef, SearchFilters


def write_artifact(root: Path, video_id: str, rows: list[tuple[int, list[float]]]) -> None:
    final = root / video_id / "v1"
    final.mkdir(parents=True)
    table = pa.Table.from_pylist([
        {"keyframe_id": f"{video_id}_{ms:09d}", "shot_id": f"{video_id}_s0001", "timestamp_ms": ms,
         "objects": [], "object_counts": None, "image_key": f"keyframes/{video_id}_{ms:09d}.webp"}
        for ms, _ in rows
    ])  # fmt: skip
    pq.write_table(table, final / "keyframes.parquet")
    vecs = np.asarray([v for _, v in rows], dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    np.save(final / "image_vecs.npy", vecs.astype(np.float16))
    (final / "manifest.json").write_text("{}", encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> ArtifactKeyframeRepository:
    write_artifact(tmp_path, "K01_V001", [(0, [1, 0, 0]), (4000, [0.6, 0.8, 0])])
    write_artifact(tmp_path, "K02_V001", [(500, [0, 0, 1]), (900, [0.9, 0.1, 0])])
    return ArtifactKeyframeRepository(tmp_path)


def test_satisfies_ports(repo: ArtifactKeyframeRepository) -> None:
    assert isinstance(repo, KeyframeRepository)
    assert isinstance(repo, KeyframeCatalog)
    assert repo.count == 4
    assert repo.dimension == 3


def test_search_ranks_by_inner_product(repo: ArtifactKeyframeRepository) -> None:
    hits = repo.search([1.0, 0.0, 0.0], top_k=3, filters=SearchFilters())

    assert [h.ref for h in hits] == [
        KeyframeRef("K01_V001", 0), KeyframeRef("K02_V001", 900), KeyframeRef("K01_V001", 4000),
    ]  # fmt: skip
    assert hits[0].score == pytest.approx(1.0, abs=1e-3)
    assert hits[2].score == pytest.approx(0.6, abs=1e-3)


def test_search_applies_filters_before_top_k(repo: ArtifactKeyframeRepository) -> None:
    hits = repo.search(
        [1.0, 0.0, 0.0], top_k=5, filters=SearchFilters(collection_groups=frozenset({"K02"}))
    )

    assert [h.ref.video_id for h in hits] == ["K02_V001", "K02_V001"]


def test_wrong_dimension_is_rejected(repo: ArtifactKeyframeRepository) -> None:
    with pytest.raises(ValueError, match="dimension"):
        repo.search([1.0, 0.0], top_k=1, filters=SearchFilters())


def test_catalog_lists_keyframes_in_time_order(repo: ArtifactKeyframeRepository) -> None:
    assert repo.list_keyframes("K01_V001") == [
        KeyframeRef("K01_V001", 0),
        KeyframeRef("K01_V001", 4000),
    ]
    assert repo.image_path(KeyframeRef("K01_V001", 4000)).name == "K01_V001_000004000.webp"
    with pytest.raises(FrameNotFoundError):
        repo.list_keyframes("K09_V001")


def test_empty_or_mismatched_artifacts_fail_at_start(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no artifacts"):
        ArtifactKeyframeRepository(tmp_path)
    final = tmp_path / "K01_V001" / "v1"
    write_artifact(tmp_path, "K01_V001", [(0, [1, 0, 0])])
    np.save(final / "image_vecs.npy", np.zeros((2, 3), dtype=np.float16))
    with pytest.raises(ValueError, match="K01_V001"):
        ArtifactKeyframeRepository(tmp_path)
