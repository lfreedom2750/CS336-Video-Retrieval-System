"""KeyframeRepository + KeyframeCatalog read straight from pipeline artifacts (spec 3.5).

For development and the offline baseline before the Zilliz loader (P2a.4): every
`<root>/<video_id>/v<version>/keyframes.parquet` + `image_vecs.npy` is loaded into one float32
matrix; search is an exact inner product (vectors are L2-normalised, so it equals cosine).
~361 000 x 768 float32 for the whole corpus is ~1.1 GB, fine for one batch, not for production.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from heliosearch_core.domain.errors import FrameNotFoundError
from heliosearch_core.domain.search import KeyframeHit, KeyframeRef, SearchFilters
from heliosearch_core.ports import Vector


class ArtifactKeyframeRepository:
    def __init__(self, root: Path | str, version: str = "1") -> None:
        self.root = Path(root)
        refs: list[KeyframeRef] = []
        images: list[Path] = []
        matrices: list[np.ndarray[Any, Any]] = []
        for parquet in sorted(self.root.glob(f"*/v{version}/keyframes.parquet")):
            final = parquet.parent
            rows = pq.read_table(parquet, columns=["keyframe_id", "image_key"]).to_pylist()
            vecs = np.load(final / "image_vecs.npy").astype(np.float32)
            if vecs.ndim != 2 or len(vecs) != len(rows):
                raise ValueError(
                    f"{final.parent.name}: {len(rows)} keyframes but vectors {vecs.shape}"
                )
            refs += [KeyframeRef.parse(r["keyframe_id"]) for r in rows]
            images += [final / r["image_key"] for r in rows]
            matrices.append(vecs)
        if not refs:
            raise FileNotFoundError(
                f"no artifacts with keyframes in {self.root} (version {version})"
            )
        self._refs = refs
        self._images = dict(zip(refs, images, strict=True))
        self._matrix = np.concatenate(matrices)
        self._groups = np.asarray([r.collection_group for r in refs])
        self._videos = np.asarray([r.video_id for r in refs])
        by_video: dict[str, list[KeyframeRef]] = defaultdict(list)
        for ref in refs:
            by_video[ref.video_id].append(ref)
        self._by_video = {v: sorted(rs) for v, rs in by_video.items()}

    @property
    def count(self) -> int:
        return len(self._refs)

    @property
    def dimension(self) -> int:
        return int(self._matrix.shape[1])

    def search(self, vector: Vector, top_k: int, filters: SearchFilters) -> list[KeyframeHit]:
        query = np.asarray(vector, dtype=np.float32)
        if query.shape != (self.dimension,):
            raise ValueError(f"query dimension {query.shape} != index dimension {self.dimension}")
        scores = self._matrix @ query
        mask = np.ones(len(scores), dtype=bool)
        if filters.collection_groups:
            mask &= np.isin(self._groups, list(filters.collection_groups))
        if filters.video_ids:
            mask &= np.isin(self._videos, list(filters.video_ids))
        candidates = np.flatnonzero(mask)
        if len(candidates) == 0:
            return []
        k = min(top_k, len(candidates))
        top = candidates[np.argpartition(-scores[candidates], k - 1)[:k]]
        ordered = sorted(top, key=lambda i: (-scores[i], self._refs[i]))
        return [KeyframeHit(self._refs[i], float(scores[i])) for i in ordered]

    def list_keyframes(self, video_id: str) -> Sequence[KeyframeRef]:
        if video_id not in self._by_video:
            raise FrameNotFoundError(f"video {video_id} has no keyframes")
        return list(self._by_video[video_id])

    def image_path(self, ref: KeyframeRef) -> Path:
        if ref not in self._images:
            raise FrameNotFoundError(f"keyframe {ref.keyframe_id} not found")
        return self._images[ref]

    def image_file(self, ref: KeyframeRef) -> str:
        return str(self.image_path(ref))
