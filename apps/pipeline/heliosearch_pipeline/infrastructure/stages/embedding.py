"""Stage `image_embedding`: one float16 vector per keyframe, rows in keyframes.parquet order
(spec 3.5 `image_vecs.npy`; spec 8.8 step 3). Runs after the `keyframes` stage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from PIL import Image

from heliosearch_pipeline.application.ports import ImageEmbedder
from heliosearch_pipeline.application.stages import StageError, VideoContext

STAGE = "image_embedding"


class ImageEmbeddingStage:
    name = STAGE
    version = "1"

    def __init__(self, embedder: ImageEmbedder, batch_size: int = 32) -> None:
        self.embedder = embedder
        self.batch_size = batch_size

    def run(self, ctx: VideoContext) -> None:
        table_path = Path(ctx.workspace.path_for("keyframes.parquet"))
        if not table_path.is_file():
            raise StageError(STAGE, "MissingInput", "run the keyframes stage first")
        root = table_path.parent
        rows = pq.read_table(table_path, columns=["keyframe_id", "image_key"]).to_pylist()
        chunks = []
        for start in range(0, len(rows), self.batch_size):
            images = []
            for row in rows[start : start + self.batch_size]:
                with Image.open(root / row["image_key"]) as img:
                    images.append(img.convert("RGB"))
            chunks.append(np.asarray(self.embedder.encode_images(images), dtype=np.float32))
        vectors = np.concatenate(chunks) if chunks else np.zeros((0, self.embedder.dimension))
        if vectors.shape != (len(rows), self.embedder.dimension):
            raise StageError(
                STAGE,
                "DimensionMismatch",
                f"got {vectors.shape}, expected ({len(rows)}, {self.embedder.dimension})",
            )
        np.save(ctx.workspace.path_for("image_vecs.npy"), vectors.astype(np.float16))
        ctx.outputs[STAGE] = {
            "dimension": self.embedder.dimension,
            "count": len(rows),
            "dtype": "float16",
        }
