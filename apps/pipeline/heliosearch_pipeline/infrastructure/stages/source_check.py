"""Stage `source_check`: the source file is present and matches the manifest (P1.1b)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from heliosearch_pipeline.application.stages import StageError, VideoContext


class SourceCheckStage:
    name = "source_check"
    version = "1"

    def __init__(self, verify_checksum: bool = False) -> None:
        self.verify_checksum = verify_checksum

    def run(self, ctx: VideoContext) -> None:
        path = Path(ctx.video_path)
        if not path.is_file():
            raise StageError(self.name, "MissingFile", ctx.source.relative_path)
        size = path.stat().st_size
        if size != ctx.source.size_bytes:
            raise StageError(
                self.name,
                "SizeMismatch",
                f"manifest {ctx.source.size_bytes} bytes, file {size} bytes",
            )
        if self.verify_checksum:
            digest = hashlib.sha256()
            with path.open("rb") as fh:
                while chunk := fh.read(8 << 20):
                    digest.update(chunk)
            if ctx.source.sha256 and digest.hexdigest() != ctx.source.sha256:
                raise StageError(self.name, "ChecksumMismatch", ctx.source.relative_path)
        ctx.workspace.write_json(
            "source_check.json", {"size_bytes": size, "checksum_verified": self.verify_checksum}
        )
