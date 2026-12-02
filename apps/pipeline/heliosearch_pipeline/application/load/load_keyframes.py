"""LoadKeyframes: publish finished artifacts to the keyframe index (P2a.4; spec 3.4, S14).

One video that fails to load is reported by error type and the batch goes on (same policy as
IngestBatch); the caller turns any failure into exit code 1.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from heliosearch_pipeline.application.ports import KeyframeIndexWriter

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedVideo:
    video_id: str
    upserted: int
    deleted: int


@dataclass(frozen=True)
class FailedLoad:
    video_id: str
    error_type: str


@dataclass(frozen=True)
class LoadReport:
    created: bool
    dimension: int
    loaded: tuple[LoadedVideo, ...]
    failed: tuple[FailedLoad, ...]

    @property
    def keyframes(self) -> int:
        return sum(v.upserted for v in self.loaded)

    @property
    def deleted(self) -> int:
        return sum(v.deleted for v in self.loaded)


class LoadKeyframes:
    def __init__(self, writer: KeyframeIndexWriter) -> None:
        self.writer = writer

    def execute(self, artifacts: Sequence[tuple[str, str]]) -> LoadReport:
        """`artifacts`: (video_id, artifact directory) pairs, in load order."""
        if not artifacts:
            raise ValueError("no artifacts to load")
        created, dimension = self.writer.prepare(artifacts[0][1])
        loaded: list[LoadedVideo] = []
        failed: list[FailedLoad] = []
        for video_id, path in artifacts:
            try:
                upserted, deleted = self.writer.load(path)
            except Exception as exc:  # noqa: BLE001 - one bad video must not stop the batch; reported
                log.warning(
                    "load.video_failed",
                    extra={"video_id": video_id, "error_type": type(exc).__name__},
                )
                failed.append(FailedLoad(video_id, type(exc).__name__))
                continue
            loaded.append(LoadedVideo(video_id, upserted, deleted))
        return LoadReport(created, dimension, tuple(loaded), tuple(failed))
