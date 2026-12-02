"""IngestBatch: run the stages on each selected video (spec 8.8; Q12; S14)."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from heliosearch_pipeline.application.ingest.select_videos import VideoSource
from heliosearch_pipeline.application.ports import ArtifactStore
from heliosearch_pipeline.application.stages import PathResolver, Stage, StageError, VideoContext

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FailedVideo:
    video_id: str
    stage: str
    error_type: str
    detail: str


@dataclass(frozen=True)
class RunReport:
    succeeded: tuple[str, ...]
    already_done: tuple[str, ...]
    failed: tuple[FailedVideo, ...]


class IngestBatch:
    def __init__(
        self, stages: Sequence[Stage], store: ArtifactStore, pipeline_version: str
    ) -> None:
        names = [s.name for s in stages]
        if len(set(names)) != len(names):
            raise ValueError(f"stage names must be unique, got {names}")
        self.stages = list(stages)
        self.store = store
        self.pipeline_version = pipeline_version

    def _manifest(self, video: VideoSource) -> dict[str, Any]:
        return {
            "video_id": video.video_id,
            "collection_group": video.collection_group,
            "pipeline_version": self.pipeline_version,
            "source": {
                "dataset": video.dataset,
                "relative_path": video.relative_path,
                "sha256": video.sha256,
                "size_bytes": video.size_bytes,
                "duration_ms": video.duration_ms,
                "r_frame_rate": video.r_frame_rate,
            },
            "stages": [{"name": s.name, "version": s.version} for s in self.stages],
        }

    def execute(
        self, videos: Sequence[VideoSource], resolve_path: PathResolver, force: bool = False
    ) -> RunReport:
        succeeded: list[str] = []
        already_done: list[str] = []
        failed: list[FailedVideo] = []
        for video in videos:
            if not force and self.store.exists(video.video_id, self.pipeline_version):
                already_done.append(video.video_id)
                continue
            workspace = self.store.open_workspace(video.video_id, self.pipeline_version)
            ctx = VideoContext(video, resolve_path(video), workspace)
            started = time.monotonic()
            try:
                for stage in self.stages:
                    stage_start = time.monotonic()
                    stage.run(ctx)
                    log.info(
                        "pipeline.stage.done",
                        extra={"video_id": video.video_id, "stage": stage.name,
                               "duration_ms": round((time.monotonic() - stage_start) * 1000)},
                    )  # fmt: skip
                self.store.commit(workspace, self._manifest(video), replace=force)
            except StageError as exc:
                self.store.discard(workspace)
                failed.append(FailedVideo(video.video_id, exc.stage, exc.error_type, exc.detail))
                log.warning(
                    "pipeline.video.failed",
                    extra={
                        "video_id": video.video_id,
                        "stage": exc.stage,
                        "error_type": exc.error_type,
                    },
                )
                continue
            except BaseException:
                self.store.discard(workspace)
                raise
            succeeded.append(video.video_id)
            log.info(
                "pipeline.video.done",
                extra={"video_id": video.video_id,
                       "duration_ms": round((time.monotonic() - started) * 1000)},
            )  # fmt: skip
        return RunReport(tuple(succeeded), tuple(already_done), tuple(failed))
