"""Stage contract (spec 8.8): every step is a Stage with run(ctx), re-runnable on its own."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from heliosearch_pipeline.application.ingest.select_videos import VideoSource
from heliosearch_pipeline.application.ports import Workspace


class StageError(Exception):
    """An expected failure of one video in one stage (corrupt file, decode error, ...).

    The runner records it and moves on to the next video (Q12). Programming errors must not be
    wrapped in StageError: they stop the run.
    """

    def __init__(self, stage: str, error_type: str, detail: str = "") -> None:
        super().__init__(f"{stage}: {error_type}" + (f" ({detail})" if detail else ""))
        self.stage = stage
        self.error_type = error_type
        self.detail = detail


@dataclass
class VideoContext:
    source: VideoSource
    video_path: str  # local path of the source file, read only
    workspace: Workspace
    outputs: dict[str, Any] = field(default_factory=dict)  # values handed to later stages


class Stage(Protocol):
    name: str
    version: str  # bump when the output changes; recorded in the artifact manifest

    def run(self, ctx: VideoContext) -> None: ...


PathResolver = Callable[[VideoSource], str]
