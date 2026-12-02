"""Which videos a run processes, from the P1.1b manifests (Q2 copies, Q12 broken videos)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from heliosearch_core.domain.errors import DomainError, InvalidIdError
from heliosearch_core.domain.ids import validate_video_id


class DuplicateVideoConflictError(DomainError):
    """Same video_id with different content: never pick one silently (Q2)."""


@dataclass(frozen=True)
class VideoSource:
    dataset: str
    video_id: str
    relative_path: str
    size_bytes: int
    sha256: str | None
    duration_ms: int | None
    r_frame_rate: str | None

    @property
    def collection_group(self) -> str:
        return self.video_id.split("_", 1)[0]


@dataclass(frozen=True)
class SkippedVideo:
    key: str  # "<dataset>:<video_id or relative path>"
    reason: str


@dataclass(frozen=True)
class Selection:
    videos: tuple[VideoSource, ...]
    skipped: tuple[SkippedVideo, ...]


def _source(dataset: str, row: Mapping[str, Any]) -> VideoSource:
    return VideoSource(
        dataset=dataset,
        video_id=str(row["video_id"]),
        relative_path=str(row["relative_path"]),
        size_bytes=int(row["size_bytes"]),
        sha256=row.get("sha256"),
        duration_ms=row.get("duration_ms"),
        r_frame_rate=row.get("r_frame_rate"),
    )


def select_videos(
    manifests: Mapping[str, Iterable[Mapping[str, Any]]],
    groups: set[str] | None = None,
    video_ids: set[str] | None = None,
    limit: int | None = None,
) -> Selection:
    """One VideoSource per video_id, sorted by video_id.

    - rows with a probe error are skipped (Q12); rows whose name is not a video_id are skipped;
    - copies (same video_id and sha256) keep the first (dataset, path) in sorted order (Q2);
    - the same video_id with a different sha256 raises DuplicateVideoConflictError.
    """
    skipped: list[SkippedVideo] = []
    candidates: dict[str, list[VideoSource]] = {}
    for dataset in sorted(manifests):
        rows = sorted(manifests[dataset], key=lambda r: str(r["relative_path"]))
        for row in rows:
            vid = row.get("video_id")
            if not vid:
                skipped.append(
                    SkippedVideo(f"{dataset}:{row['relative_path']}", "file name is not a video_id")
                )
                continue
            try:
                validate_video_id(str(vid))
            except InvalidIdError:
                skipped.append(
                    SkippedVideo(f"{dataset}:{row['relative_path']}", "file name is not a video_id")
                )
                continue
            if row.get("error"):
                skipped.append(SkippedVideo(f"{dataset}:{vid}", f"probe error: {row['error']}"))
                continue
            candidates.setdefault(str(vid), []).append(_source(dataset, row))

    chosen: list[VideoSource] = []
    for vid in sorted(candidates):
        first, *others = candidates[vid]
        for other in others:
            if other.sha256 != first.sha256:
                raise DuplicateVideoConflictError(
                    f"{vid}: {first.dataset}:{first.relative_path} and "
                    f"{other.dataset}:{other.relative_path} differ in content"
                )
            skipped.append(SkippedVideo(f"{other.dataset}:{other.relative_path}", f"copy of {vid}"))
        if groups and first.collection_group not in groups:
            continue
        if video_ids and vid not in video_ids:
            continue
        chosen.append(first)
    if limit is not None:
        chosen = chosen[:limit]
    return Selection(tuple(chosen), tuple(skipped))
