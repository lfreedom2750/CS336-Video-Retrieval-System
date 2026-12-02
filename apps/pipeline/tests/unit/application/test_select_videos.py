"""P2a.3: choosing videos from the P1.1b manifests (Q2 copies, Q12 broken videos; ADR-003)."""

from __future__ import annotations

from typing import Any

import pytest

from heliosearch_pipeline.application.ingest.select_videos import (
    DuplicateVideoConflictError,
    select_videos,
)


def row(video_id: str | None, path: str | None = None, **overrides: Any) -> dict[str, Any]:
    group = video_id.split("_")[0] if video_id else None
    base: dict[str, Any] = {
        "relative_path": path or f"Videos_{group}/video/{video_id}.mp4",
        "video_id": video_id,
        "collection_group": group,
        "size_bytes": 100,
        "sha256": f"sha-{video_id}",
        "duration_ms": 60_000,
        "r_frame_rate": "25/1",
        "error": None,
    }
    base.update(overrides)
    return base


def test_selects_by_group_sorted_by_video_id() -> None:
    rows = [row("K02_V001"), row("K01_V002"), row("K01_V001")]

    selection = select_videos({"p1": rows}, groups={"K01"})

    assert [v.video_id for v in selection.videos] == ["K01_V001", "K01_V002"]
    first = selection.videos[0]
    assert (first.dataset, first.relative_path, first.r_frame_rate) == (
        "p1",
        "Videos_K01/video/K01_V001.mp4",
        "25/1",
    )
    assert selection.skipped == ()


def test_copies_keep_first_sorted_path_and_are_reported() -> None:
    rows = [
        row("L25_V001", "Videos_L25_a1/video/L25_V001.mp4"),
        row("L25_V001", "Videos_L25_a/video/L25_V001.mp4"),
    ]

    selection = select_videos({"p2": rows})

    assert [v.relative_path for v in selection.videos] == ["Videos_L25_a/video/L25_V001.mp4"]
    assert [(s.key, s.reason) for s in selection.skipped] == [
        ("p2:Videos_L25_a1/video/L25_V001.mp4", "copy of L25_V001")
    ]


def test_same_id_with_different_checksum_stops_the_run() -> None:
    rows = [row("L25_V002", "a/L25_V002.mp4"), row("L25_V002", "b/L25_V002.mp4", sha256="other")]

    with pytest.raises(DuplicateVideoConflictError, match="L25_V002"):
        select_videos({"p2": rows})


def test_broken_and_misnamed_files_are_skipped_with_reason() -> None:
    rows = [
        row("K01_V001", error="ffprobe exit 1: moov atom not found"),
        row(None, "Videos_K01/video/notes.mp4"),
        row("K01_V002"),
    ]

    selection = select_videos({"p1": rows})

    assert [v.video_id for v in selection.videos] == ["K01_V002"]
    assert [(s.key, s.reason) for s in selection.skipped] == [
        ("p1:K01_V001", "probe error: ffprobe exit 1: moov atom not found"),
        ("p1:Videos_K01/video/notes.mp4", "file name is not a video_id"),
    ]


def test_filter_by_video_ids_and_limit() -> None:
    rows = [row("K01_V001"), row("K01_V002"), row("K01_V003")]

    picked = select_videos({"p1": rows}, video_ids={"K01_V003", "K01_V001"})
    limited = select_videos({"p1": rows}, limit=2)

    assert [v.video_id for v in picked.videos] == ["K01_V001", "K01_V003"]
    assert [v.video_id for v in limited.videos] == ["K01_V001", "K01_V002"]


def test_same_video_in_two_datasets_is_a_conflict_only_if_content_differs() -> None:
    same = select_videos({"p1": [row("K01_V001")], "p2": [row("K01_V001", "x/K01_V001.mp4")]})

    assert len(same.videos) == 1
    with pytest.raises(DuplicateVideoConflictError):
        select_videos({"p1": [row("K01_V001")], "p2": [row("K01_V001", sha256="different")]})
