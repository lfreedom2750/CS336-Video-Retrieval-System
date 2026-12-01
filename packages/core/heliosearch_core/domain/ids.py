"""Identifiers (ADR-003, spec 3.2). Keys are derived from data so loaders stay idempotent (S14)."""

from __future__ import annotations

import re

from heliosearch_core.domain.errors import InvalidIdError

VIDEO_ID_RE = re.compile(r"^(?P<group>[KL]\d{2})_V\d{3}$")
GROUP_RE = re.compile(r"^[KL]\d{2}$")
KEYFRAME_ID_RE = re.compile(r"^(?P<video>[KL]\d{2}_V\d{3})_(?P<ms>\d{9})$")
SEGMENT_SOURCES = frozenset({"asr", "ocr", "caption"})
MAX_MS = 999_999_999  # 9 digits, ~277 hours per video
MAX_SHOT = 9_999


def validate_video_id(video_id: str) -> str:
    if not VIDEO_ID_RE.match(video_id):
        raise InvalidIdError(f"invalid video_id {video_id!r}; expected Kxx_Vyyy or Lxx_Vyyy")
    return video_id


def validate_group(group: str) -> str:
    if not GROUP_RE.match(group):
        raise InvalidIdError(f"invalid collection_group {group!r}; expected Kxx or Lxx")
    return group


def collection_group(video_id: str) -> str:
    return validate_video_id(video_id).split("_", 1)[0]


def _check_ms(value: int, name: str) -> int:
    if not 0 <= value <= MAX_MS:
        raise InvalidIdError(f"{name} {value} out of range 0..{MAX_MS}")
    return value


def shot_id(video_id: str, number: int) -> str:
    if not 1 <= number <= MAX_SHOT:
        raise InvalidIdError(f"shot number {number} out of range 1..{MAX_SHOT}")
    return f"{validate_video_id(video_id)}_s{number:04d}"


def keyframe_id(video_id: str, timestamp_ms: int) -> str:
    return f"{validate_video_id(video_id)}_{_check_ms(timestamp_ms, 'timestamp_ms'):09d}"


def segment_id(video_id: str, source: str, start_ms: int) -> str:
    if source not in SEGMENT_SOURCES:
        raise InvalidIdError(f"segment source {source!r} not in {sorted(SEGMENT_SOURCES)}")
    return f"{validate_video_id(video_id)}_{source}_{_check_ms(start_ms, 'start_ms'):09d}"


def parse_keyframe_id(value: str) -> tuple[str, int]:
    match = KEYFRAME_ID_RE.match(value)
    if not match:
        raise InvalidIdError(f"invalid keyframe_id {value!r}; expected <video_id>_<9-digit ms>")
    return match.group("video"), int(match.group("ms"))
