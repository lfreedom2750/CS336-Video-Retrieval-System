"""P2a.1: identifiers and time (ADR-003, spec 3.2)."""

from __future__ import annotations

from fractions import Fraction

import pytest

from heliosearch_core.domain.errors import InvalidIdError, InvalidQueryError
from heliosearch_core.domain.ids import (
    collection_group,
    keyframe_id,
    parse_keyframe_id,
    segment_id,
    shot_id,
    validate_video_id,
)
from heliosearch_core.domain.time import TimeRange, frame_to_ms, parse_frame_rate


@pytest.mark.parametrize("video_id", ["K01_V001", "L30_V096", "L24_V045"])
def test_valid_video_ids(video_id: str) -> None:
    assert validate_video_id(video_id) == video_id


@pytest.mark.parametrize(
    "video_id", ["", "K1_V001", "K01_V01", "X01_V001", "k01_v001", "K01_V001 ", "L25_a1_V001"]
)
def test_invalid_video_ids(video_id: str) -> None:
    with pytest.raises(InvalidIdError):
        validate_video_id(video_id)


def test_collection_group() -> None:
    assert collection_group("L26_V250") == "L26"


def test_shot_keyframe_and_segment_ids() -> None:
    assert shot_id("K01_V001", 7) == "K01_V001_s0007"
    assert keyframe_id("K01_V001", 412_800) == "K01_V001_000412800"
    assert segment_id("K01_V001", "asr", 12_000) == "K01_V001_asr_000012000"


@pytest.mark.parametrize(
    ("call", "args"),
    [
        (shot_id, ("K01_V001", 0)),
        (shot_id, ("K01_V001", 10_000)),
        (keyframe_id, ("K01_V001", -1)),
        (keyframe_id, ("K01_V001", 1_000_000_000)),
        (segment_id, ("K01_V001", "speech", 0)),
        (segment_id, ("bad", "asr", 0)),
    ],
)
def test_id_builders_reject_out_of_range(call: object, args: tuple[object, ...]) -> None:
    with pytest.raises(InvalidIdError):
        call(*args)  # type: ignore[operator]


def test_parse_keyframe_id_round_trip() -> None:
    assert parse_keyframe_id("K01_V001_000412800") == ("K01_V001", 412_800)
    for bad in ["K01_V001_412800", "K01_V001/000412800.jpg", "K01_V001_s0007", ""]:
        with pytest.raises(InvalidIdError):
            parse_keyframe_id(bad)


# ------------------------------------------------------------------ time


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("25/1", Fraction(25)),
        ("30000/1001", Fraction(30000, 1001)),
        ("13219/500", Fraction(13219, 500)),
    ],
)
def test_parse_frame_rate(text: str, expected: Fraction) -> None:
    assert parse_frame_rate(text) == expected


@pytest.mark.parametrize("text", ["", "0/0", "25", "abc/1", "-25/1", "0/1"])
def test_parse_frame_rate_rejects(text: str) -> None:
    with pytest.raises(ValueError, match="frame rate"):
        parse_frame_rate(text)


def test_frame_to_ms_uses_exact_rational() -> None:
    assert frame_to_ms(250, Fraction(25)) == 10_000
    assert frame_to_ms(107_892, Fraction(30000, 1001)) == 3_599_996  # Q6: not 3_600_000
    assert frame_to_ms(0, Fraction(13219, 500)) == 0
    with pytest.raises(ValueError, match="frame"):
        frame_to_ms(-1, Fraction(25))


def test_time_range() -> None:
    r = TimeRange(1_000, 3_500)
    assert r.duration_ms == 2_500
    assert r.contains(1_000)
    assert r.contains(3_500)
    assert not r.contains(3_501)
    assert r.contains(3_501, tolerance_ms=2_000)
    assert r.overlaps(TimeRange(3_500, 4_000))
    assert not r.overlaps(TimeRange(3_501, 4_000))
    with pytest.raises(InvalidQueryError):
        TimeRange(5, 4)
    with pytest.raises(InvalidQueryError):
        TimeRange(-1, 4)
