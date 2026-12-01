"""Time in integer milliseconds (ADR-003); frame -> ms with the exact frame rate (Q6)."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from heliosearch_core.domain.errors import InvalidQueryError


def parse_frame_rate(text: str) -> Fraction:
    """`r_frame_rate` from the manifest ("30000/1001") -> exact Fraction."""
    num, sep, den = text.partition("/")
    if not sep or not num.isdigit() or not den.isdigit() or int(den) == 0 or int(num) == 0:
        raise ValueError(
            f"invalid frame rate {text!r}; expected a positive rational like 30000/1001"
        )
    return Fraction(int(num), int(den))


def frame_to_ms(frame_index: int, rate: Fraction) -> int:
    """Start time of a frame in ms, rounded half up. Never use a rounded or batch-wide FPS."""
    if frame_index < 0:
        raise ValueError(f"frame index must be >= 0, got {frame_index}")
    exact = Fraction(frame_index * 1000) / rate
    return int(exact + Fraction(1, 2))


@dataclass(frozen=True, order=True)
class TimeRange:
    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        if self.start_ms < 0 or self.end_ms < self.start_ms:
            raise InvalidQueryError(f"invalid time range {self.start_ms}..{self.end_ms} ms")

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    def contains(self, time_ms: int, tolerance_ms: int = 0) -> bool:
        return self.start_ms - tolerance_ms <= time_ms <= self.end_ms + tolerance_ms

    def overlaps(self, other: TimeRange) -> bool:
        return self.start_ms <= other.end_ms and other.start_ms <= self.end_ms
