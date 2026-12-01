"""P2a.8: GetFrameContext - keyframes around one keyframe (legacy: 12 before, 12 after)."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from heliosearch_api.application.context import GetFrameContext
from heliosearch_core.domain.errors import FrameNotFoundError, InvalidIdError
from heliosearch_core.domain.search import KeyframeRef


class FakeCatalog:
    def list_keyframes(self, video_id: str) -> Sequence[KeyframeRef]:
        if video_id != "K01_V001":
            raise FrameNotFoundError(video_id)
        return [KeyframeRef("K01_V001", ms) for ms in range(0, 40_000, 1000)]  # 40 keyframes


def test_neighbours_on_both_sides() -> None:
    refs = GetFrameContext(FakeCatalog()).execute("K01_V001_000020000")

    assert len(refs) == 25
    assert refs[0].timestamp_ms == 8000
    assert refs[12] == KeyframeRef("K01_V001", 20_000)
    assert refs[-1].timestamp_ms == 32_000


def test_window_is_cut_at_the_video_edges() -> None:
    refs = GetFrameContext(FakeCatalog(), before=3, after=2).execute("K01_V001_000001000")

    assert [r.timestamp_ms for r in refs] == [0, 1000, 2000, 3000]


def test_unknown_keyframe_or_video() -> None:
    use_case = GetFrameContext(FakeCatalog())

    with pytest.raises(FrameNotFoundError):
        use_case.execute("K01_V001_000000500")  # not a keyframe of that video
    with pytest.raises(FrameNotFoundError):
        use_case.execute("K02_V001_000000000")
    with pytest.raises(InvalidIdError):
        use_case.execute("L15_V018_01234")  # legacy frame-number id
