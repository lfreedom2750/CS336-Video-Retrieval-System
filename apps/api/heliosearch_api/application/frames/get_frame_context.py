"""GetFrameContext use case (spec 9.1): the keyframes around one keyframe of a video."""

from __future__ import annotations

from heliosearch_api.application.common.ports import KeyframeCatalog
from heliosearch_core.domain.errors import FrameNotFoundError
from heliosearch_core.domain.search import KeyframeRef

LEGACY_WINDOW = 12  # the old /api/context returned 12 frames before and 12 after


class GetFrameContext:
    def __init__(
        self, catalog: KeyframeCatalog, before: int = LEGACY_WINDOW, after: int = LEGACY_WINDOW
    ) -> None:
        self.catalog = catalog
        self.before = before
        self.after = after

    def execute(self, keyframe_id: str) -> list[KeyframeRef]:
        ref = KeyframeRef.parse(keyframe_id)  # InvalidIdError for a malformed id
        frames = list(self.catalog.list_keyframes(ref.video_id))
        try:
            index = frames.index(ref)
        except ValueError:
            raise FrameNotFoundError(f"keyframe {keyframe_id} not found") from None
        return frames[max(0, index - self.before) : index + self.after + 1]
