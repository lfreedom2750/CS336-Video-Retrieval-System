"""Use cases the HTTP layer needs, assembled by the composition root (bootstrap/container.py)."""

from __future__ import annotations

from dataclasses import dataclass

from heliosearch_api.application.common.ports import KeyframeImageSource
from heliosearch_api.application.frames import GetFrameContext
from heliosearch_api.application.search import SearchByImage, SearchByText


@dataclass(frozen=True)
class SearchServices:
    search: SearchByText
    image_search: SearchByImage
    context: GetFrameContext
    images: KeyframeImageSource
