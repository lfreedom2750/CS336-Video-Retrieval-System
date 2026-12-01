"""Use cases the HTTP layer needs, assembled by the composition root (bootstrap/container.py)."""

from __future__ import annotations

from dataclasses import dataclass

from heliosearch_api.application.context import GetFrameContext
from heliosearch_api.application.search import SearchByImage, SearchByText
from heliosearch_core.ports import KeyframeImageSource


@dataclass(frozen=True)
class SearchServices:
    search: SearchByText
    image_search: SearchByImage
    context: GetFrameContext
    images: KeyframeImageSource
