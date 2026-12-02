"""SearchByImage use case (spec 9.1): legacy image-only search; F11 in full comes in G2c."""

from __future__ import annotations

import logging

from heliosearch_api.application.common.ports import KeyframeRepository
from heliosearch_core.domain.errors import GatewayError
from heliosearch_core.domain.search import ScoredKeyframe, SearchFilters, SearchOutcome
from heliosearch_core.ports import TextImageEmbedder

log = logging.getLogger(__name__)
NO_FILTERS = SearchFilters()


class SearchByImage:
    def __init__(self, embedder: TextImageEmbedder, repository: KeyframeRepository) -> None:
        self.embedder = embedder
        self.repository = repository

    def execute(
        self, image: bytes, top_k: int, filters: SearchFilters = NO_FILTERS
    ) -> SearchOutcome:
        try:
            hits = self.repository.search(self.embedder.encode_image(image), top_k, filters)
        except GatewayError as exc:
            log.warning("search.image.failed", extra={"error_type": exc.error_type})
            return SearchOutcome.ranked(
                [], [f"vector search failed ({exc.service}: {exc.error_type})"]
            )
        results = [ScoredKeyframe(h.ref, h.score, {"vector": h.score}) for h in hits]
        return SearchOutcome.ranked(results)
