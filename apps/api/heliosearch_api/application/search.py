"""SearchByText use case (spec 5.5, 9.1). Legacy G2a flow, one image branch.

query -> translate -> (optional) rewrite -> embed -> vector search; each next-query the same in
parallel; legacy weighted-sum fusion; top_k. A failing dependency never fails the request: its
GatewayError becomes a warning (spec 5.3, S3). Branches without data in G2a (OCR, ASR, objects)
are reported as warnings, not silently dropped.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from heliosearch_core.domain.errors import GatewayError
from heliosearch_core.domain.fusion import LegacyWeights, fuse_legacy
from heliosearch_core.domain.search import (
    KeyframeHit,
    ScoredKeyframe,
    SearchFilters,
    SearchOutcome,
    SearchQuery,
)
from heliosearch_core.ports import (
    KeyframeRepository,
    QueryRewriter,
    QueryTranslator,
    TextImageEmbedder,
)

log = logging.getLogger(__name__)
MAX_PARALLEL_NEXT_QUERIES = 4
DEFAULT_WEIGHTS = LegacyWeights()
NO_FILTERS = SearchFilters()


@dataclass(frozen=True)
class _Prepared:
    translated: str | None
    prompt: str
    expanded: str | None
    warnings: tuple[str, ...]


class SearchByText:
    def __init__(
        self,
        translator: QueryTranslator,
        rewriter: QueryRewriter,
        embedder: TextImageEmbedder,
        repository: KeyframeRepository,
        weights: LegacyWeights = DEFAULT_WEIGHTS,
    ) -> None:
        self.translator = translator
        self.rewriter = rewriter
        self.embedder = embedder
        self.repository = repository
        self.weights = weights

    def _prepare(self, text: str, expand: bool) -> _Prepared:
        warnings: list[str] = []
        try:
            translated: str | None = self.translator.to_english(text)
        except GatewayError as exc:
            log.warning("search.translate.failed", extra={"error_type": exc.error_type})
            warnings.append(
                f"{exc.service} unavailable ({exc.error_type}); searched the original text"
            )
            translated = None
        base = translated or text
        expanded: str | None = None
        if expand:
            try:
                expanded = self.rewriter.refine(base)
            except GatewayError as exc:
                log.warning("search.rewrite.failed", extra={"error_type": exc.error_type})
                warnings.append(
                    f"{exc.service} unavailable ({exc.error_type}); used the translated query"
                )
        return _Prepared(translated, expanded or base, expanded, tuple(warnings))

    def _search(self, prompt: str, top_k: int, filters: SearchFilters) -> list[KeyframeHit]:
        vector = self.embedder.encode_text(prompt)
        return self.repository.search(vector, top_k, filters)

    def execute(self, query: SearchQuery, filters: SearchFilters = NO_FILTERS) -> SearchOutcome:
        warnings: list[str] = []
        if query.ocr_query:
            warnings.append("ocr: no data yet (G2b); ocr_query ignored")
        if query.audio_query:
            warnings.append("asr: no data yet (G2b); audio_query ignored")
        if query.objects:
            warnings.append("objects: no data yet (G2b); object filter ignored")
        if not query.has_visual_query:
            return SearchOutcome.ranked([], warnings)

        main_text = query.text or query.next_queries[0]
        next_texts: Sequence[str] = query.next_queries if query.text else query.next_queries[1:]
        main = self._prepare(main_text, query.use_expanded_prompt)
        warnings = [*main.warnings, *warnings]
        try:
            main_hits = self._search(main.prompt, query.top_k, filters)
        except GatewayError as exc:
            log.warning("search.vector.failed", extra={"error_type": exc.error_type})
            warnings.insert(
                len(main.warnings), f"vector search failed ({exc.service}: {exc.error_type})"
            )
            return SearchOutcome.ranked([], warnings, main.translated, main.expanded)

        next_hits: list[list[KeyframeHit]] = []
        if next_texts:
            with ThreadPoolExecutor(
                max_workers=min(len(next_texts), MAX_PARALLEL_NEXT_QUERIES)
            ) as pool:
                futures = [
                    pool.submit(
                        lambda t: self._search(
                            self._prepare(t, query.use_expanded_prompt).prompt, query.top_k, filters
                        ),
                        text,
                    )
                    for text in next_texts
                ]
                for future in futures:
                    try:
                        next_hits.append(future.result())
                    except GatewayError as exc:
                        log.warning(
                            "search.next_query.failed", extra={"error_type": exc.error_type}
                        )
                        warnings.append(
                            f"next query search failed ({exc.service}: {exc.error_type})"
                        )

        fused = fuse_legacy(main_hits, next_hits, self.weights)[: query.top_k]
        return SearchOutcome.ranked(fused, warnings, main.translated, main.expanded)


class SearchByImage:
    """Legacy image-only search (spec 9.1 SearchByImage; F11 in full comes in G2c)."""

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
