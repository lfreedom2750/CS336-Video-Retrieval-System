"""Composition root of the search services (spec 5.3: the only place that builds real adapters)."""

from __future__ import annotations

import logging

from heliosearch_api.application.context import GetFrameContext
from heliosearch_api.application.search import SearchByImage, SearchByText
from heliosearch_api.application.services import SearchServices
from heliosearch_api.infrastructure.artifact_repository import ArtifactKeyframeRepository
from heliosearch_api.infrastructure.config import Settings
from heliosearch_api.infrastructure.openrouter import OpenRouterLlmClient
from heliosearch_api.infrastructure.query import (
    LlmQueryTranslator,
    NoTranslation,
    UnavailableTranslation,
    WordNetQueryRewriter,
)
from heliosearch_core.ports import QueryTranslator

log = logging.getLogger(__name__)


def build_translator(settings: Settings) -> QueryTranslator:
    if settings.query_translation == "none":
        return NoTranslation()
    if settings.openrouter_api_key is None or not settings.llm_model:
        log.warning("search.translation_not_configured")
        return UnavailableTranslation("NotConfigured")
    llm = OpenRouterLlmClient(
        api_key=settings.openrouter_api_key,
        model=settings.llm_model,
        timeout_s=settings.branch_timeout_s,
        base_url=settings.openrouter_base_url,
    )
    return LlmQueryTranslator(llm)


def build_services(settings: Settings) -> SearchServices | None:
    """None when search is not configured; raises at start when it is configured but broken."""
    if settings.artifacts_dir is None or settings.beit3_dir is None:
        log.warning("search.not_configured")
        return None
    from heliosearch_models.beit3 import Beit3Embedder  # torch: only when search is enabled

    repository = ArtifactKeyframeRepository(settings.artifacts_dir, settings.artifacts_version)
    embedder = Beit3Embedder(settings.beit3_dir, device=settings.model_device)
    translator = build_translator(settings)
    rewriter = WordNetQueryRewriter.from_nltk(
        str(settings.nltk_data) if settings.nltk_data else None
    )
    log.info(
        "search.ready", extra={"keyframes": repository.count, "dimension": repository.dimension}
    )
    return SearchServices(
        search=SearchByText(translator, rewriter, embedder, repository),
        image_search=SearchByImage(embedder, repository),
        context=GetFrameContext(repository),
        images=repository,
    )
