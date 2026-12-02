"""Composition root of the search services (spec 5.3: the only place that builds real adapters)."""

from __future__ import annotations

import logging

from heliosearch_api.application.common.ports import KeyframeRepository, QueryTranslator
from heliosearch_api.application.common.services import SearchServices
from heliosearch_api.application.frames import GetFrameContext
from heliosearch_api.application.search import SearchByImage, SearchByText
from heliosearch_api.infrastructure.artifacts.keyframe_repository import (
    ArtifactKeyframeRepository,
)
from heliosearch_api.infrastructure.config import Settings
from heliosearch_api.infrastructure.llm.openrouter import OpenRouterLlmClient
from heliosearch_api.infrastructure.query import (
    LlmQueryTranslator,
    NoTranslation,
    UnavailableTranslation,
    WordNetQueryRewriter,
)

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


def build_keyframe_index(
    settings: Settings, local: ArtifactKeyframeRepository
) -> KeyframeRepository:
    if settings.keyframe_index == "local":
        return local
    if not settings.zilliz_uri or settings.zilliz_token is None:
        raise ValueError(
            "HELIO_KEYFRAME_INDEX=zilliz needs HELIO_ZILLIZ_URI and HELIO_ZILLIZ_TOKEN"
        )
    from heliosearch_api.infrastructure.zilliz.keyframe_repository import connect

    return connect(
        settings.zilliz_uri,
        settings.zilliz_token.get_secret_value(),
        settings.zilliz_collection,
        settings.branch_timeout_s,
    )


def build_services(settings: Settings) -> SearchServices | None:
    """None when search is not configured; raises at start when it is configured but broken."""
    if settings.artifacts_dir is None or settings.beit3_dir is None:
        log.warning("search.not_configured")
        return None
    from heliosearch_models.beit3 import Beit3Embedder  # torch: only when search is enabled

    repository = ArtifactKeyframeRepository(settings.artifacts_dir, settings.artifacts_version)
    index = build_keyframe_index(settings, repository)
    embedder = Beit3Embedder(settings.beit3_dir, device=settings.model_device)
    translator = build_translator(settings)
    rewriter = WordNetQueryRewriter.from_nltk(
        str(settings.nltk_data) if settings.nltk_data else None
    )
    log.info(
        "search.ready",
        extra={"keyframes": repository.count, "dimension": repository.dimension,
               "index": settings.keyframe_index},
    )  # fmt: skip
    return SearchServices(
        search=SearchByText(translator, rewriter, embedder, index),
        image_search=SearchByImage(embedder, index),
        context=GetFrameContext(repository),
        images=repository,
    )
