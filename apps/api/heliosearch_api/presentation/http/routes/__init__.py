"""HTTP routes. G2a keeps the legacy contract so the old UI keeps working (spec 9.2).

DRES routes are gone (D13). `/v1` routes come with the new contract (G2c).
"""

from __future__ import annotations

from fastapi import APIRouter

from heliosearch_api.application.common.services import SearchServices
from heliosearch_api.presentation.http.routes import chat, frames, health, search


def build_router(services: SearchServices | None) -> APIRouter:
    router = APIRouter()
    router.include_router(health.router)
    router.include_router(search.build_router(services))
    router.include_router(frames.build_router(services))
    router.include_router(chat.router)
    return router
