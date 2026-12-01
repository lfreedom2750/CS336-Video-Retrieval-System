"""Composition root: the only place that knows every layer (spec 5.3).

Run: `uv run uvicorn --factory heliosearch_api.bootstrap.app:create_app`
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from heliosearch_api.application.services import SearchServices
from heliosearch_api.bootstrap.container import build_services
from heliosearch_api.infrastructure.config import Settings
from heliosearch_api.infrastructure.logging import configure_logging
from heliosearch_api.presentation.http import health, legacy
from heliosearch_api.presentation.http.middleware import TraceIdMiddleware


def create_app(settings: Settings | None = None, services: SearchServices | None = None) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.log_level)
    services = services or build_services(settings)

    app = FastAPI(title="HELIOSEARCH API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        expose_headers=["X-Trace-Id"],
    )
    # Added last => outermost: every response (including CORS errors / 500) carries a trace_id.
    app.add_middleware(TraceIdMiddleware)
    app.include_router(health.router)
    app.include_router(legacy.build_router(services))
    return app
