"""POST /api/search (form fields of the old UI) and POST /api/asr (no ASR data until G2b)."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse

from heliosearch_api.application.common.services import SearchServices
from heliosearch_api.presentation.http.errors import NOT_CONFIGURED, error_response
from heliosearch_api.presentation.http.presenters import present_outcome
from heliosearch_core.domain.errors import InvalidQueryError
from heliosearch_core.domain.search import SearchQuery

MAX_IMAGE_BYTES = 10 * 1024 * 1024


def _lines(text: str) -> tuple[str, ...]:
    return tuple(line.strip() for line in text.splitlines() if line.strip())


def build_router(services: SearchServices | None) -> APIRouter:
    router = APIRouter()

    @router.post("/api/search", response_model=None)
    def api_search(
        query: Annotated[str, Form()] = "",
        next_q: Annotated[str, Form()] = "",
        ocr_query: Annotated[str, Form()] = "",
        audio_query: Annotated[str, Form()] = "",
        objects: Annotated[str, Form()] = "",
        require_all: Annotated[bool, Form()] = False,
        topk: Annotated[int, Form()] = 500,
        use_expanded_prompt: Annotated[bool, Form()] = True,
        image: Annotated[UploadFile | None, File()] = None,
    ) -> dict[str, Any] | JSONResponse:
        if services is None:
            return error_response(503, NOT_CONFIGURED)
        try:
            if image is not None and image.filename and not (query.strip() or next_q.strip()):
                content = image.file.read(MAX_IMAGE_BYTES + 1)
                if len(content) > MAX_IMAGE_BYTES:
                    return error_response(413, f"image larger than {MAX_IMAGE_BYTES} bytes")
                SearchQuery(text="image", top_k=topk)  # same top_k rule as text search
                return present_outcome(services.image_search.execute(content, topk))
            search_query = SearchQuery(
                text=query,
                next_queries=_lines(next_q),
                ocr_query=ocr_query,
                audio_query=audio_query,
                objects=_lines(objects),
                require_all=require_all,
                top_k=topk,
                use_expanded_prompt=use_expanded_prompt,
            )
            return present_outcome(services.search.execute(search_query))
        except InvalidQueryError as exc:
            return error_response(400, str(exc))

    @router.post("/api/asr")
    def api_asr(query: Annotated[str, Form()] = "") -> dict[str, Any]:
        return {"status": "ok", "results": [], "warnings": ["asr: no data yet (G2b)"]}

    return router
