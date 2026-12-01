"""Legacy HTTP contract kept in G2a so the old UI keeps working (spec 9.2).

POST /api/search (form fields of the old UI), GET /api/context/{frame_id}, GET /media/keyframes/...,
POST /api/asr (no ASR data until G2b), POST /api/chatbot (LLM comes in G3).
DRES routes are gone (D13).
Errors: InvalidQueryError / InvalidIdError -> 400, FrameNotFoundError -> 404, not configured -> 503.
Every JSON body carries the request trace_id.
"""

from __future__ import annotations

import re
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from heliosearch_api.application.services import SearchServices
from heliosearch_core.domain.errors import FrameNotFoundError, InvalidIdError, InvalidQueryError
from heliosearch_core.domain.search import KeyframeRef, ScoredKeyframe, SearchOutcome, SearchQuery
from heliosearch_core.tracing import get_trace_id

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MEDIA_NAME = re.compile(r"^(?P<id>[KL]\d{2}_V\d{3}_\d{9})\.webp$")
NOT_CONFIGURED = (
    "search is not configured: set HELIO_ARTIFACTS_DIR and HELIO_BEIT3_DIR (see .env.example)"
)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(
        {"status": "error", "message": message, "trace_id": get_trace_id()}, status_code=status
    )


def _media_url(ref: KeyframeRef) -> str:
    return f"/media/keyframes/{ref.video_id}/{ref.keyframe_id}.webp"


def _result(r: ScoredKeyframe) -> dict[str, Any]:
    ref = r.ref
    return {
        "frame_id": ref.keyframe_id,
        "keyframe_id": ref.keyframe_id,
        "video_id": ref.video_id,
        "timestamp_ms": ref.timestamp_ms,
        "path": ref.legacy_path,
        "url": _media_url(ref),
        "combined_score": r.combined_score,
        "components": dict(r.components),
    }


def _outcome(outcome: SearchOutcome) -> dict[str, Any]:
    return {
        "status": "ok",
        "results": [_result(r) for r in outcome.results],
        "warnings": list(outcome.warnings),
        "translated_query": outcome.translated_query,
        "expanded_prompt": outcome.expanded_prompt,
        "trace_id": get_trace_id(),
    }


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
            return _error(503, NOT_CONFIGURED)
        try:
            if image is not None and image.filename and not (query.strip() or next_q.strip()):
                content = image.file.read(MAX_IMAGE_BYTES + 1)
                if len(content) > MAX_IMAGE_BYTES:
                    return _error(413, f"image larger than {MAX_IMAGE_BYTES} bytes")
                SearchQuery(text="image", top_k=topk)  # same top_k rule as text search
                return _outcome(services.image_search.execute(content, topk))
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
            return _outcome(services.search.execute(search_query))
        except InvalidQueryError as exc:
            return _error(400, str(exc))

    @router.get("/api/context/{frame_id}", response_model=None)
    def api_context(frame_id: str) -> dict[str, Any] | JSONResponse:
        if services is None:
            return _error(503, NOT_CONFIGURED)
        try:
            refs = services.context.execute(frame_id)
        except InvalidIdError as exc:
            return _error(400, str(exc))
        except FrameNotFoundError as exc:
            return _error(404, str(exc))
        neighbors = [
            {"frame_id": r.keyframe_id, "path": r.legacy_path, "url": _media_url(r)} for r in refs
        ]
        return {"status": "ok", "neighbors": neighbors, "trace_id": get_trace_id()}

    @router.get("/media/keyframes/{video_id}/{name}", response_model=None)
    def media_keyframe(video_id: str, name: str) -> FileResponse | JSONResponse:
        if services is None:
            return _error(503, NOT_CONFIGURED)
        match = MEDIA_NAME.match(name)
        if not match:
            return _error(404, "not found")
        try:
            ref = KeyframeRef.parse(match.group("id"))
            if ref.video_id != video_id:
                return _error(404, "not found")
            path = services.images.image_file(ref)
        except (InvalidIdError, FrameNotFoundError):
            return _error(404, "not found")
        return FileResponse(path, media_type="image/webp")

    @router.post("/api/asr")
    def api_asr(query: Annotated[str, Form()] = "") -> dict[str, Any]:
        return {"status": "ok", "results": [], "warnings": ["asr: no data yet (G2b)"]}

    @router.post("/api/chatbot", response_model=None)
    def api_chatbot(prompt: Annotated[str, Form()] = "") -> JSONResponse:
        return _error(501, "the assistant comes with the LLM orchestration (G3)")

    return router
