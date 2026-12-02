"""GET /api/context/{frame_id} (neighbouring keyframes) and GET /media/keyframes/... (images)."""

from __future__ import annotations

import re
from typing import Any

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse

from heliosearch_api.application.common.services import SearchServices
from heliosearch_api.presentation.http.errors import NOT_CONFIGURED, error_response
from heliosearch_api.presentation.http.presenters import present_neighbors
from heliosearch_core.domain.errors import FrameNotFoundError, InvalidIdError
from heliosearch_core.domain.search import KeyframeRef

MEDIA_NAME = re.compile(r"^(?P<id>[KL]\d{2}_V\d{3}_\d{9})\.webp$")


def build_router(services: SearchServices | None) -> APIRouter:
    router = APIRouter()

    @router.get("/api/context/{frame_id}", response_model=None)
    def api_context(frame_id: str) -> dict[str, Any] | JSONResponse:
        if services is None:
            return error_response(503, NOT_CONFIGURED)
        try:
            refs = services.context.execute(frame_id)
        except InvalidIdError as exc:
            return error_response(400, str(exc))
        except FrameNotFoundError as exc:
            return error_response(404, str(exc))
        return present_neighbors(refs)

    @router.get("/media/keyframes/{video_id}/{name}", response_model=None)
    def media_keyframe(video_id: str, name: str) -> FileResponse | JSONResponse:
        if services is None:
            return error_response(503, NOT_CONFIGURED)
        match = MEDIA_NAME.match(name)
        if not match:
            return error_response(404, "not found")
        try:
            ref = KeyframeRef.parse(match.group("id"))
            if ref.video_id != video_id:
                return error_response(404, "not found")
            path = services.images.image_file(ref)
        except (InvalidIdError, FrameNotFoundError):
            return error_response(404, "not found")
        return FileResponse(path, media_type="image/webp")

    return router
