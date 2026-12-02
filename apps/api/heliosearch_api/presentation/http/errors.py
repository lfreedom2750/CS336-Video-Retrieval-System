"""Error bodies of the HTTP API (spec 9.2): status "error", a message and the request trace_id.

Mapping used by the routes: InvalidQueryError / InvalidIdError -> 400, FrameNotFoundError -> 404,
search not configured -> 503.
"""

from __future__ import annotations

from fastapi.responses import JSONResponse

from heliosearch_core.tracing import get_trace_id

NOT_CONFIGURED = (
    "search is not configured: set HELIO_ARTIFACTS_DIR and HELIO_BEIT3_DIR (see .env.example)"
)


def error_response(status: int, message: str) -> JSONResponse:
    return JSONResponse(
        {"status": "error", "message": message, "trace_id": get_trace_id()}, status_code=status
    )
