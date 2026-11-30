"""Middleware ASGI gắn trace_id cho mỗi request (spec 6.6, 9.2).

- trace_id luôn do server sinh; giá trị client gửi lên bị bỏ qua.
- Log truy cập chỉ ghi method, path (không query string), status, thời gian.
- Lỗi không bắt được -> log loại lỗi + 500 chung kèm trace_id, không lộ chi tiết.
"""

from __future__ import annotations

import logging
import time

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from heliosearch_core.tracing import bind_trace_id, new_trace_id, reset_trace_id

TRACE_HEADER = "X-Trace-Id"
_log = logging.getLogger(__name__)


class TraceIdMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        trace_id = new_trace_id()
        token = bind_trace_id(trace_id)
        started = time.perf_counter()
        status = 500
        response_started = False

        async def send_with_trace(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status = message["status"]
                headers = [
                    (k, v)
                    for k, v in message.get("headers", [])
                    if k.lower() != TRACE_HEADER.lower().encode()
                ]
                headers.append((TRACE_HEADER.lower().encode(), trace_id.encode()))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_trace)
        except Exception as exc:
            _log.error(
                "http.unhandled_error",
                extra={"error_type": type(exc).__name__, "path": scope.get("path")},
                exc_info=exc,
            )
            if response_started:
                raise
            status = 500
            response = JSONResponse(
                {"error": "internal_error", "trace_id": trace_id},
                status_code=500,
                headers={TRACE_HEADER: trace_id},
            )
            await response(scope, receive, send)
        finally:
            _log.info(
                "http.request",
                extra={
                    "method": scope.get("method"),
                    "path": scope.get("path"),
                    "status": status,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )
            reset_trace_id(token)
