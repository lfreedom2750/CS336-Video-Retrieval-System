"""Log JSON một dòng mỗi bản ghi, có trace_id, che trường nhạy cảm (spec 6.6, 10; N1)."""

from __future__ import annotations

import logging
import re
import sys
from typing import IO, Any

from pythonjsonlogger.json import JsonFormatter

from heliosearch_core.tracing import get_trace_id

REDACTED = "***"
_URL_LOGGERS = ("uvicorn.access", "httpx", "httpcore")
_SENSITIVE_KEY = re.compile(
    r"pass(word|wd)?|secret|token|api_?key|authorization|cookie|credential|dsn|(^|_)uri$",
    re.IGNORECASE,
)


def _redact(value: Any, key: str = "") -> Any:
    if key and _SENSITIVE_KEY.search(key):
        return REDACTED
    if isinstance(value, dict):
        return {k: _redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_redact(v) for v in value]
    return value


class _HelioJsonFormatter(JsonFormatter):
    def add_fields(
        self,
        log_data: dict[str, Any],
        record: logging.LogRecord,
        message_dict: dict[str, Any],
    ) -> None:
        super().add_fields(log_data, record, message_dict)
        log_data["level"] = record.levelname
        log_data["logger"] = record.name
        log_data["trace_id"] = get_trace_id()
        for key in list(log_data):
            log_data[key] = _redact(log_data[key], key)


def configure_logging(level: str, stream: IO[str] | None = None) -> None:
    """Thay toàn bộ handler gốc bằng một handler JSON."""
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(
        _HelioJsonFormatter(
            "{message}{asctime}",
            style="{",
            rename_fields={"asctime": "timestamp"},
        )
    )
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    # Các logger này ghi URL kèm query string (câu hỏi, có thể cả khoá) ở INFO.
    # Log truy cập do TraceIdMiddleware ghi thay (chỉ path).
    for name in _URL_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
