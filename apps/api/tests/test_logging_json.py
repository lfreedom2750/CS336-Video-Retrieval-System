"""P0.8: JSON logs with trace_id and redacted sensitive fields (spec 6.6, 10; N1)."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator
from typing import Any

import pytest

from heliosearch_api.infrastructure.logging import configure_logging
from heliosearch_core.tracing import bind_trace_id, reset_trace_id


@pytest.fixture
def stream() -> Iterator[io.StringIO]:
    buf = io.StringIO()
    configure_logging("INFO", stream=buf)
    yield buf
    logging.getLogger().handlers.clear()


def lines(buf: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]


def test_emits_one_json_object_per_record(stream: io.StringIO) -> None:
    logging.getLogger("x").info("search.done", extra={"n_results": 3})

    (rec,) = lines(stream)
    assert rec["message"] == "search.done"
    assert rec["level"] == "INFO"
    assert rec["logger"] == "x"
    assert rec["n_results"] == 3
    assert "timestamp" in rec


def test_includes_current_trace_id(stream: io.StringIO) -> None:
    token = bind_trace_id("f" * 32)
    try:
        logging.getLogger("x").info("step")
    finally:
        reset_trace_id(token)
    logging.getLogger("x").info("outside")

    inside, outside = lines(stream)
    assert inside["trace_id"] == "f" * 32
    assert outside["trace_id"] is None


@pytest.mark.parametrize(
    "key", ["password", "api_key", "zilliz_token", "Authorization", "mongo_uri", "client_secret"]
)
def test_redacts_sensitive_fields(stream: io.StringIO, key: str) -> None:
    logging.getLogger("x").info("connect", extra={key: "s3cr3t-value"})

    assert "s3cr3t-value" not in stream.getvalue()
    assert lines(stream)[0][key] == "***"


def test_redacts_nested_sensitive_fields(stream: io.StringIO) -> None:
    logging.getLogger("x").info("cfg", extra={"service": {"name": "zilliz", "token": "s3cr3t"}})

    assert lines(stream)[0]["service"] == {"name": "zilliz", "token": "***"}


@pytest.mark.parametrize("name", ["uvicorn.access", "httpx", "httpcore"])
def test_silences_third_party_loggers_that_log_full_urls(stream: io.StringIO, name: str) -> None:
    # These loggers record URLs with query strings (user questions, possibly keys).
    logging.getLogger(name).info("GET /search?q=cau-hoi-nguoi-dung")

    assert "cau-hoi-nguoi-dung" not in stream.getvalue()


def test_respects_level(stream: io.StringIO) -> None:
    logging.getLogger("x").debug("hidden")

    assert lines(stream) == []
