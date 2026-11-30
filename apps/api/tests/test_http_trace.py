"""P0.8: X-Trace-Id middleware: server-generated, JSON access log (spec 6.6, 9.2)."""

from __future__ import annotations

import io
import json
import logging
import re
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from heliosearch_api.bootstrap.app import create_app
from heliosearch_api.infrastructure.config import Settings
from heliosearch_api.infrastructure.logging import configure_logging

HEX32 = re.compile(r"[0-9a-f]{32}")


@pytest.fixture
def app() -> FastAPI:
    return create_app(Settings(_env_file=None))


@pytest.fixture
def log_stream(app: FastAPI) -> Iterator[io.StringIO]:
    buf = io.StringIO()
    configure_logging("INFO", stream=buf)
    yield buf
    logging.getLogger().handlers.clear()


def records(buf: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]


def test_healthz_ok(app: FastAPI) -> None:
    r = TestClient(app).get("/healthz")

    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_response_carries_generated_trace_id(app: FastAPI) -> None:
    client = TestClient(app)

    a = client.get("/healthz").headers["X-Trace-Id"]
    b = client.get("/healthz").headers["X-Trace-Id"]

    assert HEX32.fullmatch(a)
    assert HEX32.fullmatch(b)
    assert a != b


def test_client_supplied_trace_id_is_not_trusted(app: FastAPI) -> None:
    r = TestClient(app).get("/healthz", headers={"X-Trace-Id": "client-chosen-id"})

    assert r.headers["X-Trace-Id"] != "client-chosen-id"
    assert HEX32.fullmatch(r.headers["X-Trace-Id"])


def test_access_log_has_trace_id_and_no_query_string(app: FastAPI, log_stream: io.StringIO) -> None:
    r = TestClient(app).get("/healthz?q=cau-hoi-nguoi-dung")

    access = [rec for rec in records(log_stream) if rec["message"] == "http.request"]
    assert len(access) == 1
    rec = access[0]
    assert rec["trace_id"] == r.headers["X-Trace-Id"]
    assert rec["method"] == "GET"
    assert rec["path"] == "/healthz"
    assert rec["status"] == 200
    assert rec["duration_ms"] >= 0
    assert "cau-hoi-nguoi-dung" not in log_stream.getvalue()


def test_unhandled_error_returns_generic_500_with_trace_id(
    app: FastAPI, log_stream: io.StringIO
) -> None:
    def boom() -> None:
        raise RuntimeError("chi tiet noi bo")

    app.add_api_route("/boom", boom)
    r = TestClient(app, raise_server_exceptions=False).get("/boom")

    assert r.status_code == 500
    trace_id = r.headers["X-Trace-Id"]
    assert r.json() == {"error": "internal_error", "trace_id": trace_id}
    assert "chi tiet noi bo" not in r.text
    errors = [rec for rec in records(log_stream) if rec["level"] == "ERROR"]
    assert len(errors) == 1
    assert errors[0]["trace_id"] == trace_id
    assert errors[0]["error_type"] == "RuntimeError"
