"""trace_id shared by the API and the pipeline (spec 6.6)."""

from __future__ import annotations

import re

from heliosearch_core.tracing import bind_trace_id, get_trace_id, new_trace_id, reset_trace_id


def test_new_trace_id_is_32_hex_and_unique() -> None:
    ids = {new_trace_id() for _ in range(100)}

    assert len(ids) == 100
    assert all(re.fullmatch(r"[0-9a-f]{32}", i) for i in ids)


def test_trace_id_is_none_outside_any_request() -> None:
    assert get_trace_id() is None


def test_bind_then_reset_restores_previous_value() -> None:
    token = bind_trace_id("a" * 32)
    assert get_trace_id() == "a" * 32

    reset_trace_id(token)

    assert get_trace_id() is None
