"""Unit tests never see the developer's configuration.

Some libraries load `.env` into the process environment when imported (pymilvus calls
`load_dotenv()` at import), so HELIO_* variables can appear mid-run. Drop them for every test
except `integration` ones, which run against real services and read HELIO_* on purpose.
"""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _no_developer_env(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("integration"):
        return
    for key in list(os.environ):
        if key.startswith("HELIO_"):
            monkeypatch.delenv(key)
