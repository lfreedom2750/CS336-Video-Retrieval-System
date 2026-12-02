"""P0.8: typed settings, reads only HELIO_-prefixed variables (spec 10)."""

from __future__ import annotations

import os

import pytest
from pydantic import ValidationError

from heliosearch_api.infrastructure.config import Settings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("HELIO_"):
            monkeypatch.delenv(key)


def test_defaults_without_env_file() -> None:
    s = Settings(_env_file=None)

    assert s.app_env == "dev"
    assert s.log_level == "INFO"
    assert s.api_host == "127.0.0.1"
    assert s.branch_timeout_s == 5.0


def test_reads_prefixed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HELIO_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("HELIO_BRANCH_TIMEOUT_S", "2.5")

    s = Settings(_env_file=None)

    assert s.log_level == "DEBUG"
    assert s.branch_timeout_s == 2.5


def test_ignores_unprefixed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    assert Settings(_env_file=None).log_level == "INFO"


def test_cors_origins_parses_json_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HELIO_CORS_ORIGINS", '["https://a.vn"]')

    assert Settings(_env_file=None).cors_origins == ["https://a.vn"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("HELIO_LOG_LEVEL", "LOUD"),
        ("HELIO_APP_ENV", "staging"),
        ("HELIO_BRANCH_TIMEOUT_S", "0"),
        ("HELIO_API_PORT", "70000"),
    ],
)
def test_invalid_values_are_rejected(monkeypatch: pytest.MonkeyPatch, key: str, value: str) -> None:
    monkeypatch.setenv(key, value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_every_setting_is_documented_in_env_example() -> None:
    from pathlib import Path

    example = (Path(__file__).resolve().parents[5] / ".env.example").read_text(encoding="utf-8")
    missing = [
        f"HELIO_{name.upper()}"
        for name in Settings.model_fields
        if f"HELIO_{name.upper()}=" not in example
    ]
    assert missing == []


def test_empty_values_mean_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    # `.env.example` ships `HELIO_ARTIFACTS_DIR=`; an empty path must not become "." (cwd).
    monkeypatch.setenv("HELIO_ARTIFACTS_DIR", "")
    monkeypatch.setenv("HELIO_LLM_MODEL", "")
    monkeypatch.setenv("HELIO_BRANCH_TIMEOUT_S", "")

    s = Settings(_env_file=None)

    assert s.artifacts_dir is None
    assert s.llm_model is None
    assert s.branch_timeout_s == 5.0
