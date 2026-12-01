"""Typed settings read from HELIO_-prefixed environment variables (spec 10).

Every field here must be listed in `.env.example`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="HELIO_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # `NAME=` (as in .env.example) means unset, not "" or "."
        extra="ignore",
    )

    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    branch_timeout_s: float = Field(default=5.0, gt=0, le=60)

    # G2a search over local pipeline artifacts (P2a.8, P2a.9); search routes answer 503 until set.
    artifacts_dir: Path | None = None
    artifacts_version: str = "1"
    beit3_dir: Path | None = None
    model_device: str = "cpu"
    nltk_data: Path | None = None
    # Every call to an AI-model API goes through OpenRouter (ADR-009).
    query_translation: Literal["openrouter", "none"] = "openrouter"
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str | None = None  # pinned OpenRouter model id, e.g. vendor/model
    # Where keyframe vectors are searched (P2a.5): local artifacts (exact) or Zilliz (HNSW).
    # Images and the frame context still come from HELIO_ARTIFACTS_DIR in G2a (ADR-005).
    keyframe_index: Literal["local", "zilliz"] = "local"
    zilliz_uri: str | None = None
    zilliz_token: SecretStr | None = None  # read-only serving user (P0.10)
    zilliz_collection: str = "keyframes"
