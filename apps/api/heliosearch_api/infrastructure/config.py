"""Typed settings read from HELIO_-prefixed environment variables (spec 10).

Every field here must be listed in `.env.example`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="HELIO_",
        env_file=".env",
        env_file_encoding="utf-8",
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
    translate_queries: bool = True
