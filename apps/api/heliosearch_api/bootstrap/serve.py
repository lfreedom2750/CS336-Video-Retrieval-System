"""API entrypoint: `python -m heliosearch_api.bootstrap.serve`.

uvicorn does not configure logging itself (`log_config=None`), so every line goes through the
JSON handler; uvicorn's access log is off because it records the query string.
TraceIdMiddleware logs requests instead.
"""

from __future__ import annotations

from typing import Any

import uvicorn

from heliosearch_api.infrastructure.config import Settings
from heliosearch_api.infrastructure.logging import configure_logging


def uvicorn_options(settings: Settings) -> dict[str, Any]:
    return {
        "host": settings.api_host,
        "port": settings.api_port,
        "factory": True,
        "log_config": None,
        "access_log": False,
    }


def main() -> None:
    settings = Settings()
    configure_logging(settings.log_level)
    uvicorn.run("heliosearch_api.bootstrap.app:create_app", **uvicorn_options(settings))


if __name__ == "__main__":
    main()
