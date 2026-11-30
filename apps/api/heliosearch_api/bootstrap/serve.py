"""Entrypoint chạy API: `python -m heliosearch_api.bootstrap.serve`.

uvicorn không tự cấu hình logging (`log_config=None`) để mọi dòng đi qua handler JSON;
log truy cập của uvicorn tắt vì nó ghi cả query string — TraceIdMiddleware ghi thay.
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
