"""P0.9: API entrypoint: every log line (uvicorn included) is JSON, no raw access log."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from heliosearch_api.bootstrap.serve import uvicorn_options
from heliosearch_api.infrastructure.config import Settings


def test_uvicorn_options_follow_settings_and_disable_uvicorn_logging() -> None:
    opts = uvicorn_options(Settings(_env_file=None, api_host="0.0.0.0", api_port=9001))  # noqa: S104

    assert opts["host"] == "0.0.0.0"  # noqa: S104
    assert opts["port"] == 9001
    assert opts["factory"] is True
    assert opts["log_config"] is None
    assert opts["access_log"] is False


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_running_server_writes_only_json_lines(tmp_path: Path) -> None:
    port = _free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith("HELIO_")} | {
        "HELIO_API_PORT": str(port),
        "PYTHONUNBUFFERED": "1",
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "heliosearch_api.bootstrap.serve"],
        env=env,
        cwd=tmp_path,  # outside the repo: the developer's .env must not configure this server
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/healthz?q=cau-hoi", timeout=1
                ) as r:
                    assert r.status == 200
                    break
            except OSError:
                if time.monotonic() > deadline or proc.poll() is not None:
                    raise
                time.sleep(0.2)
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=15)

    lines = [line for line in out.splitlines() if line.strip()]
    assert lines, "server wrote no log lines"
    records = [json.loads(line) for line in lines]  # every line must be JSON
    assert any(rec["message"] == "http.request" for rec in records)
    assert "cau-hoi" not in out
