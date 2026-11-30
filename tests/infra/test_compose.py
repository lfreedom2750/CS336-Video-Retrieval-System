"""P0.9: Docker Compose: API only, ports on 127.0.0.1 only, no local DB (ADR-001), hardening."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
COMPOSE = REPO / "infra" / "docker-compose.yml"


def services() -> dict[str, Any]:
    data = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    result: dict[str, Any] = data["services"]
    return result


def test_only_api_service_no_local_database() -> None:
    assert set(services()) == {"api"}


def test_every_published_port_binds_loopback_only() -> None:
    for name, svc in services().items():
        for port in svc.get("ports", []):
            assert isinstance(port, str), f"{name}: use the string form 'IP:host:container'"
            assert port.startswith("127.0.0.1:"), f"{name}: port {port} exposed beyond localhost"


def test_api_container_is_hardened() -> None:
    api = services()["api"]

    assert api["read_only"] is True
    assert api["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in api["security_opt"]
    assert "healthcheck" in api or "HEALTHCHECK" in (REPO / "infra/Dockerfile").read_text()


def test_dockerignore_excludes_everything_by_default() -> None:
    lines = [
        line.strip()
        for line in (REPO / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]

    assert lines[0] == "*"
    assert not any(line.startswith("!") and ".env" in line for line in lines)
