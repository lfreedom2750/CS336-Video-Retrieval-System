"""P0.9 / P2a.12: Docker Compose: API + web, ports on 127.0.0.1 only, no local DB (ADR-001),
hardening, read-only data mounts, no loader credentials in the serving container."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
COMPOSE = REPO / "infra" / "docker-compose.yml"


def services() -> dict[str, Any]:
    data = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    result: dict[str, Any] = data["services"]
    return result


def test_api_and_web_only_no_local_database() -> None:
    assert set(services()) == {"api", "web"}


def test_every_published_port_binds_loopback_only() -> None:
    for name, svc in services().items():
        for port in svc.get("ports", []):
            assert isinstance(port, str), f"{name}: use the string form 'IP:host:container'"
            assert port.startswith("127.0.0.1:"), f"{name}: port {port} exposed beyond localhost"


@pytest.mark.parametrize("name", ["api", "web"])
def test_containers_are_hardened(name: str) -> None:
    service = services()[name]
    assert service["read_only"] is True
    assert service["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in service["security_opt"]


def test_data_mounts_are_read_only() -> None:
    for name, service in services().items():
        for volume in service.get("volumes", []):
            assert volume.endswith(":ro"), f"{name}: {volume} must be read-only"


def test_serving_container_gets_no_loader_credentials() -> None:
    assert services()["api"]["environment"]["HELIO_ZILLIZ_LOADER_TOKEN"] == ""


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
