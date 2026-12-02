"""P0.12: CI workflow: actions pinned by SHA, least privilege, every gate present.

Spec 10; process section 11.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((REPO / ".github" / "workflows").glob("*.yml"))
SHA_PIN = re.compile(r"^[\w.-]+/[\w.-]+(/[\w./-]+)?@[0-9a-f]{40}$")


def load(path: Path) -> dict[Any, Any]:
    data: dict[Any, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data


def steps(wf: dict[Any, Any]) -> list[dict[str, Any]]:
    return [s for job in wf["jobs"].values() for s in job.get("steps", [])]


def ci() -> dict[Any, Any]:
    return load(REPO / ".github" / "workflows" / "ci.yml")


def test_ci_workflow_exists() -> None:
    assert (REPO / ".github" / "workflows" / "ci.yml") in WORKFLOWS


def test_every_action_is_pinned_to_a_commit_sha() -> None:
    for path in WORKFLOWS:
        for step in steps(load(path)):
            if "uses" in step:
                assert SHA_PIN.match(step["uses"]), f"{path.name}: {step['uses']} not SHA-pinned"


def test_default_token_permissions_are_read_only() -> None:
    for path in WORKFLOWS:
        wf = load(path)
        assert wf.get("permissions") == {"contents": "read"}, path.name
        for name, job in wf["jobs"].items():
            assert job.get("permissions", {"contents": "read"}) == {"contents": "read"}, name


def test_no_pull_request_target_trigger() -> None:
    for path in WORKFLOWS:
        wf = load(path)
        triggers = wf.get(True, wf.get("on"))  # YAML 1.1 reads the `on` key as True
        assert isinstance(triggers, dict), path.name
        assert "pull_request_target" not in triggers, path.name


def test_checkout_does_not_persist_credentials() -> None:
    for path in WORKFLOWS:
        for step in steps(load(path)):
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step.get("with", {}).get("persist-credentials") is False, path.name


def test_ci_runs_all_g0_gates() -> None:
    commands = "\n".join(s.get("run", "") for s in steps(ci()))

    assert "uv sync --frozen" in commands
    assert "pre-commit run --all-files" in commands  # ruff, mypy, import-linter, hygiene
    assert "lint-imports" in commands
    assert "pytest" in commands
    assert "gitleaks git" in commands
    assert "sha256sum --check" in commands  # the gitleaks binary is checksum-verified
    assert "scripts/checks/db_permissions.py" in commands
    assert "docker build" in commands
