"""P0.12: gitleaks runs as a pre-commit hook on staged changes; CI scans in its own job.

Spec 10; AGENTS.md (secrets).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]


def load(path: Path) -> dict[Any, Any]:
    data: dict[Any, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data


def precommit_hooks() -> dict[str, dict[str, Any]]:
    config = load(REPO / ".pre-commit-config.yaml")
    return {hook["id"]: hook for repo in config["repos"] for hook in repo["hooks"]}


def test_gitleaks_hook_scans_staged_changes_with_redaction() -> None:
    hook = precommit_hooks().get("gitleaks")

    assert hook is not None, "pre-commit has no gitleaks hook"
    entry = hook["entry"]
    assert entry.startswith("gitleaks git ")
    assert "--pre-commit" in entry
    assert "--staged" in entry
    assert "--redact" in entry  # never print the secret value
    assert hook["language"] == "system"  # pinned, checksum-verified binary on PATH
    assert hook["pass_filenames"] is False
    assert hook.get("always_run") is True  # also runs when only non-code files are staged


def test_ci_skips_the_hook_because_a_dedicated_job_scans_commits() -> None:
    ci = load(REPO / ".github" / "workflows" / "ci.yml")
    quality = ci["jobs"]["quality"]
    precommit_steps = [s for s in quality["steps"] if "pre-commit run" in s.get("run", "")]

    assert len(precommit_steps) == 1
    skipped = precommit_steps[0].get("env", {}).get("SKIP", "").split(",")
    assert "gitleaks" in skipped
    assert "gitleaks git" in "\n".join(s.get("run", "") for s in ci["jobs"]["gitleaks"]["steps"])
