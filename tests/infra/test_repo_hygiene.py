"""The repository holds source, docs and config only: no editor settings, tool caches,
build output or leftover duplicates of the legacy UI (spec H7).

Secrets and Python bytecode are covered by tests/security/test_no_secrets_in_repo.py.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

MUST_NOT_BE_TRACKED: dict[str, re.Pattern[str]] = {
    "editor settings": re.compile(r"(^|/)(\.vscode|\.idea)/|(^|/)(\.DS_Store|Thumbs\.db)$"),
    "local agent settings": re.compile(r"(^|/)\.claude/settings\.local\.json$"),
    "tool cache": re.compile(r"(^|/)\.[a-z_]+_cache/|(^|/)\.coverage$|(^|/)htmlcov/"),
    "build output": re.compile(r"(^|/)(dist|build)/|\.egg-info/"),
    # Older copies of the legacy UI at the repo root (H7); the UI lives in apps/web (P2a.10).
    "legacy UI duplicate": re.compile(r"^(index\.html|script\.js|style\.css|object_list\.csv)$"),
    # The AIC demo (backend/, fe/, requirements.txt) was replaced by apps/api and apps/web (P2a.10).
    "legacy demo code": re.compile(r"^(backend|fe)/|^requirements\.txt$"),
    # Docs are Markdown only; Office/PDF exports drift from their source (repo cleanup).
    "document export": re.compile(r"^docs/.*\.(docx|pdf|pptx)$"),
    # Data files belong under docs/data/ (or outside git), not at the repo root.
    "root data file": re.compile(r"^[^/]+\.(csv|jsonl|parquet)$"),
}

# Paths a developer machine creates; .gitignore must keep them out of `git add -A`.
LOCAL_ARTIFACTS = [
    ".vscode/settings.json",
    ".idea/workspace.xml",
    ".DS_Store",
    ".claude/settings.local.json",
    ".import_linter_cache/data.json",
    "htmlcov/index.html",
    "dist/heliosearch_api-0.1.0.tar.gz",
    "apps/api/heliosearch_api.egg-info/PKG-INFO",
    "build/lib/x.py",
]


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed command, no external input
        ["git", *args],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )


def _offenders(paths: list[str]) -> list[str]:
    return [
        f"{path} ({label})"
        for path in paths
        for label, pattern in MUST_NOT_BE_TRACKED.items()
        if pattern.search(path)
    ]


@pytest.mark.parametrize(
    "path",
    [
        ".vscode/settings.json",
        "apps/web/.idea/misc.xml",
        ".DS_Store",
        ".claude/settings.local.json",
        ".mypy_cache/3.11/x.json",
        ".import_linter_cache/x.json",
        ".coverage",
        "dist/x.whl",
        "packages/core/heliosearch_core.egg-info/PKG-INFO",
        "index.html",
        "object_list.csv",
        "backend/main.py",
        "fe/script.js",
        "requirements.txt",
        "docs/QUY_TRINH_XAY_DUNG_PROJECT.pdf",
        "docs/QUY_TRINH_XAY_DUNG_PROJECT.docx",
        "videos_fps.csv",
    ],
)
def test_matcher_flags_unwanted_paths(path: str) -> None:
    assert _offenders([path]) != []


@pytest.mark.parametrize(
    "path",
    [
        "apps/web/index.html",
        "apps/web/object_list.csv",
        "apps/api/heliosearch_api/infrastructure/config.py",
        ".claude/skills/clean-architecture/SKILL.md",
        "docs/build_notes.md",
        "infra/Dockerfile",
        "docs/data/legacy/videos_fps.csv",
        "docs/data/manifest/video_manifest.jsonl",
    ],
)
def test_matcher_allows_project_files(path: str) -> None:
    assert _offenders([path]) == []


def test_no_unwanted_file_is_tracked() -> None:
    tracked = _git("ls-files").stdout.splitlines()
    assert _offenders(tracked) == []


@pytest.mark.parametrize("path", LOCAL_ARTIFACTS)
def test_gitignore_keeps_local_artifacts_out(path: str) -> None:
    result = _git("check-ignore", "--no-index", "-q", path)
    assert result.returncode == 0, f"{path} is not ignored by .gitignore"
