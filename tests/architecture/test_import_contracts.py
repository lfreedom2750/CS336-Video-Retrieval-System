"""P0.7: import-linter must block every layer-boundary violation (spec 5.3).

Each case copies the workspace packages to a temp directory, plants one violating
import and runs `lint-imports` with the repo's real config: it must fail. The last
case runs on the real tree: it must pass.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PACKAGE_DIRS = {
    "heliosearch_core": REPO / "packages/core/heliosearch_core",
    "heliosearch_models": REPO / "packages/models/heliosearch_models",
    "heliosearch_api": REPO / "apps/api/heliosearch_api",
    "heliosearch_pipeline": REPO / "apps/pipeline/heliosearch_pipeline",
    "heliosearch_eval": REPO / "eval/heliosearch_eval",
}


def run_lint_imports(python_path: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if python_path is not None:
        env["PYTHONPATH"] = str(python_path)
    return subprocess.run(  # noqa: S603 - fixed command, no external input
        [
            sys.executable,
            "-c",
            "from importlinter.cli import lint_imports_command; lint_imports_command()",
            "--config",
            str(REPO / "pyproject.toml"),
            "--no-cache",
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("module_path", "bad_import"),
    [
        ("heliosearch_core/domain/bad.py", "import fastapi"),
        ("heliosearch_core/domain/bad.py", "import pydantic"),
        ("heliosearch_core/ports/bad.py", "import heliosearch_api"),
        ("heliosearch_api/application/bad.py", "import heliosearch_api.infrastructure"),
        ("heliosearch_api/application/bad.py", "import heliosearch_api.presentation"),
        ("heliosearch_api/application/bad.py", "import pymilvus"),
        ("heliosearch_api/application/bad.py", "import torch"),
        ("heliosearch_api/application/bad.py", "from google import genai"),
        ("heliosearch_api/application/search/bad.py", "import fastapi"),
        ("heliosearch_api/application/common/bad.py", "import heliosearch_api.infrastructure"),
        ("heliosearch_api/presentation/http/bad.py", "import heliosearch_api.infrastructure"),
        (
            "heliosearch_api/presentation/http/routes/bad.py",
            "import heliosearch_api.infrastructure",
        ),
        ("heliosearch_api/infrastructure/zilliz/bad.py", "import heliosearch_api.presentation"),
        ("heliosearch_api/infrastructure/bad.py", "import heliosearch_api.bootstrap"),
        ("heliosearch_pipeline/application/bad.py", "import pymongo"),
        ("heliosearch_pipeline/application/load/bad.py", "import pymilvus"),
        ("heliosearch_pipeline/application/bad.py", "import heliosearch_pipeline.infrastructure"),
        ("heliosearch_api/infrastructure/bad.py", "import heliosearch_pipeline"),
        ("heliosearch_eval/bad.py", "import heliosearch_core"),
        ("heliosearch_eval/bad.py", "import heliosearch_api"),
    ],
)
def test_violation_is_rejected(tmp_path: Path, module_path: str, bad_import: str) -> None:
    for name, src in PACKAGE_DIRS.items():
        shutil.copytree(src, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / module_path).write_text(bad_import + "\n", encoding="utf-8")

    result = run_lint_imports(python_path=tmp_path)

    assert result.returncode != 0, result.stdout + result.stderr
    assert "BROKEN" in result.stdout, result.stdout + result.stderr


def test_real_tree_passes() -> None:
    result = run_lint_imports()

    assert result.returncode == 0, result.stdout + result.stderr
    assert "BROKEN" not in result.stdout
