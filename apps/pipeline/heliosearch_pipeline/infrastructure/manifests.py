"""Read the P1.1b video manifests (JSONL) and resolve source paths."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ManifestError(ValueError):
    """A manifest file is missing or malformed."""


def read_manifest(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ManifestError(f"cannot read manifest {path} ({type(exc).__name__})") from exc
    rows = []
    for n, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"{path}:{n}: invalid JSON") from exc
        if not isinstance(row, dict) or "relative_path" not in row or "size_bytes" not in row:
            raise ManifestError(f"{path}:{n}: not a video manifest record")
        rows.append(row)
    return rows
