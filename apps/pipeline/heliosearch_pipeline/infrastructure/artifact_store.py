"""Artifacts on the local disk: <root>/<video_id>/v<version>/ (spec 3.5).

Stages write into a hidden temporary directory under <root>; commit checksums every file, writes
manifest.json and renames the directory into place, so a reader never sees a partial artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from heliosearch_pipeline.application.ports import Workspace

MANIFEST = "manifest.json"


class LocalWorkspace:
    def __init__(self, root: Path, video_id: str, version: str) -> None:
        self.root = root
        self.video_id = video_id
        self.version = version

    def path_for(self, name: str) -> str:
        target = (self.root / name).resolve()
        if not target.is_relative_to(self.root.resolve()) or target == self.root.resolve():
            raise ValueError(f"output {name!r} must stay inside the workspace")
        target.parent.mkdir(parents=True, exist_ok=True)
        return str(target)

    def write_json(self, name: str, data: Any) -> None:
        Path(self.path_for(name)).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


class LocalArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def final_dir(self, video_id: str, version: str) -> Path:
        return self.root / video_id / f"v{version}"

    def exists(self, video_id: str, version: str) -> bool:
        return (self.final_dir(video_id, version) / MANIFEST).is_file()

    def open_workspace(self, video_id: str, version: str) -> LocalWorkspace:
        tmp = self.root / f".tmp-{video_id}-v{version}-{uuid.uuid4().hex[:8]}"
        tmp.mkdir(parents=True)
        return LocalWorkspace(tmp, video_id, version)

    def _local(self, workspace: Workspace) -> LocalWorkspace:
        if not isinstance(workspace, LocalWorkspace):
            raise TypeError("LocalArtifactStore only handles its own workspaces")
        return workspace

    def commit(self, workspace: Workspace, manifest: Mapping[str, Any], replace: bool) -> None:
        ws = self._local(workspace)
        files = {
            p.relative_to(ws.root).as_posix(): _sha256(p)
            for p in sorted(ws.root.rglob("*"))
            if p.is_file() and p.name != MANIFEST
        }
        ws.write_json(MANIFEST, {**manifest, "files": files})
        final = self.final_dir(ws.video_id, ws.version)
        if final.exists():
            if not replace:
                raise FileExistsError(f"artifact {ws.video_id} v{ws.version} already exists")
            shutil.rmtree(final)
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(ws.root, final)

    def discard(self, workspace: Workspace) -> None:
        shutil.rmtree(self._local(workspace).root, ignore_errors=False)
