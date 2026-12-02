"""Ports of the pipeline application layer; adapters live in infrastructure."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol


class Workspace(Protocol):
    """Scratch directory of one video while its stages run; becomes the artifact on commit."""

    video_id: str
    version: str

    def path_for(self, name: str) -> str:
        """Local path for an output file; `name` must stay inside the workspace."""
        ...

    def write_json(self, name: str, data: Any) -> None: ...


class ShotDetector(Protocol):
    """Shot boundaries from small RGB frames (spec 8.8 step 2; TransNetV2 input is 48x27)."""

    name: str

    def detect(self, frames: Any) -> list[tuple[int, int]]:
        """`frames` is an array [N, 27, 48, 3] of uint8. Returns inclusive (first, last) frame
        index pairs that cover every frame once, in order."""
        ...


class ImageEmbedder(Protocol):
    """Batch image embedding (spec 8.8 step 3; BEiT-3 in G2a)."""

    dimension: int

    def encode_images(self, images: Any) -> Any:
        """Sequence of PIL images -> float array [N, dimension], L2-normalised."""
        ...


class ArtifactStore(Protocol):
    """Artifacts per video and pipeline version (spec 3.5): written once, never edited in place."""

    def exists(self, video_id: str, version: str) -> bool: ...

    def open_workspace(self, video_id: str, version: str) -> Workspace: ...

    def commit(self, workspace: Workspace, manifest: Mapping[str, Any], replace: bool) -> None:
        """Adds file checksums to the manifest, writes it, publishes the artifact atomically."""
        ...

    def discard(self, workspace: Workspace) -> None: ...


class KeyframeIndexWriter(Protocol):
    """Publishes finished keyframe artifacts to the serving index (Zilliz `keyframes`, ADR-002).

    Idempotent per video (S14): a reload replaces that video's rows and removes stale ones.
    """

    def prepare(self, first_artifact: str) -> tuple[bool, int]:
        """Creates the collection when missing, sized from the first artifact.
        Returns (created, vector dimension); raises when an existing schema does not match."""
        ...

    def load(self, artifact: str) -> tuple[int, int]:
        """Loads one video's artifact directory. Returns (rows upserted, stale rows deleted)."""
        ...
