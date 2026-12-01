"""TransNetV2 shot boundary detection (MIT; weights bundled with `transnetv2-pytorch` 1.0.5).

Inference only. Input: uint8 frames [N, 27, 48, 3]; output: inclusive (first, last) frame index
pairs covering every frame (the pipeline ShotDetector contract).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def scenes_to_shots(scenes: np.ndarray[Any, Any], n_frames: int) -> list[tuple[int, int]]:
    """TransNetV2 scenes skip transition frames; turn scene starts into a full partition."""
    if n_frames == 0:
        return []
    # The first scene absorbs leading transition frames; later scenes start where TransNetV2 says.
    later = sorted({int(s) for s, _ in scenes[1:] if 0 < int(s) < n_frames})
    starts = [0, *later]
    ends = [s - 1 for s in starts[1:]] + [n_frames - 1]
    return list(zip(starts, ends, strict=True))


class TransNetV2ShotDetector:
    name = "transnetv2"

    def __init__(self, device: str = "cpu", threshold: float = 0.5) -> None:
        # heavy (torch + weights): import on use; the package ships no type hints
        from transnetv2_pytorch import TransNetV2  # type: ignore[import-untyped]

        self._cls = TransNetV2
        self._model = TransNetV2(device=device)
        self.threshold = threshold

    def detect(self, frames: Any) -> list[tuple[int, int]]:
        import torch

        arr = np.ascontiguousarray(frames, dtype=np.uint8)
        if len(arr) == 0:
            return []
        video = torch.from_numpy(arr).to(self._model.device)
        with torch.no_grad():
            single, _ = self._model.predict_frames(video, quiet=True)
        scenes = self._cls.predictions_to_scenes(single.cpu().numpy(), self.threshold)
        return scenes_to_shots(scenes, len(arr))
