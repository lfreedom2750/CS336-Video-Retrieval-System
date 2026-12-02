"""Shot detection without a model: colour-histogram distance between consecutive frames.

Fallback for CPU-only runs and tests; the production detector is TransNetV2 (`heliosearch_models`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

BINS = 8  # per channel -> 512-bin RGB histogram


def _histograms(frames: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    quantised = (frames.astype(np.uint16) * BINS // 256).reshape(len(frames), -1, 3)
    codes = quantised[..., 0] * BINS * BINS + quantised[..., 1] * BINS + quantised[..., 2]
    hist = np.stack([np.bincount(c, minlength=BINS**3) for c in codes]).astype(np.float64)
    hist /= hist.sum(axis=1, keepdims=True)
    return hist


def boundaries_to_shots(cut_before: list[int], n_frames: int) -> list[tuple[int, int]]:
    """Frame indices where a new shot starts -> inclusive (first, last) ranges."""
    starts = [0, *sorted(i for i in set(cut_before) if 0 < i < n_frames)]
    ends = [s - 1 for s in starts[1:]] + [n_frames - 1]
    return list(zip(starts, ends, strict=True))


class HistogramShotDetector:
    name = "histogram"

    def __init__(self, threshold: float = 0.5, min_shot_frames: int = 5) -> None:
        self.threshold = threshold
        self.min_shot_frames = min_shot_frames

    def detect(self, frames: Any) -> list[tuple[int, int]]:
        arr = np.asarray(frames)
        if len(arr) == 0:
            return []
        hist = _histograms(arr)
        distance = 0.5 * np.abs(np.diff(hist, axis=0)).sum(axis=1)  # 0 = same, 1 = disjoint
        cuts: list[int] = []
        for i, d in enumerate(distance, start=1):
            if d > self.threshold and (not cuts or i - cuts[-1] >= self.min_shot_frames):
                cuts.append(i)
        return boundaries_to_shots(cuts, len(arr))
