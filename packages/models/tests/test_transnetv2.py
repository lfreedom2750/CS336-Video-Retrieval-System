"""TransNetV2 shot detector (spec 8.8 step 2); the `model` test needs torch + bundled weights."""

from __future__ import annotations

import numpy as np
import pytest

from heliosearch_models.transnetv2 import TransNetV2ShotDetector, scenes_to_shots


def test_scenes_to_shots_covers_every_frame() -> None:
    # TransNetV2 leaves transition frames out of its scenes; the contract needs full coverage.
    assert scenes_to_shots(np.array([[0, 9], [12, 20], [21, 29]]), 30) == [
        (0, 11),
        (12, 20),
        (21, 29),
    ]
    assert scenes_to_shots(np.array([[3, 9]]), 10) == [(0, 9)]
    assert scenes_to_shots(np.zeros((0, 2), dtype=int), 0) == []


@pytest.mark.model
def test_detects_hard_cuts_between_colour_blocks() -> None:
    rng = np.random.default_rng(0)
    blocks = []
    for colour in [(220, 30, 30), (30, 40, 220), (30, 200, 60)]:
        block = np.empty((60, 27, 48, 3), dtype=np.uint8)
        block[:] = colour
        noise = rng.integers(0, 12, size=block.shape, dtype=np.uint8)
        blocks.append(block - noise)
    frames = np.concatenate(blocks)

    shots = TransNetV2ShotDetector(device="cpu").detect(frames)

    starts = [first for first, _ in shots]
    assert len(shots) == 3
    assert abs(starts[1] - 60) <= 1
    assert abs(starts[2] - 120) <= 1
    assert shots[-1][1] == 179
