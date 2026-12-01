"""Synthetic test clips written with PyAV: solid-colour "shots" with known boundaries."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest

COLOURS = {
    "red": (220, 30, 30),
    "blue": (30, 40, 220),
    "green": (30, 200, 60),
    "white": (240, 240, 240),
}


def write_clip(
    path: Path,
    shots: list[tuple[str, int]],
    rate: Fraction = Fraction(25),
    codec: str = "libx264",
    size: tuple[int, int] = (320, 180),
) -> Path:
    """`shots` is a list of (colour, frame count); a moving square keeps frames distinct."""
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    with av.open(str(path), mode="w") as container:
        stream: Any = container.add_stream(codec, rate=rate)  # VideoStream for video codecs
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        if codec == "libsvtav1":
            stream.options = {"preset": "10"}
        index = 0
        for colour, count in shots:
            for _ in range(count):
                img = np.zeros((height, width, 3), dtype=np.uint8)
                img[:] = COLOURS[colour]
                x = (index * 4) % (width - 20)
                img[10:30, x : x + 20] = 0
                frame = av.VideoFrame.from_ndarray(img, format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
                index += 1
        for packet in stream.encode():
            container.mux(packet)
    return path


@pytest.fixture
def clip_writer() -> object:
    """Fixture form of `write_clip` (test modules cannot import each other in importlib mode)."""
    return write_clip
