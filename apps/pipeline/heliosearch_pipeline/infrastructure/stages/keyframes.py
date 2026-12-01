"""Stage `keyframes`: decode, detect shots, pick 1-2 keyframes per shot (spec 8.8 step 2, 3.5).

Pass 1 decodes every frame at 48x27 (detector input) and records its timestamp in ms from the
frame's own pts, relative to the first frame (ADR-003; Q6: never a rounded FPS). Pass 2 decodes
again and keeps only the chosen frames at full size, saved as WebP with the long side <= max_side.
Writes shots.parquet, keyframes.parquet, decode.json and keyframes/<keyframe_id>.webp.
Decoding failures (corrupt file, unsupported codec - Q5) raise StageError("keyframes", ...).
"""

from __future__ import annotations

import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from PIL import Image

from heliosearch_core.domain.ids import keyframe_id, shot_id
from heliosearch_core.domain.time import frame_to_ms, parse_frame_rate
from heliosearch_pipeline.application.ports import ShotDetector
from heliosearch_pipeline.application.stages import StageError, VideoContext

STAGE = "keyframes"
SMALL = (48, 27)
DUPLICATE_HAMMING = 6

SHOTS_SCHEMA = pa.schema([
    ("shot_id", pa.string()), ("start_ms", pa.int64()), ("end_ms", pa.int64()),
    ("shot_type", pa.string()),
])  # fmt: skip
KEYFRAMES_SCHEMA = pa.schema([
    ("keyframe_id", pa.string()), ("shot_id", pa.string()), ("timestamp_ms", pa.int64()),
    ("objects", pa.list_(pa.string())), ("object_counts", pa.string()), ("image_key", pa.string()),
])  # fmt: skip


def _ms(value: Fraction) -> int:
    return int(value * 1000 + Fraction(1, 2))


def decode_small_frames(
    path: Path, fallback_rate: str | None = None
) -> tuple[np.ndarray[Any, Any], list[int], dict[str, Any]]:
    """All frames at 48x27 RGB, their start times in ms, and stream facts."""
    small: list[np.ndarray[Any, Any]] = []
    times: list[int] = []
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise StageError(STAGE, "NoVideoStream")
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            rate = parse_frame_rate(fallback_rate) if fallback_rate else None
            first_pts: int | None = None
            for index, frame in enumerate(container.decode(stream)):
                if frame.pts is not None and frame.time_base is not None:
                    first_pts = frame.pts if first_pts is None else first_pts
                    times.append(_ms(Fraction(frame.pts - first_pts) * frame.time_base))
                elif rate is not None:
                    times.append(frame_to_ms(index, rate))
                else:
                    raise StageError(STAGE, "NoTimestamp", f"frame {index}")
                small.append(
                    frame.reformat(width=SMALL[0], height=SMALL[1], format="rgb24").to_ndarray()
                )
            info = {
                "codec": stream.codec_context.codec.canonical_name,  # family, as ffprobe
                "decoder": stream.codec_context.name,
                "width": stream.codec_context.width,
                "height": stream.codec_context.height,
                "time_base": str(stream.time_base),
                "frames": len(small),
            }
    except av.error.FFmpegError as exc:
        raise StageError(STAGE, "DecodeError", type(exc).__name__) from exc
    if not small:
        raise StageError(STAGE, "NoFrames")
    return np.stack(small), times, info


def dhash(image: Image.Image, size: int = 8) -> int:
    """64-bit difference hash: near-duplicate frames have a small Hamming distance."""
    pixels = np.asarray(
        image.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR), dtype=np.int16
    )
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class KeyframeStage:
    name = STAGE
    version = "2"  # 2: decode.json carries timings_s

    def __init__(
        self,
        detector: ShotDetector,
        max_side: int = 640,
        second_after_ms: int = 4000,
        webp_quality: int = 80,
    ) -> None:
        self.detector = detector
        self.max_side = max_side
        self.second_after_ms = second_after_ms
        self.webp_quality = webp_quality

    def _end_ms(self, times: list[int], last: int, frame_ms: int) -> int:
        return times[last + 1] if last + 1 < len(times) else times[last] + frame_ms

    def run(self, ctx: VideoContext) -> None:
        video_id = ctx.source.video_id
        timings: dict[str, float] = {}
        clock = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal clock
            now = time.perf_counter()
            timings[name] = round(now - clock, 3)
            clock = now

        frames, times, info = decode_small_frames(Path(ctx.video_path), ctx.source.r_frame_rate)
        lap("decode_small")
        shots = self.detector.detect(frames)
        lap("detect_shots")
        frame_ms = times[1] - times[0] if len(times) > 1 else 0

        shot_rows: list[dict[str, Any]] = []
        wanted: dict[int, tuple[str, bool]] = {}  # frame index -> (shot_id, is_second)
        for number, (first, last) in enumerate(shots, start=1):
            sid = shot_id(video_id, number)
            start_ms, end_ms = times[first], self._end_ms(times, last, frame_ms)
            shot_rows.append(
                {"shot_id": sid, "start_ms": start_ms, "end_ms": end_ms, "shot_type": None}
            )
            wanted[(first + last) // 2] = (sid, False)
            if end_ms - start_ms > self.second_after_ms:
                wanted.setdefault(first + 3 * (last - first) // 4, (sid, True))

        images = self._grab(Path(ctx.video_path), set(wanted))
        lap("decode_keyframes")
        kept: list[dict[str, Any]] = []
        hashes: dict[str, int] = {}
        for index in sorted(wanted):
            sid, is_second = wanted[index]
            image = images[index]
            h = dhash(image)
            if is_second and sid in hashes and hamming(h, hashes[sid]) <= DUPLICATE_HAMMING:
                continue
            hashes.setdefault(sid, h)
            kid = keyframe_id(video_id, times[index])
            key = f"keyframes/{kid}.webp"
            image.thumbnail((self.max_side, self.max_side), Image.Resampling.LANCZOS)
            image.save(ctx.workspace.path_for(key), format="WEBP", quality=self.webp_quality)
            kept.append({"keyframe_id": kid, "shot_id": sid, "timestamp_ms": times[index],
                         "objects": [], "object_counts": None, "image_key": key})  # fmt: skip
        lap("save_images")

        pq.write_table(
            pa.Table.from_pylist(shot_rows, schema=SHOTS_SCHEMA),
            ctx.workspace.path_for("shots.parquet"),
        )
        pq.write_table(
            pa.Table.from_pylist(kept, schema=KEYFRAMES_SCHEMA),
            ctx.workspace.path_for("keyframes.parquet"),
        )
        lap("write_tables")
        decode = {
            **info,
            "shot_detector": self.detector.name,
            "shots": len(shot_rows),
            "keyframes": len(kept),
            "timings_s": timings,  # wall-clock seconds per step of this stage
        }
        ctx.workspace.write_json("decode.json", decode)
        ctx.outputs["decode"] = decode
        ctx.outputs["keyframes"] = [k["keyframe_id"] for k in kept]

    def _grab(self, path: Path, indices: set[int]) -> dict[int, Image.Image]:
        found: dict[int, Image.Image] = {}
        try:
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                for index, frame in enumerate(container.decode(stream)):
                    if index in indices:
                        found[index] = frame.to_image()  # type: ignore[no-untyped-call]
                        if len(found) == len(indices):
                            break
        except av.error.FFmpegError as exc:
            raise StageError(STAGE, "DecodeError", type(exc).__name__) from exc
        missing = indices - set(found)
        if missing:
            raise StageError(
                STAGE, "FrameCountChanged", f"{len(missing)} frames not found on the second pass"
            )
        return found
