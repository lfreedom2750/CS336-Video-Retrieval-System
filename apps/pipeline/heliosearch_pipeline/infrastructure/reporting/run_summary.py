"""Measurements of a pipeline run from its artifacts and JSON log (P2a.3; ADR-002 condition 1, D4).

Per video: duration, frames, shots, keyframes, keyframes / minute, seconds per stage, bytes.
Totals and an estimate for the whole corpus (default 324.82 hours, docs/data/profiling.md).
Zilliz size per keyframe: 768-dim float16 vector + ~300 B of scalar fields, raw (no index).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

CORPUS_HOURS = 324.82
KEYFRAME_ROW_BYTES = 768 * 2 + 300


def _read_log(path: Path) -> tuple[dict[str, dict[str, float]], list[dict[str, str]]]:
    stages: dict[str, dict[str, float]] = defaultdict(dict)
    failures: list[dict[str, str]] = []
    if not path.is_file():
        return stages, failures
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # library output mixed into the log (e.g. encoder banners)
        if not isinstance(row, dict):
            continue
        if row.get("message") == "pipeline.stage.done":
            vid, stage = str(row["video_id"]), str(row["stage"])
            stages[vid][stage] = stages[vid].get(stage, 0.0) + float(row["duration_ms"]) / 1000
        elif row.get("message") == "pipeline.video.failed":
            failures.append({k: str(row[k]) for k in ("video_id", "stage", "error_type")})
    return stages, failures


def _bytes(final: Path) -> dict[str, int]:
    files = [p for p in final.rglob("*") if p.is_file()]
    return {
        "total": sum(p.stat().st_size for p in files),
        "keyframe_images": sum(p.stat().st_size for p in files if p.suffix == ".webp"),
        "image_vecs": sum(p.stat().st_size for p in files if p.name == "image_vecs.npy"),
    }


def summarize_run(
    artifacts: Path, log: Path, corpus_hours: float = CORPUS_HOURS, version: str = "1"
) -> dict[str, Any]:
    stage_times, failures = _read_log(log)
    videos: list[dict[str, Any]] = []
    for manifest_path in sorted(artifacts.glob(f"*/v{version}/manifest.json")):
        final = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        decode_path = final / "decode.json"
        decode = (
            json.loads(decode_path.read_text(encoding="utf-8")) if decode_path.is_file() else {}
        )
        minutes = (manifest["source"].get("duration_ms") or 0) / 60_000
        keyframes = int(decode.get("keyframes", 0))
        vid = manifest["video_id"]
        videos.append({
            "video_id": vid,
            "minutes": round(minutes, 3),
            "codec": decode.get("codec"),
            "frames": decode.get("frames"),
            "shots": decode.get("shots"),
            "keyframes": keyframes,
            "keyframes_per_min": round(keyframes / minutes, 3) if minutes else None,
            "stage_seconds": {k: round(v, 3) for k, v in stage_times.get(vid, {}).items()},
            "keyframes_breakdown_s": dict(decode.get("timings_s") or {}),
            "bytes": _bytes(final),
        })  # fmt: skip

    total_min = sum(v["minutes"] for v in videos)
    total_kf = sum(v["keyframes"] for v in videos)
    total_shots = sum(v["shots"] or 0 for v in videos)
    stage_totals: dict[str, float] = defaultdict(float)
    for v in videos:
        for stage, seconds in v["stage_seconds"].items():
            stage_totals[stage] += seconds
    bytes_totals: dict[str, int] = defaultdict(int)
    for v in videos:
        for key, value in v["bytes"].items():
            bytes_totals[key] += value
    timed = [v for v in videos if v["keyframes_breakdown_s"]]
    timed_min = sum(v["minutes"] for v in timed)
    step_seconds: dict[str, float] = defaultdict(float)
    for v in timed:
        for step, seconds in v["keyframes_breakdown_s"].items():
            step_seconds[step] += seconds
    step_total = sum(step_seconds.values())
    breakdown = {
        "video_minutes": round(timed_min, 3),
        "seconds": {k: round(t, 3) for k, t in step_seconds.items()},
        "seconds_per_video_minute": {k: round(t / timed_min, 3) for k, t in step_seconds.items()}
        if timed_min
        else {},
        "share": {k: round(t / step_total, 3) for k, t in step_seconds.items()}
        if step_total
        else {},
    }
    kf_per_min = total_kf / total_min if total_min else 0.0
    per_minute = {s: round(t / total_min, 3) for s, t in stage_totals.items()} if total_min else {}
    corpus_min = corpus_hours * 60
    corpus_kf = round(corpus_min * kf_per_min)
    return {
        "videos": videos,
        "failures": failures,
        "totals": {
            "videos": len(videos),
            "video_minutes": round(total_min, 3),
            "keyframes": total_kf,
            "keyframes_per_min": round(kf_per_min, 3),
            "shots_per_min": round(total_shots / total_min, 3) if total_min else 0.0,
            "stage_seconds": {s: round(t, 3) for s, t in stage_totals.items()},
            "seconds_per_video_minute": per_minute,
            "bytes": dict(bytes_totals),
            "keyframes_breakdown": breakdown,
        },
        "corpus_estimate": {
            "hours": corpus_hours,
            "keyframes": corpus_kf,
            "zilliz_keyframes_gb": round(corpus_kf * KEYFRAME_ROW_BYTES / 1e9, 3),
            "keyframe_images_gb": round(
                bytes_totals["keyframe_images"] / total_kf * corpus_kf / 1e9, 3
            )
            if total_kf
            else 0.0,
            "stage_hours": {s: round(corpus_min * r / 3600, 2) for s, r in per_minute.items()},
        },
    }


def render_markdown(summary: dict[str, Any]) -> str:
    t, est = summary["totals"], summary["corpus_estimate"]
    stages = sorted(t["stage_seconds"])
    out = [
        "# Pipeline run summary",
        "",
        f"Videos: {t['videos']} · video minutes: {t['video_minutes']} · "
        f"keyframes: {t['keyframes']} · "
        f"keyframes / min: {t['keyframes_per_min']} · shots / min: {t['shots_per_min']}",
        "",
        "| Video | Min | Codec | Shots | Keyframes | Keyframes / min | "
        + " | ".join(f"{s} (s)" for s in stages)
        + " |",
        "|---|---|---|---|---|---|" + "---|" * len(stages),
    ]
    for v in summary["videos"]:
        cells = [str(v["stage_seconds"].get(s, "-")) for s in stages]
        out.append(
            f"| {v['video_id']} | {v['minutes']} | {v['codec']} | {v['shots']} | "
            f"{v['keyframes']} | "
            f"{v['keyframes_per_min']} | " + " | ".join(cells) + " |"
        )
    out += [
        "",
        "## Totals",
        "",
        f"- Stage seconds: {t['stage_seconds']}",
        f"- Seconds per video minute: {t['seconds_per_video_minute']}",
        f"- Bytes: {t['bytes']}",
        f"- `keyframes` stage, seconds per video minute: "
        f"{t['keyframes_breakdown']['seconds_per_video_minute'] or '(no timings)'}",
        "- `keyframes` stage, share of time: "
        f"{t['keyframes_breakdown']['share'] or '(no timings)'}",
        f"- Failures: {summary['failures'] or '(none)'}",
        "",
        f"## Estimate for the corpus ({est['hours']} h)",
        "",
        f"- Keyframes: {est['keyframes']}",
        f"- Zilliz `keyframes` raw size: {est['zilliz_keyframes_gb']} GB "
        "(768-dim float16 + ~300 B)",
        f"- Keyframe images: {est['keyframe_images_gb']} GB",
        f"- Stage hours on this machine: {est['stage_hours']}",
        "",
    ]
    return "\n".join(out)
