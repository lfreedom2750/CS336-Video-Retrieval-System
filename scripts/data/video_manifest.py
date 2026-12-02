"""P1.1b: read-only manifest of the source videos (spec 3.1; ADR-005).

Walks a dataset directory (Kaggle `HTV-Dataset-p1`: `Videos_Kxx/video/Kxx_Vyyy.mp4`), runs ffprobe
on every `.mp4`, hashes it with sha256 and writes:
    <out-dir>/video_manifest.jsonl          one record per file, sorted by relative path
    <out-dir>/video_manifest_summary.json   totals per batch, FPS / resolution counts, problems
    <out-dir>/video_manifest_summary.md     the same summary as Markdown

Run (Kaggle notebook `notebooks/kaggle/p1_1b_video_manifest.ipynb`, or locally):
    python scripts/data/video_manifest.py \
        --root /kaggle/input/<dataset> --out-dir /kaggle/working/manifest

Never writes inside --root. Re-running with the same --out-dir resumes: files already probed
without error (same size) are kept, failed ones are retried. Standard library only; needs
`ffprobe` on PATH.
Exit code: 0 all files probed, 1 some files failed (listed in the summary), 2 bad input or no
ffprobe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any

FFPROBE = "ffprobe"
VIDEO_ID_RE = re.compile(r"^(?P<group>[KL]\d{2})_V\d{3}$")
MANIFEST_NAME = "video_manifest.jsonl"
SUMMARY_JSON_NAME = "video_manifest_summary.json"
SUMMARY_MD_NAME = "video_manifest_summary.md"
MAX_ERROR_CHARS = 300

Record = dict[str, Any]
Probe = Callable[[Path, float], dict[str, Any]]


class InputError(Exception):
    """Bad input for the whole run (missing root, no ffprobe)."""


class ProbeError(Exception):
    """ffprobe could not read one file."""


# ------------------------------------------------------------------ parsing


def parse_video_id(path: Path) -> tuple[str | None, str | None]:
    """`K01_V001.mp4` -> (`K01_V001`, `K01`); names outside the convention -> (None, None)."""
    match = VIDEO_ID_RE.match(path.stem)
    if not match:
        return None, None
    return path.stem, match.group("group")


def parse_frame_rate(text: str) -> float | None:
    """ffprobe rational (`30000/1001`) -> FPS rounded to 3 decimals; unknown -> None."""
    num, sep, den = text.partition("/")
    try:
        value = Decimal(num) / Decimal(den) if sep else Decimal(num)
    except (InvalidOperation, ZeroDivisionError):
        return None
    if not value.is_finite() or value <= 0:
        return None
    return float(value.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _seconds_to_ms(value: Any) -> int | None:
    try:
        return int((Decimal(str(value)) * 1000).quantize(Decimal(1), rounding=ROUND_HALF_UP))
    except (InvalidOperation, ValueError):
        return None


def parse_ffprobe(data: dict[str, Any]) -> Record:
    """Keep the fields the spec asks for (duration, FPS, resolution, codecs) from ffprobe JSON."""
    fmt = data.get("format", {})
    streams = data.get("streams", [])
    empty: dict[str, Any] = {}
    video: dict[str, Any] = next((s for s in streams if s.get("codec_type") == "video"), empty)
    audio: dict[str, Any] = next((s for s in streams if s.get("codec_type") == "audio"), empty)
    r_rate = video.get("r_frame_rate")
    return {
        "duration_ms": _seconds_to_ms(fmt.get("duration")),
        "bit_rate": _int_or_none(fmt.get("bit_rate")),
        "video_codec": video.get("codec_name"),
        "width": _int_or_none(video.get("width")),
        "height": _int_or_none(video.get("height")),
        "fps": parse_frame_rate(r_rate) if r_rate else None,
        "r_frame_rate": r_rate,
        "avg_frame_rate": video.get("avg_frame_rate"),
        "nb_frames": _int_or_none(video.get("nb_frames")),
        "audio_codec": audio.get("codec_name"),
        "audio_channels": _int_or_none(audio.get("channels")),
        "audio_sample_rate": _int_or_none(audio.get("sample_rate")),
    }


PROBE_FIELDS = tuple(parse_ffprobe({}).keys())


# ------------------------------------------------------------------ I/O


def run_ffprobe(path: Path, timeout_s: float) -> dict[str, Any]:
    """Run ffprobe on one file; arguments are a list (no shell), so names are never interpreted."""
    cmd = [
        FFPROBE,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        proc = subprocess.run(  # noqa: S603 - fixed binary, no shell
            cmd, capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except FileNotFoundError as exc:
        raise InputError(f"{FFPROBE} not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise ProbeError(f"ffprobe timeout after {timeout_s:g}s") from exc
    if proc.returncode != 0:
        detail = " ".join(proc.stderr.split())[:MAX_ERROR_CHARS]
        raise ProbeError(f"ffprobe exit {proc.returncode}: {detail}")
    try:
        data: dict[str, Any] = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ProbeError("ffprobe returned invalid JSON") from exc
    return data


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def find_videos(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".mp4")


def build_record(root: Path, path: Path, probe: Probe, checksum: bool, timeout_s: float) -> Record:
    video_id, group = parse_video_id(path)
    record: Record = {
        "relative_path": path.relative_to(root).as_posix(),
        "video_id": video_id,
        "collection_group": group,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path) if checksum else None,
    }
    try:
        record.update(parse_ffprobe(probe(path, timeout_s)))
        record["error"] = None
    except ProbeError as exc:
        record.update(dict.fromkeys(PROBE_FIELDS))
        record["error"] = str(exc)[:MAX_ERROR_CHARS]
    return record


def _read_existing(out_path: Path) -> dict[str, Record]:
    if not out_path.exists():
        return {}
    existing: dict[str, Record] = {}
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            existing[rec["relative_path"]] = rec
    return existing


def _write_jsonl(path: Path, records: Iterable[Record]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def scan(
    root: Path,
    out_path: Path,
    probe: Probe | None = None,
    checksum: bool = True,
    workers: int = 4,
    timeout_s: float = 120.0,
) -> list[Record]:
    """Probe every video under root, resuming from out_path; records sorted by relative path."""
    if not root.is_dir():
        raise InputError(f"--root is not a directory: {root}")
    probe_fn = probe or run_ffprobe
    videos = find_videos(root)
    existing = _read_existing(out_path)
    done: dict[str, Record] = {}
    todo: list[Path] = []
    for path in videos:
        rel = path.relative_to(root).as_posix()
        old = existing.get(rel)
        if old and old.get("error") is None and old.get("size_bytes") == path.stat().st_size:
            done[rel] = old
        else:
            todo.append(path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(build_record, root, p, probe_fn, checksum, timeout_s) for p in todo]
        for n, future in enumerate(futures, start=1):
            rec = future.result()  # InputError (no ffprobe) propagates and stops the run
            done[rec["relative_path"]] = rec
            if n % 50 == 0 or n == len(futures):
                print(f"probed {n}/{len(futures)}", file=sys.stderr)
                _write_jsonl(out_path, (done[k] for k in sorted(done)))

    records = [done[k] for k in sorted(done)]
    _write_jsonl(out_path, records)
    return records


# ------------------------------------------------------------------ summary


def summarize(records: Sequence[Record]) -> dict[str, Any]:
    ok = [r for r in records if r.get("error") is None]
    groups: dict[str, dict[str, float]] = defaultdict(lambda: {"videos": 0, "ms": 0, "bytes": 0})
    for r in records:
        if r.get("collection_group"):
            g = groups[r["collection_group"]]
            g["videos"] += 1
            g["ms"] += r.get("duration_ms") or 0
            g["bytes"] += r.get("size_bytes") or 0
    by_checksum: dict[str, list[str]] = defaultdict(list)
    for r in records:
        if r.get("sha256"):
            by_checksum[r["sha256"]].append(r["relative_path"])
    return {
        "files": len(records),
        "total_hours": round(sum(r.get("duration_ms") or 0 for r in records) / 3_600_000, 3),
        "total_size_gb": round(sum(r.get("size_bytes") or 0 for r in records) / 1e9, 3),
        "groups": {
            name: {
                "videos": int(g["videos"]),
                "hours": round(g["ms"] / 3_600_000, 3),
                "size_gb": round(g["bytes"] / 1e9, 3),
            }
            for name, g in sorted(groups.items())
        },
        "fps": dict(Counter(str(r["fps"]) for r in ok if r.get("fps") is not None).most_common()),
        "resolutions": dict(
            Counter(
                f"{r['width']}x{r['height']}" for r in ok if r.get("width") and r.get("height")
            ).most_common()
        ),
        "errors": [
            {"relative_path": r["relative_path"], "error": r["error"]}
            for r in records
            if r.get("error")
        ],
        "invalid_names": [r["relative_path"] for r in records if not r.get("video_id")],
        "duplicate_checksums": sorted(
            sorted(paths) for paths in by_checksum.values() if len(paths) > 1
        ),
        "no_audio": [r["relative_path"] for r in ok if not r.get("audio_codec")],
    }


def _list(items: Sequence[Any]) -> list[str]:
    return [f"- `{item}`" for item in items] or ["- (none)"]


def render_markdown(summary: dict[str, Any], source: str = "") -> str:
    lines = [
        "# Video manifest summary",
        "",
        f"Source: {source or '(not given)'}",
        "",
        f"Files: {summary['files']}, total hours: {summary['total_hours']}, "
        f"total size: {summary['total_size_gb']} GB",
        "",
        "| Group | Videos | Hours | Size (GB) |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {name} | {g['videos']} | {g['hours']} | {g['size_gb']} |"
        for name, g in summary["groups"].items()
    ]
    lines += ["", "## FPS", "", "| FPS | Files |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary["fps"].items()]
    lines += ["", "## Resolution", "", "| Resolution | Files |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary["resolutions"].items()]
    lines += ["", "## Files ffprobe could not read", ""]
    lines += [f"- `{e['relative_path']}`: {e['error']}" for e in summary["errors"]] or ["- (none)"]
    lines += ["", "## Names outside `Kxx_Vyyy` / `Lxx_Vyyy`", "", *_list(summary["invalid_names"])]
    lines += ["", "## Identical checksums", ""]
    lines += [
        f"- {', '.join(f'`{p}`' for p in group)}" for group in summary["duplicate_checksums"]
    ] or ["- (none)"]
    lines += ["", "## No audio stream", "", *_list(summary["no_audio"]), ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ CLI


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, required=True, help="dataset directory (read only)")
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="where the manifest and summary go"
    )
    parser.add_argument(
        "--source", default="", help="dataset name and version, written into the summary"
    )
    parser.add_argument(
        "--no-checksum", action="store_true", help="skip sha256 (faster, for a dry run)"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--timeout", type=float, default=120.0, help="ffprobe timeout per file, seconds"
    )
    args = parser.parse_args(argv)

    out_dir: Path = args.out_dir
    try:
        if out_dir.resolve().is_relative_to(args.root.resolve()):
            raise InputError("--out-dir must not be inside --root (the dataset stays read only)")
        records = scan(
            args.root,
            out_dir / MANIFEST_NAME,
            probe=run_ffprobe,
            checksum=not args.no_checksum,
            workers=args.workers,
            timeout_s=args.timeout,
        )
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    summary = summarize(records)
    summary["source"] = args.source
    (out_dir / SUMMARY_JSON_NAME).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / SUMMARY_MD_NAME).write_text(
        render_markdown(summary, args.source), encoding="utf-8", newline="\n"
    )
    print(
        f"{summary['files']} files, {summary['total_hours']} h, "
        f"{len(summary['errors'])} errors -> {out_dir}",
        file=sys.stderr,
    )
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
