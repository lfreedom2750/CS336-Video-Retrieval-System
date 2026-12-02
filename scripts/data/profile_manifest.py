"""P1.2: read-only profiling of the source-video manifests and the legacy FPS files.

Inputs are the outputs of P1.1b (`video_manifest.jsonl`, one per dataset) and the legacy
`videos_fps*.csv` files. Nothing is changed; the result goes to JSON (machine readable) and
Markdown (for `docs/data/`).

Run from the repo root:
    uv run python scripts/data/profile_manifest.py \\
        --manifest p1=docs/data/manifest/video_manifest.jsonl \\
        --manifest p2=docs/data/manifest/p2/video_manifest.jsonl \\
        --fps-csv docs/data/legacy/videos_fps_1.csv --fps-csv docs/data/legacy/videos_fps.csv \\
        --out-json docs/data/profiling.json --out-md docs/data/profiling.md

Rules (spec 3.1, 3.3):
- a video is identified by `video_id`; files with the same `video_id` and checksum are copies, the
  first path in sorted order is kept; same `video_id` with a different checksum is a conflict;
- FPS is checked against the exact rational `r_frame_rate` (never the rounded `fps`) and against
  `nb_frames / duration`; more than FPS_TOLERANCE_PCT apart is flagged;
- the storage estimate states every assumption it uses (ADR-002 condition 1).

Standard library only. Exit code: 0 done, 2 bad input.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

Record = dict[str, Any]

FPS_TOLERANCE_PCT = 1.0
SHORT_VIDEO_MS = 60_000
STANDARD_RATES = {
    Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30),
    Fraction(50), Fraction(60000, 1001), Fraction(60),
}  # fmt: skip

# Storage estimate (ADR-002). Raw data size only; index overhead is not included.
ASSUMPTIONS: dict[str, Any] = {
    "keyframes_per_min": {"low": 10, "high": 30},
    "image_vec_bytes": {"low": 768 * 2, "high": 1152 * 2},  # float16, BEiT-3 / SigLIP 2
    "keyframe_scalar_bytes": 300,  # ids, timestamp, objects, image_key
    "asr_segment_seconds": {"low": 15, "high": 5},
    "ocr_segments_per_keyframe": {"low": 0.3, "high": 1.0},
    "segment_bytes": 2000,  # 512-dim float16 vector + text + BM25 sparse vector + fields
}


class InputError(Exception):
    """Bad command-line input or unreadable input file."""


# ------------------------------------------------------------------ helpers


def _round(value: float, digits: int = 3) -> float:
    return round(value, digits)


def _rate(text: Any) -> Fraction | None:
    if not text:
        return None
    try:
        value = Fraction(str(text))
    except (ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


def fps_check(r: Record) -> dict[str, Any]:
    """Nominal FPS (exact `r_frame_rate`) against frames / duration."""
    nominal = _rate(r.get("r_frame_rate"))
    frames, duration = r.get("nb_frames"), r.get("duration_ms")
    measured = Fraction(frames * 1000, duration) if frames and duration else None
    deviation = None
    if nominal is not None and measured is not None:
        deviation = _round(float(abs(measured - nominal) / nominal * 100))
    return {
        "nominal": _round(float(nominal)) if nominal is not None else None,
        "measured": _round(float(measured)) if measured is not None else None,
        "deviation_pct": deviation,
        "standard": nominal in STANDARD_RATES,
    }


def quantiles(values: Sequence[float]) -> dict[str, float]:
    """min, p5, median, p95, max with linear interpolation between closest ranks."""
    data = sorted(values)

    def at(q: float) -> float:
        pos = q * (len(data) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(data) - 1)
        return _round(data[lo] + (data[hi] - data[lo]) * (pos - lo))

    return {"min": at(0), "p5": at(0.05), "median": at(0.5), "p95": at(0.95), "max": at(1)}


def dedupe(records: Iterable[Record]) -> tuple[list[Record], list[dict[str, Any]], list[str]]:
    """Keep one record per video_id (first path in sorted order); report copies and conflicts."""
    by_id: dict[str, list[Record]] = defaultdict(list)
    for r in sorted(records, key=lambda r: r["relative_path"]):
        by_id[r.get("video_id") or r["relative_path"]].append(r)
    unique, copies, conflicts = [], [], []
    for key in sorted(by_id):
        group = by_id[key]
        kept = group[0]
        unique.append(kept)
        same = [g["relative_path"] for g in group[1:] if g.get("sha256") == kept.get("sha256")]
        if same:
            copies.append({"video_id": key, "kept": kept["relative_path"], "copies": same})
        if any(g.get("sha256") != kept.get("sha256") for g in group[1:]):
            conflicts.append(key)
    return unique, copies, conflicts


def numbering_gaps(records: Iterable[Record]) -> dict[str, list[int]]:
    """Missing `Vyyy` numbers per batch, from 1 to the highest number seen."""
    numbers: dict[str, set[int]] = defaultdict(set)
    for r in records:
        vid = r.get("video_id")
        if vid and "_V" in vid:
            numbers[r["collection_group"]].add(int(vid.split("_V")[1]))
    gaps = {g: sorted(set(range(1, max(n) + 1)) - n) for g, n in sorted(numbers.items())}
    return {g: missing for g, missing in gaps.items() if missing}


def _hours(records: Iterable[Record]) -> float:
    return _round(sum(r.get("duration_ms") or 0 for r in records) / 3_600_000)


def _gb(records: Iterable[Record]) -> float:
    return _round(sum(r.get("size_bytes") or 0 for r in records) / 1e9)


# ------------------------------------------------------------------ profile


def _dataset_profile(files: list[Record]) -> tuple[dict[str, Any], list[Record], dict[str, Any]]:
    unique, copies, conflicts = dedupe(files)
    ok = [r for r in unique if r.get("error") is None]
    groups: dict[str, list[Record]] = defaultdict(list)
    for r in unique:
        if r.get("collection_group"):
            groups[r["collection_group"]].append(r)
    profile = {
        "files": len(files),
        "videos": len(unique),
        "copies": sum(len(c["copies"]) for c in copies),
        "errors": len(unique) - len(ok),
        "hours": _hours(unique),
        "size_gb": _gb(unique),
        "groups": {
            g: {"videos": len(rs), "hours": _hours(rs), "size_gb": _gb(rs)}
            for g, rs in sorted(groups.items())
        },
        "duration_min": quantiles([r["duration_ms"] / 60_000 for r in ok if r.get("duration_ms")])
        if ok
        else None,
        "codecs": dict(sorted(Counter(r.get("video_codec") for r in ok).items())),
        "fps": dict(sorted(Counter(r.get("r_frame_rate") for r in ok).items())),
        "resolutions": dict(Counter(f"{r['width']}x{r['height']}" for r in ok).most_common()),
        "numbering_gaps": numbering_gaps(unique),
    }
    extra = {"copies": copies, "conflicts": conflicts}
    return profile, unique, extra


def _storage_estimate(hours: float) -> dict[str, Any]:
    a = ASSUMPTIONS
    scenarios = {}
    for level in ("low", "high"):
        keyframes = round(hours * 60 * a["keyframes_per_min"][level])
        kf_gb = _round(keyframes * (a["image_vec_bytes"][level] + a["keyframe_scalar_bytes"]) / 1e9)
        asr = round(hours * 3600 / a["asr_segment_seconds"][level])
        ocr = round(keyframes * a["ocr_segments_per_keyframe"][level])
        seg_gb = _round((asr + ocr) * a["segment_bytes"] / 1e9)
        scenarios[level] = {
            "keyframes": keyframes,
            "asr_segments": asr,
            "ocr_segments": ocr,
            "keyframes_gb": kf_gb,
            "segments_gb": seg_gb,
            "total_gb": _round(kf_gb + seg_gb),
        }
    return {"hours": hours, "assumptions": ASSUMPTIONS, "scenarios": scenarios}


def build_profile(
    manifests: Mapping[str, list[Record]], csvs: Mapping[str, Mapping[str, float]]
) -> dict[str, Any]:
    datasets: dict[str, Any] = {}
    all_unique: list[Record] = []
    copies: list[dict[str, Any]] = []
    conflicts: list[str] = []
    for name, files in manifests.items():
        profile, unique, extra = _dataset_profile(files)
        datasets[name] = profile
        all_unique += unique
        copies += extra["copies"]
        conflicts += extra["conflicts"]

    ok = [r for r in all_unique if r.get("error") is None]
    checks = {r["video_id"]: fps_check(r) for r in ok if r.get("video_id")}
    flags = {
        "probe_errors": [
            {"video_id": r.get("video_id") or r["relative_path"], "error": r["error"]}
            for r in all_unique
            if r.get("error")
        ],
        "invalid_names": sorted(r["relative_path"] for r in all_unique if not r.get("video_id")),
        "duplicate_files": copies,
        "id_conflicts": sorted(conflicts),
        "no_audio": sorted(r["video_id"] for r in ok if not r.get("audio_codec")),
        "portrait": sorted(
            r["video_id"] for r in ok if (r.get("height") or 0) > (r.get("width") or 0)
        ),
        "short_videos": sorted(
            r["video_id"] for r in ok if (r.get("duration_ms") or 0) < SHORT_VIDEO_MS
        ),
        "nonstandard_fps": sorted(vid for vid, c in checks.items() if not c["standard"]),
        "fps_inconsistent": [
            {"video_id": vid, **{k: c[k] for k in ("nominal", "measured", "deviation_pct")}}
            for vid, c in sorted(checks.items())
            if c["deviation_pct"] is not None and c["deviation_pct"] > FPS_TOLERANCE_PCT
        ],
    }

    manifest_fps = {vid: c["nominal"] for vid, c in checks.items()}
    manifest_ids = {r["video_id"] for r in all_unique if r.get("video_id")}
    csv_report: dict[str, Any] = {}
    for name, rows in csvs.items():
        missing = Counter(vid.split("_")[0] for vid in rows if vid not in manifest_ids)
        csv_report[name] = {
            "rows": len(rows),
            "in_manifest": sum(1 for vid in rows if vid in manifest_ids),
            "missing_from_manifest_by_group": dict(sorted(missing.items())),
            "fps_mismatches": [
                {"video_id": vid, "csv": fps, "manifest": manifest_fps[vid]}
                for vid, fps in sorted(rows.items())
                if vid in manifest_fps
                and manifest_fps[vid] is not None
                and abs(fps - manifest_fps[vid]) > 0.01
            ],
        }
    names = list(csvs)
    overlap = {
        f"{a} & {b}": len(set(csvs[a]) & set(csvs[b]))
        for i, a in enumerate(names)
        for b in names[i + 1 :]
    }
    in_csv = set().union(*(set(rows) for rows in csvs.values())) if csvs else set()

    total = {
        "videos": len(all_unique),
        "hours": _hours(all_unique),
        "size_gb": _gb(all_unique),
    }
    return {
        "datasets": datasets,
        "total": total,
        "flags": flags,
        "csv": csv_report,
        "csv_overlap": overlap,
        "manifest_not_in_any_csv": sorted(manifest_ids - in_csv),
        "storage_estimate": _storage_estimate(total["hours"]),
    }


# ------------------------------------------------------------------ Markdown


def _ids(items: Sequence[Any]) -> str:
    return ", ".join(f"`{i}`" for i in items) if items else "(none)"


def render_markdown(p: dict[str, Any]) -> str:
    out = ["# Video manifest profiling (P1.2)", ""]
    if "inputs" in p:
        out += ["## Inputs", "", "| Name | File | sha256 | Rows |", "|---|---|---|---|"]
        out += [
            f"| {n} | `{i['path']}` | `{i['sha256']}` | {i['rows']} |"
            for n, i in p["inputs"].items()
        ]
        out.append("")
    out += [
        "## Datasets (after removing copies)",
        "",
        "| Dataset | Files | Videos | Copies | Errors | Hours | GB |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, d in p["datasets"].items():
        out.append(
            f"| {name} | {d['files']} | {d['videos']} | {d['copies']} | {d['errors']} "
            f"| {d['hours']} | {d['size_gb']} |"
        )
    t = p["total"]
    out += ["", f"Total: {t['videos']} videos, {t['hours']} hours, {t['size_gb']} GB.", ""]
    for name, d in p["datasets"].items():
        q = d["duration_min"] or {}
        out += [
            f"### {name}",
            "",
            "| Batch | Videos | Hours | GB |",
            "|---|---|---|---|",
            *[
                f"| {g} | {v['videos']} | {v['hours']} | {v['size_gb']} |"
                for g, v in d["groups"].items()
            ],
            "",
            f"- Duration (min): min {q.get('min')}, p5 {q.get('p5')}, median {q.get('median')}, "
            f"p95 {q.get('p95')}, max {q.get('max')}",
            f"- Codecs: {d['codecs']}",
            f"- r_frame_rate: {d['fps']}",
            f"- Resolutions: {d['resolutions']}",
            f"- Numbering gaps: {d['numbering_gaps'] or '(none)'}",
            "",
        ]
    f = p["flags"]
    n_copies = sum(len(c["copies"]) for c in f["duplicate_files"])
    out += [
        "## Flags",
        "",
        f"- Probe errors: {_ids([e['video_id'] for e in f['probe_errors']])}",
        f"- Names outside the convention: {_ids(f['invalid_names'])}",
        f"- Copies (same video_id and checksum): {n_copies} "
        f"files of {len(f['duplicate_files'])} videos",
        f"- Same video_id, different checksum: {_ids(f['id_conflicts'])}",
        f"- No audio: {_ids(f['no_audio'])}",
        f"- Portrait: {_ids(f['portrait'])}",
        f"- Shorter than {SHORT_VIDEO_MS // 1000} s: {_ids(f['short_videos'])}",
        f"- Non-standard frame rate: {_ids(f['nonstandard_fps'])}",
        f"- Frames / duration off by more than {FPS_TOLERANCE_PCT} %: "
        f"{_ids([x['video_id'] for x in f['fps_inconsistent']])}",
        "",
        "## Legacy FPS files",
        "",
        "| File | Rows | In manifest | Missing by batch | FPS mismatches |",
        "|---|---|---|---|---|",
    ]
    for name, c in p["csv"].items():
        out.append(
            f"| `{name}` | {c['rows']} | {c['in_manifest']} | "
            f"{c['missing_from_manifest_by_group'] or '(none)'} | {len(c['fps_mismatches'])} |"
        )
    out += [
        "",
        f"- Overlap: {p['csv_overlap'] or '(none)'}",
        f"- Videos in no FPS file: {len(p['manifest_not_in_any_csv'])}",
        "",
        "## Storage estimate (raw size, no index overhead)",
        "",
        "| Scenario | Keyframes | ASR segments | OCR segments | Keyframes GB | Segments GB "
        "| Total GB |",
        "|---|---|---|---|---|---|---|",
    ]
    for level, s in p["storage_estimate"]["scenarios"].items():
        out.append(
            f"| {level} | {s['keyframes']} | {s['asr_segments']} | {s['ocr_segments']} "
            f"| {s['keyframes_gb']} | {s['segments_gb']} | {s['total_gb']} |"
        )
    out += ["", f"Assumptions: `{json.dumps(p['storage_estimate']['assumptions'])}`", ""]
    return "\n".join(out)


# ------------------------------------------------------------------ CLI


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(path: Path) -> list[Record]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"cannot read manifest {path}: {type(exc).__name__}") from exc


def load_fps_csv(path: Path) -> dict[str, float]:
    try:
        with path.open(encoding="utf-8", newline="") as fh:
            return {row["video_id"]: float(row["fps"]) for row in csv.DictReader(fh)}
    except (OSError, KeyError, ValueError) as exc:
        raise InputError(f"cannot read FPS file {path}: {type(exc).__name__}") from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", action="append", default=[], help="name=path, repeatable")
    parser.add_argument("--fps-csv", action="append", default=[], type=Path)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        if not args.manifest:
            raise InputError("at least one --manifest name=path is required")
        manifests: dict[str, list[Record]] = {}
        inputs: dict[str, Any] = {}
        for item in args.manifest:
            name, sep, raw = item.partition("=")
            if not sep or not name or not raw:
                raise InputError(f"--manifest must be name=path, got {item!r}")
            path = Path(raw)
            manifests[name] = load_manifest(path)
            inputs[name] = {
                "path": path.as_posix(),
                "sha256": _sha256(path),
                "rows": len(manifests[name]),
            }
        csvs: dict[str, dict[str, float]] = {}
        for path in args.fps_csv:
            csvs[path.name] = load_fps_csv(path)
            inputs[path.name] = {
                "path": path.as_posix(),
                "sha256": _sha256(path),
                "rows": len(csvs[path.name]),
            }
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    profile = {"inputs": inputs, **build_profile(manifests, csvs)}
    for out in (args.out_json, args.out_md):
        out.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    args.out_md.write_text(render_markdown(profile), encoding="utf-8", newline="\n")
    t = profile["total"]
    print(
        f"{t['videos']} videos, {t['hours']} h -> {args.out_json}, {args.out_md}", file=sys.stderr
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
