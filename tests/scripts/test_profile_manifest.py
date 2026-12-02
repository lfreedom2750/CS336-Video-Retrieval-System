"""P1.2: read-only profiling of the video manifests and the legacy FPS files (spec 3.1, 3.4).

Expected values are computed by hand from the small fixtures below.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "profile_manifest", REPO / "scripts" / "data" / "profile_manifest.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["profile_manifest"] = module
    spec.loader.exec_module(module)
    return module


pm = _load()


def rec(video_id: str | None, **overrides: Any) -> dict[str, Any]:
    group = video_id.split("_")[0] if video_id else None
    base: dict[str, Any] = {
        "relative_path": f"Videos_{group}/video/{video_id}.mp4",
        "video_id": video_id,
        "collection_group": group,
        "size_bytes": 1_000_000_000,
        "sha256": hashlib.sha256((video_id or "x").encode()).hexdigest(),
        "duration_ms": 600_000,
        "r_frame_rate": "25/1",
        "avg_frame_rate": "25/1",
        "fps": 25.0,
        "nb_frames": 15_000,
        "width": 1920,
        "height": 1080,
        "video_codec": "h264",
        "audio_codec": "aac",
        "error": None,
    }
    base.update(overrides)
    return base


# ------------------------------------------------------------------ helpers


def test_fps_check_uses_exact_rational_and_frame_count() -> None:
    ok = pm.fps_check(rec("K01_V001"))
    assert ok == {"nominal": 25.0, "measured": 25.0, "deviation_pct": 0.0, "standard": True}

    ntsc = pm.fps_check(
        rec("K01_V002", r_frame_rate="30000/1001", nb_frames=17_982, duration_ms=600_000)
    )
    assert ntsc["nominal"] == 29.97
    assert ntsc["measured"] == 29.97
    assert ntsc["standard"] is True

    odd = pm.fps_check(rec("K01_V003", r_frame_rate="13219/500", nb_frames=15_000))
    assert odd["standard"] is False
    assert odd["deviation_pct"] == 5.439  # |25 - 13219/500| / (13219/500) * 100

    no_frames = pm.fps_check(rec("K01_V004", nb_frames=None))
    assert no_frames["measured"] is None
    assert no_frames["deviation_pct"] is None


def test_quantiles_on_known_values() -> None:
    q = pm.quantiles([1.0, 2.0, 3.0, 4.0, 5.0])
    assert q == {"min": 1.0, "p5": 1.2, "median": 3.0, "p95": 4.8, "max": 5.0}
    assert pm.quantiles([7.0]) == {"min": 7.0, "p5": 7.0, "median": 7.0, "p95": 7.0, "max": 7.0}


def test_dedupe_keeps_first_path_and_reports_copies_and_conflicts() -> None:
    a = rec("L25_V001", relative_path="Videos_L25_a/video/L25_V001.mp4")
    copy = rec("L25_V001", relative_path="Videos_L25_a1/video/L25_V001.mp4")
    clash = rec("L25_V002", relative_path="Videos_L25_a/video/L25_V002.mp4")
    clash2 = rec("L25_V002", relative_path="Videos_L25_b/video/L25_V002.mp4", sha256="f" * 64)

    unique, copies, conflicts = pm.dedupe([copy, clash2, a, clash])

    assert [u["relative_path"] for u in unique] == [
        "Videos_L25_a/video/L25_V001.mp4",
        "Videos_L25_a/video/L25_V002.mp4",
    ]
    assert copies == [
        {"video_id": "L25_V001", "kept": "Videos_L25_a/video/L25_V001.mp4",
         "copies": ["Videos_L25_a1/video/L25_V001.mp4"]},
    ]  # fmt: skip
    assert conflicts == ["L25_V002"]


def test_numbering_gaps_per_group() -> None:
    records = [rec("K01_V001"), rec("K01_V002"), rec("K01_V004"), rec("K02_V002")]

    assert pm.numbering_gaps(records) == {"K01": [3], "K02": [1]}


# ------------------------------------------------------------------ profile


@pytest.fixture
def profile() -> dict[str, Any]:
    p1 = [
        rec("K01_V001", video_codec="av1"),
        rec("K01_V002", duration_ms=1_200_000, r_frame_rate="30/1", fps=30.0, nb_frames=36_000),
        rec("K02_V001", duration_ms=30_000, nb_frames=750, width=720, height=1280),
    ]
    p2 = [
        rec("L21_V001", width=1280, height=720, audio_codec=None),
        rec("L21_V001", relative_path="copy/L21_V001.mp4", width=1280, height=720,
            audio_codec=None),
        rec("L21_V002", width=1280, height=720, nb_frames=16_000, error=None),
        rec("L21_V003", error="ffprobe exit 1: broken", duration_ms=None, nb_frames=None, fps=None,
            r_frame_rate=None, avg_frame_rate=None, width=None, height=None),
    ]  # fmt: skip
    csvs = {
        "videos_fps_1.csv": {
            "K01_V001": 25.0,
            "K01_V002": 25.0,
            "K02_V001": 25.0,
            "L21_V001": 25.0,
        },
        "videos_fps.csv": {"L21_V001": 25.0, "L01_V001": 25.0, "L01_V002": 30.0},
    }
    result: dict[str, Any] = pm.build_profile({"p1": p1, "p2": p2}, csvs)
    return result


def test_profile_dataset_totals_after_dedupe(profile: dict[str, Any]) -> None:
    p1 = profile["datasets"]["p1"]
    assert (p1["files"], p1["videos"], p1["copies"]) == (3, 3, 0)
    assert p1["hours"] == 0.508  # (600 + 1200 + 30) s
    assert p1["size_gb"] == 3.0
    assert p1["groups"]["K01"] == {"videos": 2, "hours": 0.5, "size_gb": 2.0}
    assert p1["codecs"] == {"av1": 1, "h264": 2}
    assert p1["fps"] == {"25/1": 2, "30/1": 1}
    assert p1["resolutions"] == {"1920x1080": 2, "720x1280": 1}
    assert p1["duration_min"]["median"] == 10.0

    p2 = profile["datasets"]["p2"]
    assert (p2["files"], p2["videos"], p2["copies"]) == (4, 3, 1)
    assert p2["errors"] == 1
    assert profile["total"] == {"videos": 6, "hours": 0.842, "size_gb": 6.0}


def test_profile_flags(profile: dict[str, Any]) -> None:
    flags = profile["flags"]
    assert flags["probe_errors"] == [{"video_id": "L21_V003", "error": "ffprobe exit 1: broken"}]
    assert flags["portrait"] == ["K02_V001"]
    assert flags["no_audio"] == ["L21_V001"]
    assert flags["short_videos"] == ["K02_V001"]  # under 60 s
    assert flags["fps_inconsistent"] == [
        {"video_id": "L21_V002", "nominal": 25.0, "measured": 26.667, "deviation_pct": 6.667}
    ]
    assert flags["nonstandard_fps"] == []
    assert flags["duplicate_files"][0]["video_id"] == "L21_V001"
    assert flags["id_conflicts"] == []


def test_profile_compares_legacy_fps_files(profile: dict[str, Any]) -> None:
    fps1 = profile["csv"]["videos_fps_1.csv"]
    assert fps1["rows"] == 4
    assert fps1["in_manifest"] == 4
    assert fps1["fps_mismatches"] == [{"video_id": "K01_V002", "csv": 25.0, "manifest": 30.0}]
    assert fps1["missing_from_manifest_by_group"] == {}

    fps0 = profile["csv"]["videos_fps.csv"]
    assert fps0["in_manifest"] == 1
    assert fps0["missing_from_manifest_by_group"] == {"L01": 2}

    assert profile["csv_overlap"] == {"videos_fps_1.csv & videos_fps.csv": 1}
    assert profile["manifest_not_in_any_csv"] == ["L21_V002", "L21_V003"]


def test_profile_storage_estimate_states_assumptions(profile: dict[str, Any]) -> None:
    est = profile["storage_estimate"]
    hours = profile["total"]["hours"]
    low = est["scenarios"]["low"]
    assert low["keyframes"] == round(hours * 60 * est["assumptions"]["keyframes_per_min"]["low"])
    assert low["total_gb"] == round(low["keyframes_gb"] + low["segments_gb"], 3)
    assert est["scenarios"]["high"]["total_gb"] > low["total_gb"]
    assert "image_vec_bytes" in est["assumptions"]


def test_render_markdown_mentions_flags(profile: dict[str, Any]) -> None:
    text = pm.render_markdown(profile)
    assert "K02_V001" in text
    assert "L21_V002" in text
    assert "| p1 |" in text


# ------------------------------------------------------------------ CLI


def test_cli_reads_inputs_and_writes_outputs(tmp_path: Path) -> None:
    manifest = tmp_path / "m.jsonl"
    manifest.write_text(json.dumps(rec("K01_V001")) + "\n", encoding="utf-8")
    fps_csv = tmp_path / "videos_fps_1.csv"
    fps_csv.write_text("video_id,fps\nK01_V001,25.0\n", encoding="utf-8")
    out_json, out_md = tmp_path / "p.json", tmp_path / "p.md"

    code = pm.main(
        ["--manifest", f"p1={manifest}", "--fps-csv", str(fps_csv),
         "--out-json", str(out_json), "--out-md", str(out_md)]
    )  # fmt: skip

    assert code == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["inputs"]["p1"]["sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert data["total"]["videos"] == 1
    assert out_md.read_text(encoding="utf-8").startswith("# ")


@pytest.mark.parametrize(
    "args",
    [
        ["--manifest", "p1"],  # no name=path
        ["--manifest", "p1=missing.jsonl"],
    ],
)
def test_cli_rejects_bad_input(tmp_path: Path, args: list[str]) -> None:
    out = ["--out-json", str(tmp_path / "p.json"), "--out-md", str(tmp_path / "p.md")]
    assert pm.main(args + out) == 2
