"""P1.1b: read-only manifest of the source videos (spec 3.1; ADR-005).

ffprobe is replaced by a fake in unit tests; checksums run on small real files.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "video_manifest", REPO / "scripts" / "data" / "video_manifest.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["video_manifest"] = module
    spec.loader.exec_module(module)
    return module


vm = _load()


def ffprobe_json(
    duration: str = "120.48",
    r_rate: str = "25/1",
    avg_rate: str = "25/1",
    width: int = 1280,
    height: int = 720,
    audio: bool = True,
) -> dict[str, Any]:
    streams: list[dict[str, Any]] = [
        {
            "codec_type": "video",
            "codec_name": "h264",
            "width": width,
            "height": height,
            "r_frame_rate": r_rate,
            "avg_frame_rate": avg_rate,
            "nb_frames": "3012",
        }
    ]
    if audio:
        streams.append(
            {"codec_type": "audio", "codec_name": "aac", "channels": 2, "sample_rate": "44100"}
        )
    return {"format": {"duration": duration, "bit_rate": "1500000"}, "streams": streams}


def make_tree(root: Path, names: list[str]) -> list[Path]:
    paths = []
    for i, name in enumerate(names):
        group = name.split("_")[0]
        path = root / f"Videos_{group}" / "video" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"video-bytes-{i}".encode())
        paths.append(path)
    return paths


class FakeProbe:
    def __init__(self, by_name: dict[str, dict[str, Any] | Exception] | None = None) -> None:
        self.by_name = by_name or {}
        self.calls: list[str] = []

    def __call__(self, path: Path, timeout_s: float) -> dict[str, Any]:
        self.calls.append(path.name)
        result = self.by_name.get(path.name, ffprobe_json())
        if isinstance(result, Exception):
            raise result
        return result


# ------------------------------------------------------------------ parsing


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("K01_V001.mp4", ("K01_V001", "K01")),
        ("L15_V018.mp4", ("L15_V018", "L15")),
        ("K1_V001.mp4", (None, None)),
        ("K01_V001_copy.mp4", (None, None)),
        ("notes.mp4", (None, None)),
    ],
)
def test_parse_video_id(name: str, expected: tuple[str | None, str | None]) -> None:
    assert vm.parse_video_id(Path(name)) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("25/1", 25.0), ("30000/1001", 29.97), ("0/0", None), ("", None), ("abc", None)],
)
def test_parse_frame_rate(text: str, expected: float | None) -> None:
    assert vm.parse_frame_rate(text) == expected


def test_parse_ffprobe_extracts_video_audio_and_format_fields() -> None:
    info = vm.parse_ffprobe(ffprobe_json(duration="120.4805", r_rate="30000/1001"))

    assert info == {
        "duration_ms": 120481,
        "bit_rate": 1500000,
        "video_codec": "h264",
        "width": 1280,
        "height": 720,
        "fps": 29.97,
        "r_frame_rate": "30000/1001",
        "avg_frame_rate": "25/1",
        "nb_frames": 3012,
        "audio_codec": "aac",
        "audio_channels": 2,
        "audio_sample_rate": 44100,
    }


def test_parse_ffprobe_without_audio_or_video_stream() -> None:
    no_audio = vm.parse_ffprobe(ffprobe_json(audio=False))
    assert no_audio["audio_codec"] is None
    assert no_audio["audio_channels"] is None

    no_video = vm.parse_ffprobe({"format": {"duration": "1.0"}, "streams": []})
    assert no_video["video_codec"] is None
    assert no_video["fps"] is None
    assert no_video["duration_ms"] == 1000


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "a.bin"
    data = bytes(range(256)) * 5000
    path.write_bytes(data)

    assert vm.sha256_file(path, chunk_size=1000) == hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ scan


def test_scan_writes_one_sorted_record_per_mp4(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    paths = make_tree(root, ["K02_V001.mp4", "K01_V002.mp4", "K01_V001.mp4"])
    (root / "readme.txt").write_text("not a video")
    out = tmp_path / "manifest.jsonl"

    records = vm.scan(root, out, probe=FakeProbe(), workers=2)

    assert [r["relative_path"] for r in records] == [
        "Videos_K01/video/K01_V001.mp4",
        "Videos_K01/video/K01_V002.mp4",
        "Videos_K02/video/K02_V001.mp4",
    ]
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert lines == records
    first = records[0]
    assert first["video_id"] == "K01_V001"
    assert first["collection_group"] == "K01"
    assert first["size_bytes"] == paths[2].stat().st_size
    assert first["sha256"] == hashlib.sha256(paths[2].read_bytes()).hexdigest()
    assert first["duration_ms"] == 120480
    assert first["error"] is None


def test_scan_records_probe_failures_instead_of_raising(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    make_tree(root, ["K01_V001.mp4", "K01_V002.mp4"])
    probe = FakeProbe({"K01_V002.mp4": vm.ProbeError("ffprobe exit 1: moov atom not found")})

    records = vm.scan(root, tmp_path / "m.jsonl", probe=probe)

    bad = records[1]
    assert bad["error"] == "ffprobe exit 1: moov atom not found"
    assert bad["duration_ms"] is None
    assert bad["sha256"]  # size and checksum are still recorded
    assert records[0]["error"] is None


def test_scan_without_checksum(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    make_tree(root, ["K01_V001.mp4"])

    records = vm.scan(root, tmp_path / "m.jsonl", probe=FakeProbe(), checksum=False)

    assert records[0]["sha256"] is None


def test_scan_resumes_and_retries_only_failed_files(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    make_tree(root, ["K01_V001.mp4", "K01_V002.mp4", "K01_V003.mp4"])
    out = tmp_path / "m.jsonl"
    first = FakeProbe({"K01_V002.mp4": vm.ProbeError("timeout after 60s")})
    vm.scan(root, out, probe=first)

    second = FakeProbe()
    records = vm.scan(root, out, probe=second)

    assert second.calls == ["K01_V002.mp4"]
    assert all(r["error"] is None for r in records)
    assert len(out.read_text(encoding="utf-8").splitlines()) == 3


def test_scan_rejects_missing_root(tmp_path: Path) -> None:
    with pytest.raises(vm.InputError):
        vm.scan(tmp_path / "nope", tmp_path / "m.jsonl", probe=FakeProbe())


# ------------------------------------------------------------------ summary


def record(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "relative_path": "Videos_K01/video/K01_V001.mp4",
        "video_id": "K01_V001",
        "collection_group": "K01",
        "size_bytes": 1_000_000_000,
        "sha256": "a" * 64,
        "duration_ms": 1_800_000,
        "fps": 25.0,
        "width": 1280,
        "height": 720,
        "video_codec": "h264",
        "audio_codec": "aac",
        "error": None,
    }
    base.update(overrides)
    return base


def test_summarize_groups_totals_and_flags() -> None:
    records = [
        record(),
        record(relative_path="b", video_id="K01_V002", sha256="b" * 64, fps=29.97, height=1080),
        record(relative_path="c", video_id="K02_V001", collection_group="K02", sha256="a" * 64),
        record(relative_path="x/odd.mp4", video_id=None, collection_group=None, sha256="c" * 64),
        record(
            relative_path="d",
            video_id="K02_V002",
            collection_group="K02",
            sha256="d" * 64,
            duration_ms=None,
            fps=None,
            error="ffprobe exit 1: broken",
        ),
        record(
            relative_path="e",
            video_id="K02_V003",
            collection_group="K02",
            sha256="e" * 64,
            audio_codec=None,
        ),
    ]

    summary = vm.summarize(records)

    assert summary["files"] == 6
    assert summary["errors"] == [{"relative_path": "d", "error": "ffprobe exit 1: broken"}]
    assert summary["invalid_names"] == ["x/odd.mp4"]
    assert summary["duplicate_checksums"] == [["Videos_K01/video/K01_V001.mp4", "c"]]
    assert summary["no_audio"] == ["e"]
    assert summary["groups"]["K01"] == {"videos": 2, "hours": 1.0, "size_gb": 2.0}
    assert summary["groups"]["K02"] == {"videos": 3, "hours": 1.0, "size_gb": 3.0}
    assert summary["total_hours"] == 2.5
    assert summary["fps"] == {"25.0": 4, "29.97": 1}
    assert summary["resolutions"] == {"1280x720": 4, "1280x1080": 1}


def test_render_markdown_lists_groups_and_problems() -> None:
    summary = vm.summarize(
        [record(), record(relative_path="x/odd.mp4", video_id=None, collection_group=None)]
    )

    text = vm.render_markdown(summary, source="HTV-Dataset-p1 v2")

    assert "HTV-Dataset-p1 v2" in text
    assert "| K01 | 1 |" in text
    assert "x/odd.mp4" in text


# ------------------------------------------------------------------ CLI


def test_cli_writes_outputs_and_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "dataset"
    make_tree(root, ["K01_V001.mp4"])
    monkeypatch.setattr(vm, "run_ffprobe", FakeProbe())
    out = tmp_path / "out"

    code = vm.main(["--root", str(root), "--out-dir", str(out), "--source", "test"])

    assert code == 0
    assert (out / "video_manifest.jsonl").exists()
    summary = json.loads((out / "video_manifest_summary.json").read_text(encoding="utf-8"))
    assert summary["files"] == 1
    assert "| K01 | 1 |" in (out / "video_manifest_summary.md").read_text(encoding="utf-8")

    assert vm.main(["--root", str(tmp_path / "missing"), "--out-dir", str(out)]) == 2


def test_cli_exit_code_1_when_any_file_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "dataset"
    make_tree(root, ["K01_V001.mp4"])
    monkeypatch.setattr(vm, "run_ffprobe", FakeProbe({"K01_V001.mp4": vm.ProbeError("broken")}))

    assert vm.main(["--root", str(root), "--out-dir", str(tmp_path / "out")]) == 1


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg + ffprobe"
)
def test_real_ffprobe_on_generated_clip(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    clip = root / "Videos_K01" / "video" / "K01_V001.mp4"
    clip.parent.mkdir(parents=True)
    subprocess.run(  # noqa: S603 - fixed arguments, no shell
        [  # noqa: S607 - ffmpeg resolved from PATH like in the script under test
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=25",
            "-f", "lavfi", "-i", "sine=duration=2", "-shortest", "-c:v", "libx264", "-c:a", "aac",
            str(clip),
        ],
        check=True,
    )  # fmt: skip

    (rec,) = vm.scan(root, tmp_path / "m.jsonl", probe=vm.run_ffprobe)

    assert rec["error"] is None
    assert rec["video_id"] == "K01_V001"
    assert (rec["width"], rec["height"], rec["fps"]) == (320, 240, 25.0)
    assert 1900 <= rec["duration_ms"] <= 2100
    assert rec["video_codec"] == "h264"
    assert rec["audio_codec"] == "aac"


def test_run_ffprobe_reports_missing_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vm, "FFPROBE", "ffprobe-binary-that-does-not-exist")

    with pytest.raises(vm.InputError, match="not found"):
        vm.run_ffprobe(tmp_path / "a.mp4", timeout_s=5)
