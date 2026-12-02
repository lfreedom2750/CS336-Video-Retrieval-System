"""P2a.3: measurements of a run (keyframes / minute, stage time, sizes; ADR-002 condition 1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from heliosearch_pipeline.bootstrap.main import main
from heliosearch_pipeline.infrastructure.reporting.run_summary import render_markdown, summarize_run


def make_artifact(
    root: Path, video_id: str, duration_ms: int, keyframes: int, shots: int,
    timings: dict[str, float] | None = None,
) -> None:  # fmt: skip
    final = root / video_id / "v1"
    (final / "keyframes").mkdir(parents=True)
    (final / "keyframes" / "a.webp").write_bytes(b"x" * 3000)
    (final / "image_vecs.npy").write_bytes(b"x" * (keyframes * 768 * 2))
    (final / "decode.json").write_text(json.dumps({
        "codec": "av1", "frames": duration_ms // 40, "shots": shots, "keyframes": keyframes,
        "shot_detector": "transnetv2", "width": 1920, "height": 1080,
        "timings_s": timings or {},
    }), encoding="utf-8")  # fmt: skip
    (final / "manifest.json").write_text(json.dumps({
        "video_id": video_id, "pipeline_version": "1",
        "source": {"duration_ms": duration_ms, "dataset": "p1"}, "files": {},
    }), encoding="utf-8")  # fmt: skip


def write_log(path: Path, entries: list[tuple[str, str, int]]) -> Path:
    lines = [
        json.dumps({"message": "pipeline.stage.done", "video_id": v, "stage": s, "duration_ms": d})
        for v, s, d in entries
    ]
    lines.append("not json at all")  # stray lines are ignored
    lines.append(json.dumps({"message": "pipeline.video.failed", "video_id": "K01_V009",
                             "stage": "keyframes", "error_type": "DecodeError"}))  # fmt: skip
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_summary_per_video_and_totals(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifact(root, "K01_V001", 600_000, keyframes=100, shots=80)  # 10 min
    make_artifact(root, "K01_V002", 1_200_000, keyframes=140, shots=120)  # 20 min
    log = write_log(tmp_path / "log.jsonl", [
        ("K01_V001", "keyframes", 60_000), ("K01_V001", "image_embedding", 30_000),
        ("K01_V002", "keyframes", 90_000), ("K01_V002", "image_embedding", 45_000),
    ])  # fmt: skip

    s = summarize_run(root, log, corpus_hours=324.82)

    assert [v["video_id"] for v in s["videos"]] == ["K01_V001", "K01_V002"]
    assert s["videos"][0]["keyframes_per_min"] == 10.0
    assert s["videos"][1]["stage_seconds"] == {"keyframes": 90.0, "image_embedding": 45.0}
    t = s["totals"]
    assert t["videos"] == 2
    assert t["video_minutes"] == 30.0
    assert t["keyframes"] == 240
    assert t["keyframes_per_min"] == 8.0
    assert t["shots_per_min"] == 6.667
    assert t["stage_seconds"] == {"keyframes": 150.0, "image_embedding": 75.0}
    assert t["seconds_per_video_minute"] == {"keyframes": 5.0, "image_embedding": 2.5}
    assert t["bytes"]["image_vecs"] == 240 * 768 * 2
    assert s["failures"] == [
        {"video_id": "K01_V009", "stage": "keyframes", "error_type": "DecodeError"}
    ]
    est = s["corpus_estimate"]
    assert est["keyframes"] == round(324.82 * 60 * 8.0)
    assert est["stage_hours"]["keyframes"] == round(324.82 * 60 * 5.0 / 3600, 2)
    assert est["zilliz_keyframes_gb"] > 0


def test_markdown_mentions_key_numbers(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifact(root, "K01_V001", 600_000, keyframes=100, shots=80)
    s = summarize_run(root, write_log(tmp_path / "l.jsonl", []), corpus_hours=324.82)

    text = render_markdown(s)

    assert "K01_V001" in text
    assert "keyframes / min" in text


def test_cli_summarize_writes_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "artifacts"
    make_artifact(root, "K01_V001", 600_000, keyframes=100, shots=80)
    log = write_log(tmp_path / "l.jsonl", [("K01_V001", "keyframes", 1000)])
    out_json, out_md = tmp_path / "s.json", tmp_path / "s.md"

    code = main(["summarize", "--artifacts", str(root), "--log", str(log),
                 "--out-json", str(out_json), "--out-md", str(out_md)])  # fmt: skip

    assert code == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["totals"]["videos"] == 1
    assert out_md.read_text(encoding="utf-8").startswith("# ")


def test_keyframe_stage_breakdown_per_video_minute(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    make_artifact(
        root,
        "K01_V001",
        600_000,
        100,
        80,
        timings={"decode_small": 30.0, "detect_shots": 10.0, "decode_keyframes": 20.0},
    )
    make_artifact(
        root,
        "K01_V002",
        1_200_000,
        140,
        120,
        timings={"decode_small": 60.0, "detect_shots": 20.0, "decode_keyframes": 40.0},
    )
    make_artifact(root, "K01_V003", 600_000, 50, 40)  # older artifact without timings

    s = summarize_run(root, write_log(tmp_path / "l.jsonl", []))

    assert s["videos"][0]["keyframes_breakdown_s"] == {
        "decode_small": 30.0,
        "detect_shots": 10.0,
        "decode_keyframes": 20.0,
    }
    detail = s["totals"]["keyframes_breakdown"]
    assert detail["video_minutes"] == 30.0  # only videos that report timings
    assert detail["seconds"] == {
        "decode_small": 90.0,
        "detect_shots": 30.0,
        "decode_keyframes": 60.0,
    }
    assert detail["seconds_per_video_minute"] == {
        "decode_small": 3.0,
        "detect_shots": 1.0,
        "decode_keyframes": 2.0,
    }
    assert detail["share"] == {
        "decode_small": 0.5,
        "detect_shots": 0.167,
        "decode_keyframes": 0.333,
    }
    assert "decode_small" in render_markdown(s)
