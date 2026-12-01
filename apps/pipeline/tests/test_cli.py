"""P2a.3: pipeline CLI end to end on small fake video files (no decoding yet)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from heliosearch_pipeline.bootstrap.main import main


def make_dataset(root: Path, names: list[str]) -> list[dict[str, object]]:
    rows = []
    for name in names:
        rel = f"Videos_{name[:3]}/video/{name}.mp4"
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        data = f"fake-{name}".encode()
        path.write_bytes(data)
        rows.append({
            "relative_path": rel, "video_id": name, "collection_group": name[:3],
            "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "duration_ms": 1000, "r_frame_rate": "25/1", "error": None,
        })  # fmt: skip
    return rows


def write_manifest(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_run_source_check_writes_artifacts_and_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "p1"
    rows = make_dataset(data, ["K01_V001", "K01_V002", "K02_V001"])
    rows[1]["size_bytes"] = 999  # manifest disagrees with the file on disk
    manifest = write_manifest(tmp_path / "m.jsonl", rows)
    out = tmp_path / "artifacts"

    code = main([
        "run", "--manifest", f"p1={manifest}", "--videos-root", f"p1={data}",
        "--group", "K01", "--out", str(out), "--stages", "source_check", "--verify-checksum",
    ])  # fmt: skip

    report = json.loads(capsys.readouterr().out)
    assert code == 1  # one video failed
    assert report["selected"] == 2
    assert report["succeeded"] == ["K01_V001"]
    assert report["failed"] == [
        {"video_id": "K01_V002", "stage": "source_check", "error_type": "SizeMismatch",
         "detail": "manifest 999 bytes, file 13 bytes"}
    ]  # fmt: skip
    check = json.loads((out / "K01_V001" / "v1" / "source_check.json").read_text(encoding="utf-8"))
    assert check == {"checksum_verified": True, "size_bytes": 13}
    assert not (out / "K01_V002").exists()


def test_rerun_is_idempotent(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = tmp_path / "p1"
    manifest = write_manifest(tmp_path / "m.jsonl", make_dataset(data, ["K01_V001"]))
    args = ["run", "--manifest", f"p1={manifest}", "--videos-root", f"p1={data}",
            "--out", str(tmp_path / "a"), "--stages", "source_check"]  # fmt: skip

    assert main(args) == 0
    capsys.readouterr()
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["already_done"] == ["K01_V001"]
    assert report["succeeded"] == []


def test_missing_file_fails_that_video_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "p1"
    rows = make_dataset(data, ["K01_V001", "K01_V002"])
    (data / str(rows[0]["relative_path"])).unlink()
    manifest = write_manifest(tmp_path / "m.jsonl", rows)

    code = main(["run", "--manifest", f"p1={manifest}", "--videos-root", f"p1={data}",
                 "--out", str(tmp_path / "a"), "--stages", "source_check"])  # fmt: skip

    report = json.loads(capsys.readouterr().out)
    assert code == 1
    assert report["succeeded"] == ["K01_V002"]
    assert report["failed"][0]["error_type"] == "MissingFile"


def test_select_lists_videos_without_running(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = make_dataset(tmp_path / "p1", ["K01_V001", "K01_V002"])
    rows.append({**rows[0], "relative_path": "copy/K01_V001.mp4"})
    manifest = write_manifest(tmp_path / "m.jsonl", rows)

    assert main(["select", "--manifest", f"p1={manifest}"]) == 0

    out = json.loads(capsys.readouterr().out)
    assert out["videos"] == ["K01_V001", "K01_V002"]
    assert out["skipped"] == [{"key": "p1:copy/K01_V001.mp4", "reason": "copy of K01_V001"}]


@pytest.mark.parametrize(
    "args",
    [
        ["run", "--manifest", "p1", "--out", "x"],  # not name=path
        ["run", "--manifest", "p1=missing.jsonl", "--videos-root", "p1=.", "--out", "x"],
        ["run", "--manifest", "p1=M", "--out", "x"],  # no videos root for p1 (M replaced below)
        ["run", "--manifest", "p1=M", "--videos-root", "p1=.", "--out", "x", "--stages", "nope"],
    ],
)
def test_bad_input_exits_2(tmp_path: Path, args: list[str]) -> None:
    manifest = write_manifest(tmp_path / "m.jsonl", make_dataset(tmp_path / "p1", ["K01_V001"]))
    args = [a.replace("p1=M", f"p1={manifest}").replace("x", str(tmp_path / "out")) for a in args]

    assert main(args) == 2


def test_conflicting_copies_exit_2(tmp_path: Path) -> None:
    rows = make_dataset(tmp_path / "p1", ["K01_V001"])
    rows.append({**rows[0], "relative_path": "other/K01_V001.mp4", "sha256": "f" * 64})
    manifest = write_manifest(tmp_path / "m.jsonl", rows)

    assert main(["select", "--manifest", f"p1={manifest}"]) == 2


def test_run_keyframes_stage_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], clip_writer: Any
) -> None:
    data = tmp_path / "p1"
    clip = clip_writer(data / "Videos_K01/video/K01_V001.mp4", [("red", 25), ("blue", 25)])
    rows = [{
        "relative_path": "Videos_K01/video/K01_V001.mp4", "video_id": "K01_V001",
        "collection_group": "K01", "size_bytes": clip.stat().st_size, "sha256": None,
        "duration_ms": 2000, "r_frame_rate": "25/1", "error": None,
    }]  # fmt: skip
    manifest = write_manifest(tmp_path / "m.jsonl", rows)
    out = tmp_path / "artifacts"

    code = main(["run", "--manifest", f"p1={manifest}", "--videos-root", f"p1={data}",
                 "--out", str(out), "--stages", "source_check,keyframes",
                 "--shot-detector", "histogram", "--keyframe-max-side", "128"])  # fmt: skip

    assert code == 0
    assert json.loads(capsys.readouterr().out)["succeeded"] == ["K01_V001"]
    final = out / "K01_V001" / "v1"
    manifest_json = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
    assert [s["name"] for s in manifest_json["stages"]] == ["source_check", "keyframes"]
    assert {"shots.parquet", "keyframes.parquet", "decode.json"} <= set(manifest_json["files"])
    assert len(list((final / "keyframes").glob("*.webp"))) == 2


def test_image_embedding_needs_model_dir(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path / "m.jsonl", make_dataset(tmp_path / "p1", ["K01_V001"]))

    root = tmp_path / "p1"
    args = ["run", "--manifest", f"p1={manifest}", "--videos-root", f"p1={root}",
            "--out", str(tmp_path / "a"), "--stages", "keyframes,image_embedding",
            "--shot-detector", "histogram"]  # fmt: skip  # histogram: no torch needed (CI)
    code = main(args)

    assert code == 2


def test_load_needs_loader_credentials(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # The root conftest removes HELIO_* variables: no Zilliz call can happen here.
    assert main(["load", "--artifacts", str(tmp_path)]) == 2
    assert "HELIO_ZILLIZ_LOADER_TOKEN" in capsys.readouterr().err


def test_load_without_artifacts_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HELIO_ZILLIZ_URI", "https://example.invalid")
    monkeypatch.setenv("HELIO_ZILLIZ_LOADER_TOKEN", "x" * 12)

    assert main(["load", "--artifacts", str(tmp_path), "--group", "K01"]) == 2
    assert "no finished artifacts" in capsys.readouterr().err
