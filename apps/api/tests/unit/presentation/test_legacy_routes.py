"""P2a.9: legacy HTTP contract kept for the old UI (spec 9.2): /api/search, /api/context, media."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from heliosearch_api.application.common.services import SearchServices
from heliosearch_api.application.frames import GetFrameContext
from heliosearch_api.application.search import SearchByImage, SearchByText
from heliosearch_api.bootstrap.app import create_app
from heliosearch_api.infrastructure.config import Settings
from heliosearch_core.domain.errors import FrameNotFoundError
from heliosearch_core.domain.search import KeyframeHit, KeyframeRef, SearchFilters
from heliosearch_core.ports import Vector

REFS = [KeyframeRef("K01_V001", ms) for ms in (0, 4000, 8000)]


class Same:
    def to_english(self, text: str) -> str:
        return text

    def refine(self, text: str) -> str:
        return f"expanded {text}"


class Embedder:
    dimension = 2

    def encode_text(self, text: str) -> Vector:
        return [1.0, 0.0]

    def encode_image(self, image: bytes) -> Vector:
        return [0.0, 1.0]


class Store:
    def __init__(self, image_dir: Path) -> None:
        self.image_dir = image_dir
        self.last_filters: SearchFilters | None = None

    def search(self, vector: Vector, top_k: int, filters: SearchFilters) -> list[KeyframeHit]:
        self.last_filters = filters
        scores = [0.9, 0.8, 0.7] if list(vector) == [1.0, 0.0] else [0.1, 0.5, 0.3]
        return sorted((KeyframeHit(r, s) for r, s in zip(REFS, scores, strict=True)),
                      key=lambda h: -h.score)[:top_k]  # fmt: skip

    def list_keyframes(self, video_id: str) -> Sequence[KeyframeRef]:
        if video_id != "K01_V001":
            raise FrameNotFoundError(video_id)
        return REFS

    def image_file(self, ref: KeyframeRef) -> str:
        path = self.image_dir / f"{ref.keyframe_id}.webp"
        if not path.is_file():
            raise FrameNotFoundError(ref.keyframe_id)
        return str(path)


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    (tmp_path / "K01_V001_000004000.webp").write_bytes(b"RIFF----WEBPVP8 fake")
    store = Store(tmp_path)
    services = SearchServices(
        search=SearchByText(Same(), Same(), Embedder(), store),
        image_search=SearchByImage(Embedder(), store),
        context=GetFrameContext(store, before=1, after=1),
        images=store,
    )
    return TestClient(create_app(Settings(_env_file=None), services=services))


def test_search_returns_legacy_fields(client: TestClient) -> None:
    response = client.post("/api/search", data={"query": "a car", "topk": "2"})

    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "ok"
    assert body["warnings"] == []
    assert body["expanded_prompt"] == "expanded a car"
    first = body["results"][0]
    assert first == {
        "frame_id": "K01_V001_000000000",
        "keyframe_id": "K01_V001_000000000",
        "video_id": "K01_V001",
        "timestamp_ms": 0,
        "path": "K01_V001/000000000.jpg",
        "url": "/media/keyframes/K01_V001/K01_V001_000000000.webp",
        "combined_score": pytest.approx(0.63),
        "components": {"vector": pytest.approx(0.9)},
    }
    assert len(body["results"]) == 2
    assert response.headers["X-Trace-Id"] == body["trace_id"]


def test_search_reports_branches_without_data(client: TestClient) -> None:
    body = client.post(
        "/api/search", data={"query": "a car", "ocr_query": "bien", "objects": "car\nperson"}
    ).json()

    assert body["warnings"] == [
        "ocr: no data yet (G2b); ocr_query ignored",
        "objects: no data yet (G2b); object filter ignored",
    ]


def test_next_queries_are_split_by_line(client: TestClient) -> None:
    body = client.post("/api/search", data={"query": "a", "next_q": "b\n\nc", "topk": "3"}).json()

    assert body["results"][0]["components"]["next"] == pytest.approx(0.9)


def test_image_only_search(client: TestClient) -> None:
    files = {"image": ("x.png", b"\x89PNG fake", "image/png")}
    body = client.post("/api/search", data={"topk": "1"}, files=files).json()

    assert [r["keyframe_id"] for r in body["results"]] == ["K01_V001_000004000"]


@pytest.mark.parametrize(
    ("data", "status"),
    [({}, 400), ({"query": "a", "topk": "0"}, 400), ({"query": "a" * 1001}, 400)],
)
def test_bad_search_input_is_400(client: TestClient, data: dict[str, str], status: int) -> None:
    response = client.post("/api/search", data=data)

    assert response.status_code == status
    assert response.json()["status"] == "error"


def test_oversized_image_is_rejected(client: TestClient) -> None:
    files = {"image": ("x.png", b"0" * (10 * 1024 * 1024 + 1), "image/png")}

    assert client.post("/api/search", files=files).status_code == 413


def test_context_returns_neighbours(client: TestClient) -> None:
    body = client.get("/api/context/K01_V001_000004000").json()

    assert body["status"] == "ok"
    assert [n["frame_id"] for n in body["neighbors"]] == [r.keyframe_id for r in REFS]
    assert body["neighbors"][1]["url"] == "/media/keyframes/K01_V001/K01_V001_000004000.webp"


@pytest.mark.parametrize(
    ("frame_id", "status"),
    [("L15_V018_01234", 400), ("K01_V001_000000500", 404), ("K09_V001_000000000", 404)],
)
def test_context_errors(client: TestClient, frame_id: str, status: int) -> None:
    assert client.get(f"/api/context/{frame_id}").status_code == status


def test_media_serves_known_keyframes_only(client: TestClient) -> None:
    ok = client.get("/media/keyframes/K01_V001/K01_V001_000004000.webp")
    assert ok.status_code == 200
    assert ok.headers["content-type"] == "image/webp"

    assert client.get("/media/keyframes/K01_V001/K01_V001_000000000.webp").status_code == 404
    assert client.get("/media/keyframes/K01_V002/K01_V001_000004000.webp").status_code == 404
    assert client.get("/media/keyframes/K01_V001/..%2F..%2Fsecret.webp").status_code in (400, 404)
    assert client.get("/media/keyframes/K01_V001/notes.txt").status_code == 404


def test_asr_and_chatbot_placeholders(client: TestClient) -> None:
    asr = client.post("/api/asr", data={"query": "gia xang"}).json()
    assert asr == {"status": "ok", "results": [], "warnings": ["asr: no data yet (G2b)"]}
    assert client.post("/api/chatbot", data={"prompt": "hi"}).status_code == 501


def test_search_without_services_is_503() -> None:
    client = TestClient(create_app(Settings(_env_file=None)))

    response = client.post("/api/search", data={"query": "a"})

    assert response.status_code == 503
    assert "HELIO_ARTIFACTS_DIR" in response.json()["message"]
