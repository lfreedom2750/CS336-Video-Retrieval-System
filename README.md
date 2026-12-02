# HELIOSEARCH

Hệ thống tìm kiếm trong kho video bản tin truyền hình tiếng Việt: mô tả cảnh bằng lời (tiếng Việt hoặc tiếng Anh) hoặc
đưa một ảnh, nhận về các keyframe khớp nhất cùng các khung lân cận. Hỏi đáp có trích dẫn (RAG) đến ở G3–G5.

Đặc tả: [`PROJECT_SPEC.md`](PROJECT_SPEC.md). Tiến độ và số đo: [`docs/TASKS.md`](docs/TASKS.md). Quyết định:
[`docs/decisions/`](docs/decisions/). Hướng dẫn cho coding agent: [`AGENTS.md`](AGENTS.md).

## Trạng thái (G2a, 2026-12-01)

| Phần | Có gì |
|---|---|
| Pipeline (`apps/pipeline`) | Kiểm tra nguồn → tách cảnh TransNetV2 + chọn keyframe → embedding ảnh BEiT-3; chạy theo lô trên Kaggle; nạp vào Zilliz (`load`) |
| API (`apps/api`) | Hợp đồng HTTP cũ (`/api/search`, `/api/context/{id}`, `/media/keyframes/...`): dịch truy vấn qua OpenRouter (ADR-009), mở rộng WordNet, BEiT-3, fusion trọng số cũ; tìm trên artifact cục bộ hoặc Zilliz |
| Web (`apps/web`) | Giao diện tìm kiếm: lưới keyframe, nhóm theo video, khung chi tiết + khung lân cận, tìm ảnh tương tự, sáng/tối |
| Dữ liệu | Lô K01 (31 video) đã xử lý; OCR, lời thoại, vật thể dựng lại ở G2b |

## Yêu cầu

- [uv](https://docs.astral.sh/uv/) 0.12+, Python 3.11 (uv tự cài).
- Trọng số BEiT-3 `beit3_base_patch16_384_coco_retrieval.pth` + `beit3.spm` (nguồn và sha256: [`docs/licenses.md`](docs/licenses.md)).
- Artifact của pipeline (ví dụ lô K01, tải từ output notebook Kaggle `notebooks/kaggle/p2a_3_pipeline_k01.ipynb`).
- Docker (tuỳ chọn, để chạy bằng container).

## Cài đặt và cấu hình

```powershell
uv sync --all-packages
Copy-Item .env.example .env
```

Mở `.env` và điền (khoá chỉ đặt trong `.env`, không bao giờ commit):

| Biến | Giá trị |
|---|---|
| `HELIO_ARTIFACTS_DIR` | Thư mục artifact, ví dụ `D:/heliosearch-data/artifacts` (mỗi video một thư mục `<video_id>/v1/`) |
| `HELIO_BEIT3_DIR` | Thư mục chứa trọng số BEiT-3 + `beit3.spm` |
| `HELIO_OPENROUTER_API_KEY`, `HELIO_LLM_MODEL` | Khoá OpenRouter và model id ghim (ví dụ `google/gemini-3.5-flash-lite`) — để dịch truy vấn tiếng Việt |
| `HELIO_KEYFRAME_INDEX` | `local` (tìm chính xác trên artifact) hoặc `zilliz` (cần `HELIO_ZILLIZ_URI`, `HELIO_ZILLIZ_TOKEN` của user chỉ đọc) |

Thiếu `HELIO_ARTIFACTS_DIR` hoặc `HELIO_BEIT3_DIR`: API vẫn chạy, các route tìm kiếm trả 503. Thiếu khoá OpenRouter:
vẫn tìm được bằng văn bản gốc, response có cảnh báo.

Dữ liệu WordNet cho bước mở rộng truy vấn (một lần):

```powershell
uv run python -m nltk.downloader -d nltk_data wordnet
```

## Chạy khi phát triển

API (mặc định cổng 8000; nếu cổng bận đặt `HELIO_API_PORT` trong `.env`, rồi sửa `apps/web/config.js` cho khớp):

```powershell
uv run python -m heliosearch_api.bootstrap.serve
```

Giao diện web (cổng 5173 nằm sẵn trong `HELIO_CORS_ORIGINS`):

```powershell
uv run python -m http.server 5173 --bind 127.0.0.1 -d apps/web
```

Mở `http://127.0.0.1:5173`. API ở cổng khác: `http://127.0.0.1:5173/?api=http://127.0.0.1:8801`.

## Chạy bằng Docker

```powershell
docker compose --env-file .env -f infra/docker-compose.yml up --build
```

Web ở `http://127.0.0.1:5173` (nginx phục vụ giao diện và chuyển `/api`, `/media` sang API cùng origin); API ở
`http://127.0.0.1:8800`. `HELIO_ARTIFACTS_DIR` và `HELIO_BEIT3_DIR` trong `.env` là đường dẫn trên máy chủ, được gắn
chỉ đọc vào container. Image API cài torch bản CPU và dữ liệu WordNet; trọng số và artifact không nằm trong image.

## Pipeline

```powershell
uv run python -m heliosearch_pipeline select --manifest p1=docs/data/manifest/video_manifest.jsonl --group K01
uv run python -m heliosearch_pipeline run --manifest p1=docs/data/manifest/video_manifest.jsonl `
    --videos-root p1=D:/heliosearch-data/HTV-Dataset-p1 --group K01 --out D:/heliosearch-data/artifacts `
    --stages source_check,keyframes,image_embedding --beit3-dir D:/heliosearch-data/models/beit3
```

Chạy theo lô trên GPU Kaggle: notebook `notebooks/kaggle/p2a_3_pipeline_k01.ipynb` (đổi `GROUP` cho lô khác).

Nạp artifact vào Zilliz (P2a.4; cần `HELIO_ZILLIZ_URI` và `HELIO_ZILLIZ_LOADER_TOKEN` của user **có quyền ghi** —
API không bao giờ dùng user này). Chạy lại an toàn: upsert theo `keyframe_id`, xoá keyframe cũ không còn trong artifact.

```powershell
uv run --env-file .env python -m heliosearch_pipeline load --artifacts D:/heliosearch-data/artifacts --group K01
```

## Kiểm thử

```powershell
uv run pytest
uv run pre-commit run --all-files
uv run lint-imports
```

`pytest` mặc định bỏ qua các test cần model thật (`-m model`) hoặc dịch vụ cloud thật (`-m integration`).

## Cấu trúc

```
packages/core/heliosearch_core      domain/ (luật nghiệp vụ, không I/O) + ports/ dùng chung api & pipeline
packages/models/heliosearch_models  beit3.py, transnetv2.py (chỉ suy luận)
apps/api/heliosearch_api
  application/    common/ (port + gói service) · search/ · frames/      — mỗi use case một file
  infrastructure/ config, logging · artifacts/ · zilliz/ · llm/ · query/ — adapter theo hệ thống ngoài
  presentation/   http/routes/ (health, search, frames, chat) · presenters · errors · middleware
  bootstrap/      container.py (nơi duy nhất dựng adapter thật) · app.py · serve.py
apps/pipeline/heliosearch_pipeline
  application/    ports, stages · ingest/ (chọn video, chạy stage) · load/ (nạp index)
  infrastructure/ manifests, logging · storage/ · detection/ · stages/ · zilliz/ · reporting/
  presentation/   cli.py
  bootstrap/      container.py · main.py
apps/*/tests/unit/{application,infrastructure,presentation,bootstrap}   test theo tầng
apps/web          giao diện tìm kiếm (HTML/CSS/JS, không cần build)
eval              bộ chấm tìm kiếm (độc lập với code hệ thống)
scripts           script chạy tay: data/ (manifest, profiling), checks/ (quyền CSDL)
infra             Dockerfile, docker-compose, nginx
notebooks/kaggle  notebook mỏng gọi CLI pipeline
tests             architecture/ (import-linter, tiếng Anh) · security/ · infra/ · scripts/
docs              TASKS, ADR, dữ liệu (data/legacy: bảng FPS cũ), quy trình
```

Ranh giới tầng được cưỡng chế bằng import-linter (spec 5.3). Giấy phép thư viện và model: [`docs/licenses.md`](docs/licenses.md).
