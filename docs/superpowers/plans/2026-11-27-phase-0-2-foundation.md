# HELIOSEARCH Giai đoạn 0 + 2 — Bảo mật & Nền móng: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Gỡ toàn bộ bí mật khỏi code và biến backend demo thành một dịch vụ FastAPI có cấu trúc, cấu hình theo môi trường, có lớp adapter, có test, chạy bằng Docker và có CI — giữ nguyên hành vi tìm kiếm hiện tại (để đo baseline), sửa các lỗi đã biết.

**Architecture:** uv workspace gồm `apps/api` (FastAPI: core / domain / adapters / services / api) và `packages/models` (BEiT-3 chỉ phần suy luận). Service chỉ phụ thuộc các `Protocol` trong `domain/ports.py`; adapter Zilliz / Elastic / Mongo / Gemini / GoogleTranslator được nối trong `container.py`. Giao diện HTML/JS hiện tại được giữ (chuyển sang `apps/web`, bỏ DRES) cho tới Giai đoạn 5.

**Tech Stack:** Python 3.11, uv, FastAPI, pydantic-settings, pymilvus 2.4, elasticsearch 8.14, pymongo 4 (+ mongomock cho test), torch CPU, timm 0.6.13, torchscale 0.3.0, transformers (XLMRobertaTokenizer), deep-translator, nltk, google-genai, pytest, ruff, mypy, Docker, GitHub Actions, gitleaks.

**Spec:** `docs/superpowers/specs/2026-11-27-heliosearch-news-monitoring-design.md` (mục 6.3, 6.4, 11, 13 — Giai đoạn 0 và 2)

## Global Constraints

- Không có bí mật nào trong code hoặc file được commit; mọi cấu hình đọc từ biến môi trường tiền tố `HELIO_` (pydantic-settings), `.env` không được track, có `.env.example`.
- Python 3.11; quản lý bằng uv workspace; torch lấy từ index CPU `https://download.pytorch.org/whl/cpu`.
- Không nuốt lỗi: cấm `except: pass` / `except Exception: pass`; nhánh tìm kiếm lỗi phải được log và trả về trong `warnings` của response.
- Health check: `/healthz` (sống) và `/readyz` (kiểm tra kết nối từng dịch vụ, 503 nếu có dịch vụ lỗi).
- Log dạng JSON, mỗi request có `request_id` (header `X-Request-ID`, tự sinh nếu thiếu).
- Mỗi gọi ra dịch vụ ngoài có timeout: `HELIO_BRANCH_TIMEOUT_S`, mặc định `5.0`.
- Độ phủ test ≥ 70% cho `services/` và `adapters/` (spec mục 11).
- Giữ nguyên hành vi tìm kiếm hiện tại (trọng số 0.7 / 0.15 / 0.15, mở rộng WordNet, dịch sang tiếng Anh) — RRF, schema dữ liệu mới, ID mới thuộc Giai đoạn 3–4, **không** làm ở đây.
- Hợp đồng API với giao diện cũ giữ nguyên: `POST /api/search` (form fields `query, next_q, ocr_query, audio_query, objects, require_all, topk, image, use_expanded_prompt`), `POST /api/asr`, `POST /api/chatbot`, `GET /api/context/{frame_id}`; mỗi kết quả có `frame_id`, `path` (`L15_V018/1234.jpg`), `url`, `combined_score`.
- Bỏ hoàn toàn DRES (backend `dres.py` và các nút nộp bài trên web).

## Review Focus

1. **Vector search trả về rỗng** → hiện tại `safe_results[0]` gây IndexError → 500. Mong đợi: 200 với `results: []`. (Task 12)
2. **Một dịch vụ ngoài lỗi hoặc treo** (Elastic OCR timeout, Mongo mất kết nối) → các nhánh khác vẫn trả kết quả, response có `warnings`. (Task 11)
3. **Đường dẫn keyframe lạ** từ Milvus/Elastic (đường dẫn Windows `D:\AIC2025\keyframes\...`, tiền tố `Videos_L15/`, tên file không phải số) → được chuẩn hoá hoặc bỏ qua có log, không làm hỏng cả truy vấn. (Task 4, Task 7)
4. **Dịch vụ dịch thất bại / truy vấn tiếng Việt có dấu** → dùng nguyên văn bản gốc và thêm cảnh báo, vẫn tìm được. (Task 9)
5. **Đầu vào không hợp lệ**: `topk` ≤ 0 hoặc > 1000 → 422; file upload không phải ảnh → 400 thay vì 500. (Task 12)

---

## Cấu trúc file

```
pyproject.toml                         # uv workspace root + ruff/mypy/pytest config
.env.example  .gitignore  .gitleaks.toml  .pre-commit-config.yaml
apps/api/
  pyproject.toml                       # heliosearch-api
  Dockerfile
  src/heliosearch_api/
    main.py                            # create_app(), app (uvicorn entry)
    container.py                       # Container: nối Settings → adapters → services
    core/config.py                     # Settings
    core/logging.py                    # configure_logging(), RequestIdMiddleware
    domain/models.py                   # KeyframeRef, VectorHit, OcrHit, TranscriptHit, SearchRequest, SearchResult, SearchResponse
    domain/ports.py                    # Protocols
    domain/errors.py                   # NotFoundError, InvalidInputError
    adapters/zilliz.py                 # ZillizVectorStore
    adapters/elastic.py                # ElasticOcrIndex, ElasticAsrIndex
    adapters/mongo_objects.py          # MongoObjectTagStore
    adapters/translation.py            # GoogleTranslatorAdapter
    adapters/gemini.py                 # GeminiQueryAssistant
    adapters/keyframes_fs.py           # FsKeyframeCatalog
    services/query_rewrite.py          # QueryRewriter
    services/fusion.py                 # weighted_sum_fuse(), apply_next_query_boost()
    services/search.py                 # SearchService
    services/context.py                # ContextService
    api/deps.py  api/routes_search.py  api/routes_context.py  api/routes_assistant.py  api/routes_health.py
  tests/  (unit/ + integration/, conftest.py với fakes)
packages/models/
  pyproject.toml                       # heliosearch-models
  src/heliosearch_models/beit3/{modeling_utils.py, retrieval.py, embedder.py}
  tests/
apps/web/                              # giao diện cũ chuyển từ fe/, thêm config.js, bỏ DRES
eval/  (pyproject nằm trong workspace: heliosearch-eval)
  src/heliosearch_eval/{metrics.py, run.py}
  queries.example.jsonl
  tests/
infra/docker-compose.yml  infra/nginx.conf
.github/workflows/ci.yml
README.md  docs/architecture.md  docs/runbook.md
```

Bị xoá: `backend/`, `fe/`, `index.html`, `script.js`, `style.css`, `object_list.csv` (gốc), `nltk_data/`, mọi `__pycache__/`, `.vscode/settings.json`. `videos_fps.csv`, `videos_fps_1.csv` chuyển vào `data/legacy/` (không còn dùng ở runtime, giữ để chuyển đổi dữ liệu ở Giai đoạn 3).

---

### Task 1: Gỡ bí mật và dọn repo (Giai đoạn 0)

**Tiền điều kiện (người dùng làm, Claude không làm thay):** đã thu hồi và tạo lại khoá Gemini, token Zilliz, 2 API key Elastic, mật khẩu user MongoDB Atlas; xác nhận trong chat trước khi bắt đầu task.

**Files:**
- Create: `.env.example`, `.gitleaks.toml`
- Modify: `.gitignore`, `backend/gemini_services.py`, `backend/object_filter.py`, `backend/asr_csv/asr_search.py`, `backend/ocr_csv/ocr_search.py`, `backend/milvus/milvus_beit3_cpu.py`, `backend/dres.py`
- Delete: `nltk_data/`, `fe/fe.zip`, mọi `__pycache__/`, `backend/main_clip.py`, `backend/milvus/milvus_beit3v2.py`, `index.html`, `script.js`, `style.css`, `object_list.csv` (gốc), `.vscode/settings.json`

- [ ] **Step 1: Chạy gitleaks trên cây làm việc để xác nhận đang phát hiện lỗi**

Run: `gitleaks dir . --no-banner`
Expected: báo nhiều leak (Gemini key, Zilliz token, Elastic key, Mongo URI).

- [ ] **Step 2: Thay mọi hằng bí mật trong `backend/` bằng `os.environ["HELIO_..."]`** theo đúng tên biến ở Task 3 (`HELIO_GEMINI_API_KEY`, `HELIO_ZILLIZ_URI`, `HELIO_ZILLIZ_TOKEN`, `HELIO_ELASTIC_ASR_URL`, `HELIO_ELASTIC_ASR_API_KEY`, `HELIO_ELASTIC_OCR_URL`, `HELIO_ELASTIC_OCR_API_KEY`, `HELIO_MONGO_URI`); xoá hằng `SESSION_ID`/`EVALUATION_ID` trong `dres.py` (đọc từ env, file này bị xoá ở Task 12). Mục đích: code cũ vẫn chạy được tới khi Task 12 thay thế.

- [ ] **Step 3: `.gitignore`** thêm: `.env`, `.env.*` (trừ `!.env.example`), `__pycache__/`, `*.pyc`, `.venv/`, `.mypy_cache/`, `.pytest_cache/`, `.ruff_cache/`, `nltk_data/`, `eval/reports/`, `data/keyframes/`, `models/`. Giữ các dòng cũ.

- [ ] **Step 4: Bỏ track `.env` và xoá file thừa**

```bash
git rm --cached .env
git rm -r --cached -q nltk_data fe/fe.zip backend/main_clip.py backend/milvus/milvus_beit3v2.py index.html script.js style.css object_list.csv .vscode/settings.json
git ls-files '*__pycache__*' | xargs git rm --cached -q
```
Rồi xoá các file đó khỏi đĩa (giữ `.env` cục bộ, cập nhật nó với khoá mới).

- [ ] **Step 5: Tạo `.env.example`** liệt kê mọi biến của `Settings` (Task 3) với giá trị giả (`changeme`) và chú thích một dòng; tạo `.gitleaks.toml` mở rộng cấu hình mặc định, allowlist `.env.example`.

- [ ] **Step 6: Chạy lại gitleaks**

Run: `gitleaks dir . --no-banner`
Expected: `no leaks found`. (Lịch sử git vẫn còn bí mật — xử lý ở Task 17.)

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "security: remove hardcoded secrets, untrack .env, drop dead files"
```

---

### Task 2: uv workspace, công cụ chất lượng và khung API

**Files:**
- Create: `pyproject.toml` (root), `apps/api/pyproject.toml`, `apps/api/src/heliosearch_api/__init__.py`, `apps/api/src/heliosearch_api/main.py`, `apps/api/src/heliosearch_api/api/routes_health.py`, `apps/api/tests/unit/test_health.py`, `.pre-commit-config.yaml`, `.python-version` (`3.11`)
- Create: `packages/models/pyproject.toml`, `packages/models/src/heliosearch_models/__init__.py`
- Delete: `requirements.txt`

**Interfaces:**
- Produces: `create_app(container: Container | None = None) -> FastAPI` trong `main.py` (Task 2 tạo với tham số tuỳ chọn, chưa có Container — chấp nhận `None`); router health `GET /healthz -> {"status": "ok"}`.

- [ ] **Step 1: Root `pyproject.toml`**: `[tool.uv.workspace] members = ["apps/api", "packages/models", "eval"]`; `[tool.uv] dev-dependencies = ["pytest>=8", "pytest-cov", "ruff", "mypy", "mongomock>=4.1", "httpx", "pre-commit"]`; index `pytorch-cpu` (`explicit = true`) và `[tool.uv.sources] torch = { index = "pytorch-cpu" }`, `torchvision` tương tự. Ruff: `line-length = 100`, `select = ["E","F","I","B","UP","S","BLE"]` (BLE chặn bắt `Exception` trần), bỏ qua `S101` trong `tests/`. Mypy: `strict = true` cho `heliosearch_api.services` và `heliosearch_api.domain`, `ignore_missing_imports = true`. Pytest: `markers = ["integration: needs real cloud services", "model: needs BEiT-3 weights"]`, `addopts = "-m 'not integration and not model'"`.

- [ ] **Step 2: `apps/api/pyproject.toml`** phụ thuộc: `fastapi`, `uvicorn[standard]`, `python-multipart`, `pydantic-settings`, `pymilvus==2.4.4`, `elasticsearch==8.14.0`, `pymongo>=4.6`, `deep-translator`, `nltk`, `google-genai`, `pillow`, `numpy`, `python-json-logger`, `heliosearch-models` (workspace). `packages/models/pyproject.toml`: `torch`, `torchvision`, `timm==0.6.13`, `torchscale==0.3.0`, `transformers`, `sentencepiece`, `numpy`, `pillow`. Ghim phiên bản theo `requirements.txt` cũ khi có.

- [ ] **Step 3: Viết test thất bại** `apps/api/tests/unit/test_health.py`

```python
from fastapi.testclient import TestClient
from heliosearch_api.main import create_app

def test_healthz_ok():
    client = TestClient(create_app())
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
```

- [ ] **Step 4: Run** `uv sync && uv run pytest apps/api/tests/unit/test_health.py -v` — Expected: FAIL (`ModuleNotFoundError: heliosearch_api.main`).

- [ ] **Step 5: Implement** `create_app()` + `routes_health.router` với `GET /healthz`.

- [ ] **Step 6: Run** test → PASS; `uv run ruff check . && uv run ruff format --check apps packages` → sạch (cấu hình `extend-exclude = ["backend"]` cho tới Task 12).

- [ ] **Step 7: `.pre-commit-config.yaml`**: ruff (check + format), gitleaks, end-of-file-fixer. Run `uv run pre-commit run --all-files` → pass.

- [ ] **Step 8: Commit** `chore: uv workspace, tooling and api skeleton`

---

### Task 3: Cấu hình và logging

**Files:**
- Create: `apps/api/src/heliosearch_api/core/config.py`, `core/logging.py`, `apps/api/tests/unit/test_config.py`, `tests/unit/test_logging.py`
- Modify: `main.py` (gắn middleware, gọi `configure_logging`)

**Interfaces:**
- Produces: `class Settings(BaseSettings)` (env prefix `HELIO_`, đọc `.env`), `get_settings() -> Settings` (lru_cache), `configure_logging(level: str) -> None`, `RequestIdMiddleware`.

Các trường `Settings` (tên chính xác, dùng ở mọi task sau):

| Trường | Kiểu | Mặc định |
|---|---|---|
| `zilliz_uri` | `str` | bắt buộc |
| `zilliz_token` | `SecretStr` | bắt buộc |
| `zilliz_collection` | `str` | `"video_embeddings_beit3"` |
| `zilliz_search_ef` | `int` | `128` |
| `elastic_ocr_url`, `elastic_asr_url` | `str` | bắt buộc |
| `elastic_ocr_api_key`, `elastic_asr_api_key` | `SecretStr` | bắt buộc |
| `elastic_ocr_index` | `str` | `"national-parks"` |
| `elastic_asr_index` | `str` | `"search-cse6"` |
| `mongo_uri` | `SecretStr` | bắt buộc |
| `mongo_db` | `str` | `"obj-detection"` |
| `mongo_objects_collection` | `str` | `"object-detection-results"` |
| `gemini_api_key` | `SecretStr \| None` | `None` (tắt trợ lý nếu thiếu) |
| `gemini_model` | `str` | `"gemini-2.0-flash"` |
| `beit3_weights_path` | `Path` | `"models/beit3/beit3_base_patch16_384_coco_retrieval.pth"` |
| `beit3_tokenizer_path` | `Path` | `"models/beit3/beit3.spm"` |
| `keyframe_root` | `Path` | `"data/keyframes"` |
| `media_base_url` | `str` | `"http://127.0.0.1:7860/frames"` |
| `cors_origins` | `list[str]` | `["http://localhost:8080", "http://127.0.0.1:8080"]` |
| `branch_timeout_s` | `float` | `5.0` |
| `default_top_k` | `int` | `500` |
| `max_top_k` | `int` | `1000` |
| `log_level` | `str` | `"INFO"` |

- [ ] **Step 1: Viết test thất bại** `test_config.py`:
  - `test_settings_reads_prefixed_env(monkeypatch)`: đặt đủ biến bắt buộc `HELIO_*` → `Settings(_env_file=None).zilliz_collection == "video_embeddings_beit3"` và `.zilliz_token.get_secret_value() == "tok"`.
  - `test_missing_required_raises(monkeypatch)`: xoá `HELIO_ZILLIZ_URI` → `pytest.raises(ValidationError)`.
  - `test_secrets_not_in_repr`: `"tok" not in repr(settings)`.
  - `test_cors_origins_parses_json_list`: `HELIO_CORS_ORIGINS='["https://a.vn"]'` → `["https://a.vn"]`.
- [ ] **Step 2: Viết test thất bại** `test_logging.py`:
  - `test_request_id_echoed`: gửi header `X-Request-ID: abc` tới `/healthz` → response header `X-Request-ID == "abc"`.
  - `test_request_id_generated`: không gửi → header có giá trị dài 32 ký tự hex.
- [ ] **Step 3: Run** → FAIL.
- [ ] **Step 4: Implement** `Settings`, `get_settings`, `configure_logging` (python-json-logger, trường `request_id` lấy từ `contextvars`), `RequestIdMiddleware` (Starlette `BaseHTTPMiddleware`, `uuid4().hex`).
- [ ] **Step 5: Run** → PASS.
- [ ] **Step 6: Commit** `feat(api): settings and structured logging with request id`

---

### Task 4: Mô hình miền và các port

**Files:**
- Create: `domain/models.py`, `domain/ports.py`, `domain/errors.py`, `tests/unit/test_models.py`

**Interfaces — Produces (dùng ở mọi task sau):**

```python
@dataclass(frozen=True, order=True)
class KeyframeRef:
    video_id: str          # "L15_V018"
    frame: int             # 1234
    @property
    def path(self) -> str: ...        # "L15_V018/1234.jpg"
    @property
    def frame_id(self) -> str: ...    # "L15_V018_01234"
    @classmethod
    def parse(cls, raw: str) -> "KeyframeRef": ...   # ValueError nếu không nhận dạng được

@dataclass(frozen=True)
class VectorHit:  ref: KeyframeRef; score: float
@dataclass(frozen=True)
class OcrHit:     ref: KeyframeRef; score: float; text: str
@dataclass(frozen=True)
class TranscriptHit: video_id: str; start_frame: int; end_frame: int; score: float; text: str

class SearchRequest(BaseModel):
    query: str = ""; next_queries: list[str] = []; ocr_query: str = ""; audio_query: str = ""
    objects: list[str] = []; require_all: bool = False
    top_k: int = Field(500, ge=1, le=1000); use_expanded_prompt: bool = True

@dataclass
class SearchResult:
    ref: KeyframeRef; combined_score: float
    components: dict[str, float]      # {"vector": .., "ocr": .., "asr": .., "next": ..}
    ocr_text: str | None = None; asr_text: str | None = None

@dataclass
class SearchResponse:
    results: list[SearchResult]; warnings: list[str]
    translated_query: str | None = None; expanded_prompt: str | None = None
```

`ports.py` (`typing.Protocol`):
- `Embedder`: `encode_text(text: str) -> np.ndarray` (shape `(1, D)`, float32, đã chuẩn hoá L2), `encode_image(image: PIL.Image.Image) -> np.ndarray`.
- `VectorStore`: `search(vector: np.ndarray, top_k: int) -> list[VectorHit]`, `ping() -> None`.
- `OcrIndex`: `search(query: str, top_k: int) -> list[OcrHit]`, `ping() -> None`.
- `AsrIndex`: `search(query: str, top_k: int) -> list[TranscriptHit]`, `ping() -> None`.
- `ObjectTagStore`: `keyframes_with_objects(refs: Sequence[KeyframeRef], classes: Sequence[str], require_all: bool) -> set[KeyframeRef]`, `ping() -> None`.
- `Translator`: `to_english(text: str) -> str`.
- `QueryAssistant`: `refine(prompt: str) -> str`.
- `KeyframeCatalog`: `frames(video_id: str) -> list[int]` (đã sắp xếp tăng dần; `NotFoundError` nếu video không có).

`errors.py`: `class NotFoundError(Exception)`, `class InvalidInputError(Exception)`.

- [ ] **Step 1: Viết test thất bại** `test_models.py` (dùng `pytest.mark.parametrize`):
  - `KeyframeRef.parse` trả `KeyframeRef("L15_V018", 1234)` cho mỗi đầu vào: `"L15_V018/1234.jpg"`, `"/home/ir/data/keyframes/L15_V018/1234.jpg"`, `"D:\\AIC2025\\keyframes\\L15_V018\\1234.jpg"`, `"Videos_L15/L15_V018/1234.jpg"`, `"keyframes/L15_V018/001234.jpg"`, `"L15_V018_01234"`, `"K09_V028/1234.jpg"` (→ video `K09_V028`).
  - `parse` ném `ValueError` cho: `""`, `"L15_V018/abc.jpg"`, `"random.txt"`.
  - `KeyframeRef("L15_V018", 1234).path == "L15_V018/1234.jpg"` và `.frame_id == "L15_V018_01234"`.
  - `SearchRequest(top_k=0)` và `SearchRequest(top_k=1001)` ném `ValidationError`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** `parse`: chuẩn hoá `\` → `/`, regex `([KL]\d+_V\d+)[/_](\d+)(?:\.jpg)?$` (không phân biệt hoa thường, giữ nguyên chữ hoa của video_id), `frame = int(...)`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(domain): keyframe refs, search models and ports`

---

### Task 5: Gói BEiT-3 (chỉ suy luận) và `Beit3Embedder`

**Files:**
- Create: `packages/models/src/heliosearch_models/beit3/modeling_utils.py` (chép từ `backend/milvus/modeling_utils.py`, giữ header bản quyền MIT của Microsoft), `beit3/retrieval.py`, `beit3/embedder.py`, `packages/models/tests/test_embedder.py`, `packages/models/tests/test_text_inputs.py`

**Interfaces:**
- Produces: `build_text_inputs(token_ids: list[int], bos: int, eos: int, pad: int, max_len: int = 64) -> tuple[list[int], list[int]]`; `class Beit3Embedder` (thoả `Embedder`) với `__init__(self, weights_path: Path, tokenizer_path: Path, device: str = "cpu")`, `encode_text`, `encode_image`, thuộc tính `dim: int` (768).

- [ ] **Step 1: Viết test thất bại** `test_text_inputs.py`:
  - `build_text_inputs([5,6,7], bos=0, eos=2, pad=1, max_len=8) == ([0,5,6,7,2,1,1,1], [0,0,0,0,0,0,0,0])` — giữ đúng hành vi cũ (mask toàn 0).
  - Với 100 token và `max_len=64`: độ dài kết quả 64, phần tử đầu `bos`, phần tử cuối `eos`.
- [ ] **Step 2: Viết test model** `test_embedder.py` đánh dấu `@pytest.mark.model`, skip nếu thiếu file trọng số: `encode_text("a dog").shape == (1, 768)`, chuẩn L2 ≈ 1 (`abs(norm-1) < 1e-4`); `encode_image(Image.new("RGB",(640,360)))` cùng shape.
- [ ] **Step 3: Run** `uv run pytest packages/models -v` → FAIL (import).
- [ ] **Step 4: Implement.** `retrieval.py`: `BEiT3ForRetrieval` *chỉ phần forward `only_infer`* (bỏ `ClipLoss` và `import utils`), hàm `beit3_base_patch16_384_retrieval()`. `embedder.py`: nạp `torch.load(weights, map_location="cpu")["model"]`, `eval()`, `torch.inference_mode()`; transform `Resize((384,384), BICUBIC) + ToTensor()` (giữ như cũ); tokenizer `XLMRobertaTokenizer(vocab_file=...)`; `encode_text` có `functools.lru_cache(maxsize=512)` theo chuỗi.
- [ ] **Step 5: Run** test không-model → PASS; nếu có trọng số trên máy: `uv run pytest packages/models -m model -v` → PASS.
- [ ] **Step 6: Commit** `feat(models): inference-only BEiT-3 embedder package`

---

### Task 6: Adapter Zilliz

**Files:**
- Create: `adapters/zilliz.py`, `tests/unit/test_zilliz.py`

**Interfaces:**
- Consumes: `KeyframeRef.parse`, `VectorHit`, `Settings.zilliz_*`.
- Produces: `class ZillizVectorStore` với `__init__(self, collection: CollectionLike, ef: int = 128)` và `@classmethod from_settings(cls, s: Settings) -> ZillizVectorStore` (gọi `connections.connect`, `Collection(name)`, `.load()`). `CollectionLike` là Protocol có `search(...)`, `num_entities`.

- [ ] **Step 1: Viết test thất bại** với `FakeCollection` trả các hit có `entity.get("path")` lần lượt `"L01_V001/10.jpg"` (distance 0.9), `"bad/path.txt"` (0.8), `"L01_V002/20.jpg"` (0.7):
  - `test_search_maps_hits`: kết quả là `[VectorHit(KeyframeRef("L01_V001",10),0.9), VectorHit(KeyframeRef("L01_V002",20),0.7)]` — hit đường dẫn hỏng bị bỏ qua.
  - `test_search_logs_bad_path(caplog)`: có bản ghi WARNING chứa `"bad/path.txt"`.
  - `test_search_params`: fake ghi nhận `anns_field == "embedding"`, `param == {"metric_type": "IP", "params": {"ef": 128}}`, `limit == top_k`, `output_fields == ["frame_id", "path"]`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** `ping()` đọc `collection.num_entities`. **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(adapters): zilliz vector store`

---

### Task 7: Adapter Elastic (OCR, ASR)

**Files:**
- Create: `adapters/elastic.py`, `tests/unit/test_elastic.py`

**Interfaces:**
- Produces: `ElasticOcrIndex(client: Elasticsearch, index: str, timeout_s: float)`, `ElasticAsrIndex(client, index, timeout_s)`, mỗi lớp có `from_settings(s)`.

- [ ] **Step 1: Viết test thất bại** với fake client (`search(index, body, request_timeout)` trả `{"hits":{"hits":[...]}}`):
  - OCR: `_source.path = "D:/AIC2025/keyframes/Videos_L15/L15_V018/1234.jpg"`, `text="BÃO SỐ 3"`, `_score=7.5` → `OcrHit(KeyframeRef("L15_V018",1234), 7.5, "BÃO SỐ 3")`; body gửi đi `{"size": k, "query": {"match": {"text": q}}}`.
  - ASR: `_source = {"video_id":"L15_V018","scene_start":100,"scene_end":250,"text":"giá xăng"}`, `_score=3.2` → `TranscriptHit("L15_V018",100,250,3.2,"giá xăng")`; body có `"fuzziness": "AUTO"` và `_source` như code cũ.
  - Hit OCR có `path` không nhận dạng được → bị bỏ, có log WARNING.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** (truyền `request_timeout=timeout_s`; `ping()` gọi `client.info()`). **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(adapters): elastic OCR and ASR indexes`

Ghi chú: ASR không còn ghép đường dẫn `D:\AIC2025\...`; ánh xạ ASR → keyframe làm ở `fusion` (Task 10) và ở route `/api/asr` (Task 12, dùng `KeyframeRef(video_id, start_frame)`).

---

### Task 8: Adapter MongoDB lọc vật thể (sửa lỗi + 1 truy vấn)

**Files:**
- Create: `adapters/mongo_objects.py`, `tests/unit/test_mongo_objects.py`

**Interfaces:**
- Produces: `MongoObjectTagStore(collection: pymongo.collection.Collection)` + `from_settings(s)`; thoả `ObjectTagStore`.

Dữ liệu Mongo hiện có dạng `{"video_id": "K09_V028", "keyframe_id": "39125.jpg", "class": "person"}`.

- [ ] **Step 1: Viết test thất bại** dùng `mongomock.MongoClient().db.objs` nạp: (V1,10.jpg,person), (V1,10.jpg,car), (V1,20.jpg,person), (V2,30.jpg,dog):
  - `require_all=False, classes=["person"]` trên refs `[V1/10, V1/20, V2/30]` → `{V1/10, V1/20}`.
  - `require_all=True, classes=["person","car"]` → `{V1/10}`.
  - `classes=["Person "]` (hoa + khoảng trắng) → chuẩn hoá thành `"person"`, kết quả như ca 1.
  - `refs=[]` hoặc `classes=[]` → `set()` và **không** gọi Mongo (fake đếm số lần gọi `aggregate`).
  - Đúng **1** lần gọi `aggregate` cho 3 refs.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** bằng một pipeline:

```python
[{"$match": {"video_id": {"$in": video_ids}, "keyframe_id": {"$in": keyframe_names},
             "class": {"$in": classes}}},
 {"$group": {"_id": {"v": "$video_id", "k": "$keyframe_id"}, "classes": {"$addToSet": "$class"}}}]
```
rồi chỉ giữ cặp `(video_id, keyframe_id)` có trong `refs`, với `require_all` thì `set(classes) <= set(doc["classes"])`. `ping()` = `collection.database.client.admin.command("ping")`.
- [ ] **Step 4: Run** → PASS. **Step 5: Commit** `fix(adapters): object filter in a single aggregation`

---

### Task 9: Viết lại truy vấn, dịch, trợ lý Gemini

**Files:**
- Create: `adapters/translation.py`, `adapters/gemini.py`, `services/query_rewrite.py`, `tests/unit/test_query_rewrite.py`, `tests/unit/test_gemini.py`

**Interfaces:**
- Produces:
  - `GoogleTranslatorAdapter()` thoả `Translator` (deep-translator, `source="auto", target="en"`, cache 512).
  - `GeminiQueryAssistant(client: genai.Client, model: str)` thoả `QueryAssistant`; giữ nguyên system prompt hiện có trong `backend/gemini_services.py`.
  - `@dataclass RewrittenQuery: original: str; translated: str; prompt: str; warnings: list[str]`
  - `QueryRewriter(translator: Translator, synonyms: Callable[[str], list[str]] = wordnet_synonyms)` với `rewrite(text: str, expand: bool) -> RewrittenQuery`; hàm `wordnet_synonyms(word: str) -> list[str]`.

- [ ] **Step 1: Viết test thất bại** `test_query_rewrite.py` (translator giả, synonyms giả `{"dog": ["domestic_dog"], "run": ["sprint"]}`):
  - Văn bản chỉ ASCII chữ/số/khoảng trắng (`"dog run"`) → **không** gọi translator; `translated == "dog run"`.
  - `"chó chạy"` → gọi translator, trả `"dog run"`.
  - `expand=True` → `prompt == "Find images related to 'dog run'. Scene may include: dog domestic_dog run sprint."` (đúng định dạng cũ: 5 từ đầu, tối đa 1 đồng nghĩa mỗi từ, bỏ trùng giữ thứ tự).
  - `expand=False` → `prompt == translated`.
  - Translator ném lỗi → `translated == original` và `warnings == ["translation_failed"]`.
- [ ] **Step 2: Viết test thất bại** `test_gemini.py` với client giả: response có `.text = "  a red car  "` → `refine` trả `"a red car"`; client ném lỗi → `refine` ném `RuntimeError` (route sẽ trả 502 — không trả chuỗi lỗi như code cũ).
- [ ] **Step 3: Run** → FAIL. **Step 4: Implement.** `wordnet_synonyms` gọi `nltk.corpus.wordnet`; **không** tự `nltk.download` lúc import — dữ liệu WordNet được cài sẵn trong Docker (Task 15) và hướng dẫn trong README. **Step 5: Run** → PASS.
- [ ] **Step 6: Commit** `feat(services): query rewriting and gemini assistant`

---

### Task 10: Hợp nhất điểm (giữ hành vi cũ, sửa next-queries)

**Files:**
- Create: `services/fusion.py`, `tests/unit/test_fusion.py`

**Interfaces:**
- Produces:
  - `DEFAULT_WEIGHTS = (0.7, 0.15, 0.15)`
  - `weighted_sum_fuse(vector_hits: list[VectorHit], ocr_hits: list[OcrHit], asr_hits: list[TranscriptHit], weights: tuple[float, float, float] = DEFAULT_WEIGHTS) -> list[SearchResult]` (sắp xếp giảm dần theo `combined_score`, ổn định theo `ref` khi bằng điểm)
  - `apply_next_query_boost(results: list[SearchResult], next_hits: list[VectorHit], threshold: float = 0.5, overlap_bonus: float = 0.5, new_weight: float = 0.4) -> list[SearchResult]`

- [ ] **Step 1: Viết test thất bại:**
  - Vector `[A:0.9, B:0.5]` → điểm `A=0.63, B=0.35` (`pytest.approx`), `components["vector"]` = điểm thô.
  - Thêm OCR `A:10.0, C:4.0` → `A = 0.63 + 1.5`, `C = 0.6` (C chỉ có OCR vẫn xuất hiện, có `ocr_text`), thứ tự `A, C, B`.
  - ASR `TranscriptHit("L01_V001", 5, 15, 2.0, "x")` cộng `0.3` cho mọi kết quả cùng video có `5 <= frame <= 15`, không cộng cho frame 16, gán `asr_text`.
  - `apply_next_query_boost`: hit `A:0.8` trùng → `A += 0.5`; hit `D:0.7` mới → thêm `D` với điểm `0.28`; hit `E:0.4` (≤ 0.5) → bỏ; kết quả không có ref trùng lặp.
  - Danh sách rỗng ở mọi đầu vào → `[]`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(services): legacy-compatible fusion and next-query boost`

---

### Task 11: `SearchService` và `ContextService`

**Files:**
- Create: `services/search.py`, `services/context.py`, `adapters/keyframes_fs.py`, `tests/conftest.py` (fakes cho mọi port), `tests/unit/test_search_service.py`, `tests/unit/test_context_service.py`

**Interfaces:**
- Consumes: mọi port (Task 4), `QueryRewriter` (Task 9), `weighted_sum_fuse`, `apply_next_query_boost` (Task 10).
- Produces:
  - `SearchService(embedder, vectors, ocr, asr, objects, rewriter, timeout_s: float)` với `search(req: SearchRequest) -> SearchResponse` và `search_by_image(image: Image.Image, top_k: int) -> SearchResponse`.
  - `ContextService(catalog: KeyframeCatalog)` với `neighbors(frame_id: str, radius: int = 12) -> list[KeyframeRef]` (ném `InvalidInputError` nếu `frame_id` không parse được, `NotFoundError` nếu không có frame).
  - `FsKeyframeCatalog(root: Path)` thoả `KeyframeCatalog` (liệt kê `^\d+\.jpg$` trong `root/video_id`).

Luồng `search` (giữ hành vi cũ):
1. `query` rỗng và `ocr_query` có → chỉ OCR, mỗi `OcrHit` thành `SearchResult` với `combined_score = score`.
2. `query` rỗng và không có `ocr_query` → `InvalidInputError("No query or image provided.")`.
3. Ngược lại: `rewriter.rewrite(query, req.use_expanded_prompt)` → `encode_text` → `vectors.search`; song song (ThreadPoolExecutor, mỗi future `result(timeout=timeout_s)`) chạy OCR (nếu có `ocr_query`), ASR (nếu có `audio_query`), và mỗi `next_queries[i]` (rewrite + encode + search); fuse; boost next; cắt `top_k`; nếu có `objects` → `objects.keyframes_with_objects(...)` và giữ kết quả thuộc tập đó.
4. Mỗi nhánh lỗi/timeout → log `exception` kèm tên nhánh và thêm warning: `"vector_search_failed"`, `"ocr_failed"`, `"asr_failed"`, `"next_query_failed:<query>"`, `"object_filter_failed"` (khi lọc lỗi: **giữ kết quả chưa lọc**), cộng warnings của rewriter.

- [ ] **Step 1: Viết test thất bại** `test_search_service.py` (fakes trong `conftest.py`):
  - Ca đầy đủ: vector + OCR + ASR → thứ tự và điểm khớp `weighted_sum_fuse` trên cùng dữ liệu; `translated_query`, `expanded_prompt` được điền.
  - **Review Focus 2:** fake OCR ném `ConnectionError` → vẫn có kết quả vector, `"ocr_failed" in warnings`. Fake ASR `time.sleep(0.2)` với `timeout_s=0.05` → `"asr_failed" in warnings`, tổng thời gian < 0.2s.
  - Vector lỗi → `results == []` (khi không có OCR), `"vector_search_failed" in warnings`, **không** ném.
  - Lọc vật thể: chỉ giữ refs được store trả về; store ném lỗi → giữ nguyên kết quả + `"object_filter_failed"`.
  - Next queries `["b"]` → `apply_next_query_boost` được áp (kiểm tra ref mới xuất hiện).
  - Chỉ `ocr_query` → kết quả OCR-only; không gì cả → `InvalidInputError`.
  - `top_k=2` → tối đa 2 kết quả.
  - `search_by_image` → gọi `encode_image` rồi `vectors.search`; điểm `combined_score == score`.
- [ ] **Step 2: Viết test thất bại** `test_context_service.py` (catalog giả có frames `0..100` bước 5 của `L01_V001`):
  - `neighbors("L01_V001_00050")` → `idx(50)=10`, lát `[max(0, 10-12) : 10+13]` bị cắt ở hai đầu danh sách → đủ 21 refs, frame đầu 0, frame cuối 100. Thêm ca catalog `0..500` bước 5 → `neighbors("L01_V001_00250")` trả đúng 25 refs, từ 190 đến 310.
  - `neighbors("L01_V001_00051")` → `NotFoundError`; `neighbors("garbage")` → `InvalidInputError`.
  - `FsKeyframeCatalog` trên `tmp_path` với file `2.jpg, 10.jpg, x.png` → `[2, 10]`; video không tồn tại → `NotFoundError`.
- [ ] **Step 3: Run** → FAIL. **Step 4: Implement.** **Step 5: Run** `uv run pytest apps/api --cov=heliosearch_api.services --cov=heliosearch_api.adapters --cov-fail-under=70` → PASS.
- [ ] **Step 6: Commit** `feat(services): resilient search orchestration and frame context`

---

### Task 12: Routes, container, thay thế backend cũ

**Files:**
- Create: `container.py`, `api/deps.py`, `api/routes_search.py`, `api/routes_context.py`, `api/routes_assistant.py`, `tests/unit/test_routes.py`, `tests/integration/test_live.py`
- Modify: `main.py`, `api/routes_health.py` (thêm `/readyz`)
- Delete: `backend/` (toàn bộ, gồm `dres.py`)

**Interfaces:**
- Consumes: `Settings`, mọi adapter `from_settings`, `SearchService`, `ContextService`, `GeminiQueryAssistant`.
- Produces: `@dataclass Container: settings; search: SearchService; context: ContextService; assistant: QueryAssistant | None; health_checks: dict[str, Callable[[], None]]`, `build_container(s: Settings) -> Container`; `create_app(container: Container | None = None) -> FastAPI` (None → `build_container(get_settings())` trong lifespan). `url_for(ref: KeyframeRef, media_base_url: str) -> str` trong `api/deps.py`.

Hợp đồng response `/api/search` (mỗi phần tử `results`):
`{"frame_id","path","url","video_id","frame","combined_score","components","ocr_text","asr_text"}` + mức trên cùng `{"status":"ok","results":[...],"warnings":[...],"translated_query","expanded_prompt"}`. Lỗi: `{"status":"error","message":...}` với mã 400 (`InvalidInputError`, ảnh hỏng), 404 (`NotFoundError`), 422 (validation), 502 (trợ lý lỗi), 500 (khác, message chung — không lộ chi tiết nội bộ).

- [ ] **Step 1: Viết test thất bại** `test_routes.py` dùng `create_app(container_with_fakes)`:
  - `POST /api/search` form `query=dog, topk=10` → 200, phần tử đầu có `path == "L01_V001/10.jpg"`, `frame_id == "L01_V001_00010"`, `url == "http://test/frames/L01_V001/10.jpg"`.
  - **Review Focus 1:** vector fake trả `[]` → 200, `results == []`.
  - **Review Focus 5:** `topk=0` và `topk=5000` → 422; upload `image` là bytes `b"not an image"` với `query=""` → 400.
  - Form `objects="person\ncar"` → `SearchRequest.objects == ["person","car"]`; `next_q="a\nb"` → `next_queries == ["a","b"]`.
  - Không query, không ảnh → 400 `{"status":"error","message":"No query or image provided."}`.
  - `GET /api/context/L01_V001_00050` → 200 `{"status":"ok","neighbors":[{"frame_id":..., "path": "L01_V001/0.jpg"}, ...]}`; frame không có → 404.
  - `POST /api/asr` → kết quả có `video_id, scene_start, scene_end, text, asr_score, path, url` (path từ `KeyframeRef(video_id, start_frame)`).
  - `POST /api/chatbot` → `{"reply": "..."}`; trợ lý `None` → 503; trợ lý ném lỗi → 502.
  - `GET /readyz`: mọi check ok → 200 `{"status":"ok","checks":{"zilliz":"ok",...}}`; một check ném → 503 và check đó `"error"`.
  - CORS: preflight từ `http://localhost:8080` được phép; từ `http://evil.example` không có header `access-control-allow-origin`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** `/frames` mount `StaticFiles(settings.keyframe_root)` chỉ khi thư mục tồn tại (log WARNING nếu không). Ảnh upload: mở bằng PIL trong `try`, lỗi `UnidentifiedImageError` → `InvalidInputError`. Exception handlers cho `InvalidInputError`, `NotFoundError`, `RequestValidationError` (trả `status:error`).
- [ ] **Step 4: `tests/integration/test_live.py`** (`@pytest.mark.integration`, skip nếu thiếu `HELIO_ZILLIZ_URI`): `build_container(get_settings())`, `/readyz` → 200; tìm `"news anchor"` → ≥ 1 kết quả.
- [ ] **Step 5: Run** unit → PASS. Xoá `backend/`, bỏ `extend-exclude` ở ruff; `uv run ruff check . && uv run mypy apps packages` → sạch.
- [ ] **Step 6: Kiểm tra thực tế (cần `.env` với khoá mới + trọng số BEiT-3 + keyframe):** `uv run uvicorn heliosearch_api.main:app --port 7860` → `curl http://127.0.0.1:7860/readyz` trả 200; `uv run pytest -m integration` → PASS. Nếu máy chưa có dữ liệu, ghi rõ bước này chưa chạy.
- [ ] **Step 7: Commit** `feat(api): routes on new services; remove legacy backend and DRES`

---

### Task 13: Chuyển giao diện cũ sang `apps/web`

**Files:**
- Create: `apps/web/` (chuyển `fe/index.html`, `fe/script.js`, `fe/style.css`, `fe/object_list.csv` bằng `git mv`), `apps/web/config.js`
- Delete: `fe/`

- [ ] **Step 1:** `config.js`: `window.HELIO_CONFIG = { apiBase: "http://127.0.0.1:7860" };`, nạp trước `script.js` trong `index.html`. `script.js`: `const API_BASE = window.HELIO_CONFIG.apiBase;`.
- [ ] **Step 2:** Xoá khối `.qa-export` (DRES) trong `index.html`, mọi handler `submit-kis/qa/trake`, hằng `DRES_BASE`, các nút `modalSubmit*` trong modal context, và đoạn tự điền `videoIdMain/frameIdMain`. Xoá mã đã comment-out (khối `// async function openContext`…).
- [ ] **Step 3:** Hiển thị `warnings` từ `/api/search`: nếu mảng không rỗng, chèn một dòng cảnh báo phía trên lưới kết quả (ví dụ "⚠️ Một số nguồn bị lỗi: ocr_failed").
- [ ] **Step 4: Kiểm tra:** `grep -rn "dres\|submit-kis\|DRES_BASE" apps/web` → không có kết quả. Mở `apps/web/index.html` qua nginx (Task 15) hoặc `python -m http.server 8080 -d apps/web`, tìm một truy vấn: lưới hiển thị ảnh, bấm ảnh mở context, không lỗi console.
- [ ] **Step 5: Commit** `refactor(web): move legacy UI to apps/web, drop DRES, show warnings`

---

### Task 14: Bộ đánh giá chất lượng tìm kiếm

**Files:**
- Create: `eval/pyproject.toml` (`heliosearch-eval`, phụ thuộc `httpx`), `eval/src/heliosearch_eval/metrics.py`, `eval/src/heliosearch_eval/run.py`, `eval/queries.example.jsonl`, `eval/tests/test_metrics.py`

**Interfaces:**
- Produces:
  - Định dạng mỗi dòng JSONL: `{"id": str, "query": str, "ocr_query"?: str, "audio_query"?: str, "answers": [{"video_id": str, "frame_start": int, "frame_end": int}]}`
  - `is_hit(result: dict, answers: list[dict]) -> bool` (khớp `video_id` và `frame_start <= frame <= frame_end`)
  - `recall_at_k(hits: list[list[bool]], k: int) -> float`, `mrr(hits: list[list[bool]]) -> float`, `percentile(values: list[float], p: float) -> float`
  - CLI: `uv run python -m heliosearch_eval.run --queries eval/queries.jsonl --api http://127.0.0.1:7860 --topk 100` → in bảng Recall@{1,5,20,100}, MRR, latency p50/p95 và ghi `eval/reports/<UTC-timestamp>.json`.

- [ ] **Step 1: Viết test thất bại:** `hits=[[False,True,False],[False,False,False],[True]]` → `recall_at_k(hits,1)==1/3`, `recall_at_k(hits,2)==2/3`, `mrr(hits)==(0.5+0+1)/3`; `is_hit({"video_id":"L01_V001","frame":12}, [{"video_id":"L01_V001","frame_start":10,"frame_end":20}])` là `True`, frame 21 là `False`; `percentile([1,2,3,4],0.95)` = `3.85` (nội suy tuyến tính).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5:** `queries.example.jsonl` có 3 dòng mẫu đúng định dạng (dữ liệu giả). File thật `eval/queries.jsonl` do Giai đoạn 1 tạo (có thể bắt đầu từ truy vấn AIC cũ).
- [ ] **Step 6: Commit** `feat(eval): retrieval metrics and evaluation runner`

---

### Task 15: Docker và CI

**Files:**
- Create: `apps/api/Dockerfile`, `.dockerignore`, `infra/docker-compose.yml`, `infra/nginx.conf`, `.github/workflows/ci.yml`

- [ ] **Step 1: `apps/api/Dockerfile`**: `python:3.11-slim`; copy uv từ `ghcr.io/astral-sh/uv:0.5.11`; `uv sync --frozen --no-dev --package heliosearch-api`; `python -m nltk.downloader -d /usr/share/nltk_data wordnet omw-1.4`; user không phải root; `EXPOSE 7860`; `HEALTHCHECK` gọi `/healthz`; `CMD uvicorn heliosearch_api.main:app --host 0.0.0.0 --port 7860`. Trọng số BEiT-3 **không** nằm trong image — mount qua volume.
- [ ] **Step 2: `infra/docker-compose.yml`**: service `api` (`env_file: ../.env`, port `7860:7860`, volumes `../models:/app/models:ro`, `${HELIO_KEYFRAME_ROOT_HOST:-../data/keyframes}:/app/data/keyframes:ro`); service `web` (`nginx:1.27-alpine`, port `8080:80`, mount `../apps/web` và `nginx.conf`).
- [ ] **Step 3: Kiểm tra** `docker compose -f infra/docker-compose.yml up --build -d` → `curl localhost:7860/healthz` = `{"status":"ok"}`, `curl -I localhost:8080` = 200. Image API < 2.5GB (`docker image ls`).
- [ ] **Step 4: `.github/workflows/ci.yml`** (push + pull_request): job `quality` — `actions/checkout@v4`, `astral-sh/setup-uv@v4`, `uv sync --frozen`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy apps packages eval`, `uv run pytest --cov=heliosearch_api --cov-report=term`; job `secrets` — `gitleaks/gitleaks-action@v2` (`fetch-depth: 0`); job `docker` — build image API (không push).
- [ ] **Step 5: Kiểm tra** đẩy lên nhánh → cả 3 job xanh (job `secrets` sẽ **đỏ** cho tới khi xong Task 17 vì lịch sử cũ còn bí mật — ghi chú điều này trong PR).
- [ ] **Step 6: Commit** `build: docker images, compose and CI pipeline`

---

### Task 16: Tài liệu và đo baseline

**Files:**
- Create: `README.md`, `docs/architecture.md`, `docs/runbook.md`, `docs/adr/0001-cloud-first-with-adapters.md`, `eval/reports/baseline.md` (commit file này, thư mục `reports/*.json` bị ignore)

- [ ] **Step 1: `README.md`**: giới thiệu ngắn; yêu cầu (uv, Docker); chuẩn bị `.env` từ `.env.example`; đặt trọng số BEiT-3 vào `models/beit3/` (nguồn tải chính thức microsoft/unilm); chạy dev (`uv sync`, `uv run uvicorn ...`, `python -m http.server`) và bằng Docker; chạy test; chạy eval.
- [ ] **Step 2: `docs/architecture.md`**: sơ đồ thành phần hiện tại (mục 6 spec, phần đã làm), danh sách port/adapter, luồng một truy vấn. `docs/runbook.md`: xoay khoá, xử lý `/readyz` đỏ theo từng dịch vụ. ADR 0001: bối cảnh, quyết định "cloud-first + adapter", hệ quả.
- [ ] **Step 3: Đo baseline** (cần dữ liệu thật và `eval/queries.jsonl`): chạy CLI Task 14 trên API đang chạy → chép bảng kết quả + commit hash + ngày vào `eval/reports/baseline.md`. Nếu chưa có bộ truy vấn, ghi rõ trong file "chưa đo — chờ Giai đoạn 1".
- [ ] **Step 4: Commit** `docs: readme, architecture, runbook, ADR and baseline`

---

### Task 17: Xoá bí mật khỏi lịch sử git (cần xác nhận của người dùng)

Thao tác này **viết lại lịch sử và force-push** lên `origin/main` — không thể hoàn tác với người đã clone. Hỏi người dùng trong chat và chỉ làm khi được đồng ý rõ ràng; phương án thay thế: tạo repo mới sạch từ trạng thái hiện tại và lưu trữ repo cũ ở chế độ private.

- [ ] **Step 1:** Sao lưu: `git clone --mirror <origin> ../heliosearch-backup.git`.
- [ ] **Step 2:** Tạo `replacements.txt` (ngoài repo, trong scratchpad) chứa từng bí mật cũ dạng `<giá trị>==>REDACTED`; chạy `git filter-repo --replace-text <file> --invert-paths --path .env --path nltk_data`.
- [ ] **Step 3: Kiểm tra** `gitleaks git . --no-banner` → `no leaks found`.
- [ ] **Step 4:** Sau khi người dùng xác nhận lần nữa: `git push --force --all origin` và `git push --force --tags origin`. Job `secrets` trên CI chuyển xanh.

---

## Sau kế hoạch này

Giai đoạn 1 (phân tích nghiệp vụ) chạy song song, không cần code. Giai đoạn 3 (pipeline Kaggle + schema mới) sẽ có kế hoạch riêng, dựa trên các port `VectorStore`, `OcrIndex`, `AsrIndex`, `ObjectTagStore` và `Beit3Embedder` từ kế hoạch này.
