# TASKS — HELIOSEARCH

Danh sách task theo giai đoạn (`PROJECT_SPEC.md` mục 13). Mã `P<giai đoạn>.<số>`.

- `[ ]` chưa làm · `[~]` đang làm · `[x]` xong (kèm kết quả và số đo)
- `[Quyết định]` = mốc **chủ dự án quyết định**; agent chuẩn bị phương án + số đo rồi hỏi, không tự chốt.
- `[Chủ dự án]` = việc chỉ chủ dự án làm được (tài khoản, khoá, phỏng vấn).
- `plan F#` = Task # trong `docs/superpowers/plans/2026-11-27-phase-0-2-foundation.md` (chi tiết kỹ thuật dùng lại được).

Mẫu ghi kết quả:

```text
- [x] **P2a.4** <tên>: <file chính>; <quy tắc đã cài>; <test: số lượng, đối chiếu với gì>;
  <chạy thật: ngày, kết quả, số đo>; <phần để lại>.
```

---

## G-1. Khởi tạo và đặc tả

- [x] **P-1.1** Chuyển đặc tả v2 sang `PROJECT_SPEC.md` v3.0-draft theo khung 12.2; thêm N1–N9, M1–M7, định nghĩa chỉ số, S1–S15, bảng quyết định D1–D16 (2026-11-30).
- [x] **P-1.2** `AGENTS.md` (+ `CLAUDE.md` trỏ tới), `SKILLS_MANIFEST.md`, `docs/TASKS.md`, `docs/QUY_TRINH_AP_DUNG.md`, `docs/decisions/` với ADR-001 (2026-11-30).
- [x] **P-1.3a** Rà các mục [PROPOSED] cùng chủ dự án (2026-11-30): chốt D5, D7, D11, D12, D13, nhân lực 1 người không hạn; chốt hướng D9 (partition `collection_group`), D10, D14, D16, persona, API `/v1`. Ghi vào spec 14.1.
- [x] [Quyết định] **P-1.3** Chủ dự án duyệt `PROJECT_SPEC.md` v3.0, gồm 5.3–5.4 (2026-11-30). **Cổng G-1 đã qua.**
- [ ] [Chủ dự án] **P-1.4** Trả lời D1–D4 (quyền dùng video, ngân sách, người dùng thử, số lô đưa vào MVP). D3 cần trước G1; D1, D2, D4 cần trước G2b.

## G0. Chuẩn bị môi trường

**Khẩn cấp bảo mật — làm trước mọi việc khác** (H1):

- [ ] [Chủ dự án] **P0.1** Thu hồi và tạo lại **toàn bộ** khoá: Gemini, Zilliz, 2 khoá Elastic, MongoDB, DRES. Xác nhận khoá cũ đã vô hiệu.
- [ ] **P0.2** Gỡ bí mật khỏi code → biến môi trường `HELIO_*`; `.env.example`; bỏ track `.env`; thêm `.env`, `__pycache__/`, `*.pyc`, `nltk_data/`, `fe/fe.zip` vào `.gitignore`. (plan F1)
- [ ] [Quyết định] **P0.3** D15: xoá bí mật khỏi lịch sử git (filter-repo + force-push) hay tạo repo sạch mới. (plan F17)
- [ ] **P0.4** gitleaks trên toàn lịch sử → 0 phát hiện (sau P0.3).

**Khung kỹ thuật:**

- [ ] **P0.5** uv workspace, Python 3.11 ghim, lockfile; torch CPU index. (plan F2)
- [ ] **P0.6** ruff, mypy, pytest, pre-commit (cùng phiên bản đã ghim). (plan F2)
- [ ] **P0.7** Khung thư mục theo spec 5.4 + import-linter với các contract spec 5.3; test cố tình vi phạm để xác nhận bị chặn.
- [ ] **P0.8** Settings có kiểu (pydantic-settings), đọc env; log JSON có `trace_id`, che trường nhạy cảm; middleware `X-Trace-Id`. (plan F3)
- [ ] **P0.9** Docker Compose cho API (cổng chỉ 127.0.0.1); không có CSDL cục bộ vì dùng cloud (ADR-001).
- [ ] [Chủ dự án] **P0.10** Tạo user **chỉ đọc** trên Zilliz (RBAC) và MongoDB Atlas cho đường phục vụ; user ghi riêng cho loader.
- [ ] **P0.11** Script kiểm tra quyền: user chỉ đọc bị từ chối khi insert/delete (chạy được với cloud; tự bỏ qua khi thiếu env).
- [ ] **P0.12** CI: pre-commit, import-linter, unit test, gitleaks; action ghim SHA, quyền tối thiểu. (plan F15) **Cổng G0: CI xanh trên khung chưa có logic; gitleaks sạch.**

## G1. Khảo sát dữ liệu và miền

- [ ] **P1.1** Manifest dữ liệu cũ (`docs/data/raw_manifest.md`): collection Zilliz, index Elastic, collection Mongo, thư mục keyframe, 2 file FPS — số bản ghi, kích thước, schema, thời điểm. Chỉ đọc.
- [ ] **P1.1b** Manifest video gốc Kaggle `HTV-Dataset-p1` (162 GB, `Videos_Kxx/video/Kxx_Vyyy.mp4`, không metadata): chạy notebook Kaggle chỉ đọc với ffprobe → danh sách file, kích thước, thời lượng, FPS, độ phân giải, checksum; đối chiếu với `videos_fps_1.csv` và với vector store cũ.
- [x] [Quyết định] **P1.1c** D17: dữ liệu không có metadata → chỉ tìm theo nội dung; D18: không có đăng nhập (2026-11-30, spec v3.1).
- [ ] **P1.2** Script profiling chỉ đọc → `docs/data/profiling.json` + `.md`: null, trùng, grain, định dạng `path`, phân phối theo video; trả lời mọi điểm [CHỜ PROFILING] ở spec 3.1.
- [ ] **P1.3** `docs/data/data_dictionary.md` + `docs/data/data_quality.md` với mã Q1, Q2, …
- [ ] **P1.4** Spike Zilliz tiếng Việt: ICU tokenizer, asciifolding (`đ`→`d`?), BM25 trên gói miễn phí bằng `run_analyzer` → kết luận cho D6.
- [ ] [Chủ dự án] **P1.5** Phỏng vấn 3–5 người dùng tiềm năng (cần D3) → `docs/business/personas.md`, user stories; điều chỉnh MoSCoW nếu cần.
- [ ] **P1.6** Công cụ gán nhãn đơn giản + hướng dẫn gán nhãn; [Chủ dự án] gán **bộ vàng tìm kiếm v0 ≥ 50 truy vấn** (`eval/search_golden.jsonl`) phủ các loại ở spec 12.
- [ ] **P1.7** Bộ chấm tìm kiếm (Recall@K, MRR, p50/p95) viết độc lập với code hệ thống; test trên fixture tính tay.
- [ ] [Quyết định] **P1.8** Chốt schema đích (D9), định dạng ID (D10), định nghĩa chỉ số + τ (spec 4, D14). Ghi ADR-002 (schema), ADR-003 (ID + thời gian), ADR-004 (định nghĩa chỉ số). **Cổng G1.**
- [ ] **P1.9** Skill `heliosearch-data`.

## G2a. Lõi tìm kiếm — giữ hành vi cũ, đo baseline

- [ ] **P2a.1** Domain model + port. (plan F4)
- [ ] **P2a.2** Gói BEiT-3 chỉ suy luận + `Beit3Embedder`. (plan F5)
- [ ] **P2a.3** Adapter Zilliz (đọc collection cũ), Elastic OCR/ASR, chuẩn hoá đường dẫn keyframe lạ theo Q#. (plan F6, F7)
- [ ] **P2a.4** Adapter Mongo lọc vật thể — sửa H3, gộp về 1 truy vấn (H6). (plan F8)
- [ ] **P2a.5** Viết lại truy vấn, dịch, trợ lý Gemini; dịch lỗi → văn bản gốc + warning. (plan F9)
- [ ] **P2a.6** Fusion giữ trọng số cũ 0.7/0.15/0.15; sửa next-queries (H4); test characterization. (plan F10)
- [ ] **P2a.7** `SearchService`, `ContextService`; nhánh lỗi → warnings. (plan F11)
- [ ] **P2a.8** Routes + container, giữ hợp đồng API cũ; bỏ DRES; S1–S7, S15. (plan F12)
- [ ] **P2a.9** Chuyển giao diện cũ sang `apps/web`, bỏ nút DRES; xoá file trùng (H7). (plan F13)
- [ ] **P2a.10** Đo **baseline** trên bộ vàng v0: Recall@{1,5,20,100}, MRR, p50/p95, theo loại truy vấn → `docs/evaluation/baseline.md`. (plan F14, F16)
- [ ] **P2a.11** README theo trạng thái hiện tại; `docker compose up` trên máy sạch chỉ với `.env`. **Cổng G2a.**

## G2b. Pipeline và schema mới

- [ ] [Quyết định] **P2b.0** Cần D1, D2, D4 trước khi bắt đầu.
- [ ] **P2b.1** `apps/pipeline`: interface `Stage`, CLI, chạy cục bộ trên video ngắn (CPU).
- [ ] **P2b.2** Các stage spec 8.8 bước 2–8; notebook Kaggle mỏng gọi CLI.
- [ ] **P2b.3** Tạo collection `keyframes`, `segments` theo ADR-002; loader idempotent có kiểm manifest + checksum; S14.
- [ ] **P2b.4** Chuyển dữ liệu AIC cũ sang schema mới; test so tổng: số keyframe/segment sau chuyển = trước chuyển (trừ bản ghi gắn cờ Q#).
- [ ] **P2b.5** Chạy pipeline trên một lô `Kxx` đầy đủ; đo GPU/giờ video và dung lượng Zilliz/giờ video; ngoại suy cho toàn bộ 162 GB.
- [ ] [Quyết định] **P2b.6** D6: ngừng Elastic (theo kết quả P1.4 + P2b.4). ADR-005. **Cổng G2b.**
- [ ] **P2b.7** Skill `heliosearch-pipeline`.

## G2c. Tìm kiếm v2

- [ ] **P2c.1** Lọc trong truy vấn (vật thể `ARRAY_CONTAINS_*`, lô, video, nguồn).
- [ ] **P2c.2** Hybrid search trên `segments` + `RrfFusion`; gom theo shot với quy tắc chống fan-out; test fan-out.
- [ ] **P2c.3** Chuỗi sự kiện (F12), tìm bằng ảnh (F11).
- [ ] **P2c.4** Mở rộng bộ vàng tìm kiếm lên 100–200 truy vấn.
- [ ] [Quyết định] **P2c.5** So sánh BEiT-3 + dịch vs SigLIP 2 (vs ViCLIP-OT); PhoWhisper vs Whisper; WeightedSum vs RRF — cùng bộ, cùng máy → chốt D8. ADR-006.
- [ ] **P2c.6** API `/v1` (OpenAPI, phân trang, mã lỗi thống nhất); contract test từng adapter. **Cổng G2c: vượt baseline, p95 ≤ 2 s.**

## G3. Khung điều phối LLM

- [ ] [Quyết định] **P3.1** Bản thử nhỏ + ADR-007: code điều phối, không đa agent (D16); sync/async cho SSE.
- [ ] **P3.2** Contract `RetrievalResult`, `RagContext`, `DraftAnswer`, `CheckedAnswer` (spec 6.3).
- [ ] **P3.3** Port `LlmClient` structured output + adapter Gemini; ghim model id; log model thực sự phục vụ; gọi API thật ngay.
- [ ] **P3.4** `ParseQuestion` (truy vấn, nguồn, vật thể) + kiểm tra lại bằng code; S12: câu hỏi nhắc kênh/ngày → không lọc, có cảnh báo.
- [ ] **P3.5** Ngân sách + timeout (spec 6.4), `trace_id` xuyên suốt, đếm token.
- [ ] **P3.6** `/v1/answer` tối thiểu: truy hồi → ngữ cảnh đánh mã → sinh → CitationChecker tầng 1. **Cổng G3: chạy end to end với Gemini thật, có số đo thời gian + token.**
- [ ] **P3.7** Skill `heliosearch-orchestration`.

## G4–G5. Hỏi đáp và tóm tắt

- [ ] [Quyết định] **P4.1** Chốt quyết định nghiệp vụ RAG: ngôn ngữ đầu ra, có lưu hội thoại không, số ảnh/ngữ cảnh. ADR-008.
- [ ] **P4.2** Reranker; ngữ cảnh đa phương thức; khối dữ liệu đánh dấu; S8–S11.
- [ ] **P4.3** SSE stream; rate limit endpoint LLM (429 + `Retry-After`).
- [ ] **P4.4** Bộ vàng RAG 50–100 câu (`eval/rag_golden.jsonl`) + bộ chấm; đo M3–M5.
- [ ] **P5.1** `SummarizeBroadcast` (theo khúc, cache theo `video_id` + `prompt_version` + `model`); S13; bộ vàng tóm tắt.
- [ ] **P5.2** Kiểm tra tầng 2 (lời gọi riêng) nếu tầng 1 chưa đủ đạt M5.
- [ ] **P5.3** Chốt ngân sách theo số đo. **Cổng G4–G5: S8–S13 đạt; M3–M5.**

## G6. Đánh giá, sản phẩm web, phát hành

- [ ] [Quyết định] **P6.1** Wireframe 5 màn hình (tìm kiếm, hỏi đáp, chi tiết, tóm tắt, quản trị pipeline + bộ sưu tập); người dùng góp ý; chốt D11.
- [ ] **P6.2** Web React + TS (không đăng nhập, D18); Playwright E2E luồng chính.
- [ ] **P6.3** Mở rộng bộ vàng (ca ngoài phạm vi, đầu vào độc hại); báo cáo `docs/evaluation_report.md`.
- [ ] **P6.4** Rà soát bảo mật STRIDE trên từng ranh giới tin cậy; test cho N1–N9.
- [ ] **P6.5** `docs/licenses.md`; README; ghim phiên bản thư viện, model, dữ liệu; log khởi động ghi phiên bản.
- [ ] [Chủ dự án] **P6.6** UAT 3–5 người dùng; sửa lỗi; đo M7.
- [ ] **P6.7** Dựng lại từ đầu trong môi trường sạch, chạy đủ test, không test nào bị bỏ qua. **Cổng phát hành.**
- [ ] **P6.8** Skill `heliosearch-eval-safety`.

## G7. Vận hành

- [ ] [Quyết định] **P7.1** Chọn Azure hay AWS; staging + production; Terraform; CI/CD.
- [ ] **P7.2** Lên cloud sau lớp chặn truy cập (không có đăng nhập trong ứng dụng); tự động nạp lô mới (GitHub Actions → Kaggle → loader); cảnh báo pipeline lỗi.
- [ ] **P7.3** SLO + cảnh báo (độ trễ, lỗi, chi phí); dashboard từ log; sao lưu Mongo.
- [ ] **P7.4** Phản hồi người dùng gắn `trace_id` → ca vàng mới; chạy bộ vàng định kỳ và mỗi khi đổi model/prompt/dữ liệu. **Cổng: SLO độ trễ / lỗi / chi phí đạt trong 2 tuần liên tục.**
