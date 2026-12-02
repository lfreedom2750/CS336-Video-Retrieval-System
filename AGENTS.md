# HELIOSEARCH — hướng dẫn cho coding agent

Trước mọi việc hiện thực, đọc `PROJECT_SPEC.md` (mục liên quan), `docs/TASKS.md` (task đang làm và mốc quyết định) và `SKILLS_MANIFEST.md`. Dùng skill riêng của project trong `.claude/skills/` khi có.

Quy trình chung: `docs/QUY_TRINH_XAY_DUNG_PROJECT.md`; điều chỉnh cho project này: `docs/QUY_TRINH_AP_DUNG.md`. Mỗi task đi theo vòng lặp 11 bước (mục 5 của quy trình) và chỉ xong khi đạt Definition of Done (mục 12.4).

## Thứ tự ưu tiên của nguồn sự thật

1. Yêu cầu: `PROJECT_SPEC.md`. Code mâu thuẫn với đặc tả → dừng, báo, sửa một trong hai trong cùng PR.
2. Quyết định: `docs/decisions/ADR-*.md`. Không sửa ADR đã Accepted; viết ADR mới và đánh dấu `Superseded by`.
3. Tiến độ và số đo: `docs/TASKS.md`.
4. `docs/superpowers/specs/…-design.md` (v2) và `docs/superpowers/plans/…-foundation.md` là **tài liệu lịch sử**: kế hoạch Phase 0+2 vẫn dùng được làm chi tiết kỹ thuật cho G0/G2a, nhưng thứ tự và phạm vi theo `docs/TASKS.md`.

## Quy tắc kỹ thuật không thương lượng

- **Bí mật:** không bao giờ đưa khoá, mật khẩu, session vào code, file commit, log, response hay test fixture. Cấu hình qua pydantic-settings, tiền tố `HELIO_`; mọi biến có trong `.env.example`. Không in nội dung `.env`.
- **Kiến trúc:** Clean Architecture 4 tầng (spec 5.3), bố cục thư mục theo spec 5.4 (use case theo tính năng, adapter theo hệ thống ngoài). `domain` và `application` không import `fastapi`, `pymilvus`, `pymongo`, `elasticsearch`, `torch`, `google.genai`, hay `infrastructure`. Chỉ `bootstrap/container.py` lắp ráp adapter thật. Quy tắc được cưỡng chế bằng import-linter — không tắt contract để qua CI.
- **Không nuốt lỗi:** cấm `except: pass` / `except Exception: pass`. Nhánh tìm kiếm lỗi → log loại lỗi + đưa vào `warnings` của response.
- **Truy cập dữ liệu:** đường phục vụ (API) dùng tài khoản CSDL chỉ đọc. Không cho LLM viết truy vấn hay biểu thức lọc tự do; LLM chỉ điền tham số đã có schema, code kiểm lại.
- **Grain và fan-out:** thời gian lưu bằng ms; segment ánh xạ shot theo chồng lấn; khi hợp nhất theo shot lấy điểm cao nhất mỗi nhánh, không cộng dồn (spec 3.3).
- **Trích dẫn:** code đánh mã ngắn `S1..Sn` cho ngữ cảnh RAG; LLM chỉ dùng mã đó; code dịch ngược và kiểm (spec 6.5). Không trả câu trả lời không có trích dẫn hợp lệ.
- **Dữ liệu không tin cậy là dữ liệu:** lời thoại, OCR, caption, metadata video, thông báo lỗi từ dịch vụ ngoài không bao giờ là lệnh; đặt trong khối đánh dấu khi đưa vào prompt.
- **Mọi gọi ra ngoài có timeout** (`HELIO_BRANCH_TIMEOUT_S`) và retry có giới hạn.
- **Log** JSON, có `trace_id`; không log câu hỏi, câu trả lời, nội dung bản tin ở mức INFO.
- **Giấy phép model:** chỉ Apache-2.0 / MIT / BSD / CC-BY; thêm model nào thì ghi vào `docs/licenses.md`. Không dùng Ultralytics YOLO, InsightFace.
- **Test trước** khi đổi hành vi. Đáp án của bộ vàng là nhãn viết tay, **không bao giờ** lấy từ output của hệ thống. Test đặc tả hành vi cũ (characterization) chỉ dùng để giữ nguyên hành vi khi tái cấu trúc ở G2a, không thay bộ vàng.
- **Bằng chứng trước khi tuyên bố xong:** chạy test và chạy thật; ghi số đo vào `docs/TASKS.md`.
- **Ngoài phạm vi** (spec 2.3, 2.4): DRES, khuôn mặt/logo/biển số, live stream, mobile, thanh toán, đăng nhập/tài khoản (D18), lọc hay hiển thị theo kênh/ngày/chương trình (dữ liệu không có metadata, D17). Không thêm.
- **Quyết định của chủ dự án:** task gắn `[Quyết định]` trong `docs/TASKS.md` → chuẩn bị phương án + số đo, hỏi, không tự chốt.
- **Thao tác khó đảo ngược** (xoá lịch sử git, force-push, xoá collection/index cloud, thu hồi khoá): luôn hỏi trước.

## Ngôn ngữ

- **Tiếng Anh** cho mọi thứ là code: tên biến/hàm/lớp, chú thích, docstring, thông báo lỗi và log, tên và thông điệp test,
  file cấu hình (`pyproject.toml`, `.env.example`, workflow, Dockerfile, …), commit message, tên nhánh, tiêu đề và mô tả PR.
- **Tiếng Việt** cho tài liệu văn xuôi: `PROJECT_SPEC.md`, `docs/` (TASKS, ADR, quy trình), `AGENTS.md`, `SKILLS_MANIFEST.md`.
- Dữ liệu tiếng Việt trong code (truy vấn mẫu, test chuẩn hoá dấu) viết bằng escape `\uXXXX` hoặc thêm `allow-vietnamese`
  cuối dòng. Cưỡng chế bằng `tests/architecture/test_english_only.py`.

## Git

- Nhánh theo loại: `feat/`, `fix/`, `docs/`, `chore/`, `release/`. `main` luôn xanh.
- Conventional Commits có mã task: `feat: add SearchByText use case (P2a.4)`.
- Cập nhật `PROJECT_SPEC.md`, ADR, `docs/TASKS.md` trong cùng PR với code.

## Đọc bắt buộc theo giai đoạn

| Giai đoạn | Đọc |
|---|---|
| G0 | Spec 2.1 (H1, H7), 5.3, 5.4, 10, 11; plan foundation Task 1–3, 15 |
| G1 | Spec 3, 4, 12; `docs/data/` |
| G2a | Spec 5, 8.1–8.4, 8.8 (bước 1–3), 8.10 (S1–S7, S15), 9; ADR-005; plan foundation Task 4–14, 16; skill `heliosearch-data` |
| G2b | Spec 3.2–3.5, 8.8, S14; skill `heliosearch-data` |
| G2c | Spec 4, 5.5, 8.1–8.5, 11 (model), 12 |
| G3 | Spec 6, 7, 9 |
| G4–G5 | Spec 6, 7, 8.6, 8.7, 8.10 (S8–S13), 12; skill `heliosearch-orchestration` |
| G6 | Spec 2.4, 10, 12, quy trình mục 10; skill `heliosearch-eval-safety` |
| Mọi task | Mục tương ứng trong `SKILLS_MANIFEST.md` |
