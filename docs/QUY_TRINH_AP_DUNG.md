# Áp dụng quy trình cho HELIOSEARCH

Quy trình gốc: `docs/QUY_TRINH_XAY_DUNG_PROJECT.md` (lấy từ dự án khác). Tài liệu này chỉ ghi **phần khác** khi áp dụng cho HELIOSEARCH; phần không nhắc tới thì giữ nguyên.

## Biến thể đã chọn

"Ứng dụng có LLM/agent" (quy trình mục 13), giữ G-1 → G7. Khác ở chỗ lõi là **truy hồi đa phương thức** trên video thay vì truy vấn SQL trên dữ liệu có cấu trúc, và có thêm một **pipeline dữ liệu** (xử lý video trên Kaggle).

## Điều chỉnh

| Quy trình gốc | Áp dụng ở đây | Lý do |
|---|---|---|
| G0 bắt đầu bằng `git init` | G0 bắt đầu bằng **khẩn cấp bảo mật** (P0.1–P0.4): thu hồi khoá, gỡ `.env` và khoá viết cứng | Khoá đã nằm trong lịch sử git từ commit đầu (spec H1) |
| DB trong container, tài khoản owner/reader | Không có CSDL cục bộ (ADR-001). Tách quyền bằng **user chỉ đọc trên Zilliz và MongoDB Atlas**; loader dùng user ghi riêng | Hạ tầng cloud-first |
| Migration lên/xuống/lên trong CI | Thay bằng **loader idempotent** + kiểm tra manifest/checksum + test nạp lại không trùng (S14) | Zilliz/Mongo không có migration kiểu SQL |
| Tầng `raw` + `build_info` | Tầng raw = **video gốc (Kaggle `HTV-Dataset-p1`) + artifact có phiên bản** (`manifest.json`, `pipeline_version`); không sửa tại chỗ | Dữ liệu nguồn là video, không phải bảng |
| Định nghĩa chỉ số nghiệp vụ (tổng, tỉ lệ) | **Chỉ số chất lượng truy hồi và RAG**: hit với dung sai τ, Recall@K, MRR, trích dẫn hợp lệ, được nguồn hỗ trợ (spec 4) | Không có chỉ số kinh doanh |
| Truy vấn tham chiếu viết tay trên `raw` | **Bộ vàng gán nhãn tay**: người xem video, ghi `video_id` + khoảng thời gian. Bộ chấm viết độc lập với code hệ thống | "Đáp án độc lập" của bài toán tìm kiếm |
| Chống fan-out khi join | Chống **trùng shot** khi ghép segment ASR/OCR vào shot: lấy max mỗi nhánh, không cộng dồn (spec 3.3) | Tương tự về bản chất |
| G2 một khối | Tách **G2a** (tái cấu trúc giữ hành vi cũ + baseline), **G2b** (pipeline + schema mới), **G2c** (tìm kiếm v2 + chọn model) | Phải có baseline trước khi đổi bất cứ thứ gì; lõi xác định ở đây gồm cả pipeline |
| So sánh model ở G6 | So sánh model **embedding / ASR / fusion ở G2c**; G6 chỉ so model LLM nếu cần | Model truy hồi là lõi, không phải phần hoàn thiện |
| G1 chỉ dữ liệu | G1 gồm thêm **phỏng vấn người dùng** và **spike Zilliz tiếng Việt** | Đặc tả v2 để hai việc này song song với tái cấu trúc; quy trình đòi hiểu dữ liệu và miền trước |
| Đặc tả v2 làm khảo sát dữ liệu sau tái cấu trúc | **Đảo lại**: G1 (profiling + bộ vàng v0) trước G2a | Nguyên tắc 3, 8 của quy trình; tránh viết code trước khi hiểu dữ liệu |
| G3 multi-agent | **Code điều phối, không đa agent** (D16); LLM chỉ ở bước ngôn ngữ, structured output | Một miền, cần tất định và kiểm chứng trích dẫn |
| Bản chủ ở `docx/` + bản Markdown | `PROJECT_SPEC.md` **là bản chủ**; spec v2 trong `docs/superpowers/specs/` thành tài liệu lịch sử | Tránh hai nguồn sự thật |
| `.agents/skills/` | `.claude/skills/`; `CLAUDE.md` chỉ import `AGENTS.md` | Claude Code tự nạp từ các vị trí này |
| Skill kỹ thuật chung (clean-architecture, …) | Đã cài đủ: 10 skill từ `addyosmani/agent-skills` (P0.13); `clean-architecture`, `secrets-management`, `frontend-ui-engineering`, `accessibility-engineering` có mục điều chỉnh cho project (P0.15) — xem `SKILLS_MANIFEST.md` | Chủ dự án chốt 2026-11-30 |
| Mã task `P<giai đoạn>.<số>` | Giữ; G2 dùng `P2a.*`, `P2b.*`, `P2c.*`; thay ký hiệu bằng nhãn chữ `[Quyết định]` và `[Chủ dự án]` | |

## Giữ nguyên không đổi

Mười nguyên tắc (mục 1), vòng lặp task 11 bước (mục 5), quy trình ra quyết định và ADR (mục 6), mẫu LLM (mục 8), bảo mật STRIDE (mục 10), Git/CI (mục 11), Definition of Done (mục 12.4).
