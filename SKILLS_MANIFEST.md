# SKILLS_MANIFEST

Danh sách skill cho coding agent (Claude Code) trên HELIOSEARCH. Skill riêng của project nằm ở `.claude/skills/<ten-skill>/SKILL.md` (Claude Code tự nạp từ đây — thay cho `.agents/skills/` trong quy trình gốc).

Quy tắc: không cài trùng tên; ghi nguồn và phiên bản khi cài; skill riêng project chỉ viết **sau khi** quy tắc tương ứng được chủ dự án duyệt; không cài skill cho phần ngoài phạm vi.

## Đã có trong môi trường (plugin superpowers + Claude Code)

| Nhóm | Skill | Khi nào | Bước vòng lặp (quy trình mục 5) |
|---|---|---|---|
| Quy trình | `superpowers:using-superpowers` | Mọi phiên | 1 Đọc |
| Quy trình | `superpowers:brainstorming` | Task đổi thiết kế, tính năng mới | 2 Làm rõ |
| Quy trình | `superpowers:writing-plans` | Trước task nhiều bước | 3 Lập kế hoạch |
| Quy trình | `superpowers:using-git-worktrees` | Thay đổi lớn | 4 Cô lập |
| Quy trình | `superpowers:test-driven-development` | Mọi thay đổi hành vi | 5 Test trước |
| Quy trình | `superpowers:executing-plans`, `superpowers:subagent-driven-development` | Thực thi plan | 6 Hiện thực |
| Quy trình | `superpowers:verification-before-completion` | Trước khi báo xong | 7 Kiểm tra |
| Quy trình | `superpowers:systematic-debugging` | Test hỏng, hành vi lạ | 8 Gỡ lỗi |
| Quy trình | `superpowers:requesting-code-review`, `superpowers:receiving-code-review`, `code-review`, `simplify` | Trước merge | 9 Rà soát |
| Quy trình | `superpowers:finishing-a-development-branch` | Kết thúc nhánh | 11 Commit/PR |
| An toàn | `security-review` | Thay đổi chạm ranh giới tin cậy; G6 | 9 |
| Đánh giá | `dataviz` | Biểu đồ trong báo cáo đánh giá (G2a baseline, G2c so sánh, G6) | 10 Ghi lại |
| Chạy thử | `run` | Xác nhận thay đổi chạy trong app thật | 7 |

## Skill chung đã cài (P0.13)

Nguồn: [`addyosmani/agent-skills`](https://github.com/addyosmani/agent-skills), giấy phép MIT, bản phát hành 0.6.18,
commit `e997ac5b9a74eab332d5e9793bb38a38c8cfdd74`. Cài ngày 2026-11-30 vào `.claude/skills/<tên>/`, chép nguyên từng
thư mục; giữ nguyên cấu trúc thư mục gốc (kể cả `references/`); mỗi file được đối chiếu mã hash blob git của commit trên; mỗi thư mục kèm `LICENSE` (MIT yêu cầu giữ thông báo
bản quyền). Pre-commit bỏ qua các thư mục này để giữ nguyên nội dung gốc. Chỉ là Markdown, không có script hay hook.
Khi skill mâu thuẫn với `AGENTS.md`, `PROJECT_SPEC.md` hoặc ADR, tài liệu của project thắng.

| Skill | Bước vòng lặp / khi nào | Ghi chú |
|---|---|---|
| `incremental-implementation` | 6 Hiện thực lát mỏng | |
| `api-and-interface-design` | Thiết kế port, API `/v1` (G2a, G2c) | |
| `code-review-and-quality` | 9 Rà soát | Bổ sung cho `code-review`, `simplify` |
| `git-workflow-and-versioning` | 11 Commit/PR | Quy ước nhánh, commit theo AGENTS.md |
| `documentation-and-adrs` | 10 Ghi lại | ADR ở `docs/decisions/` |
| `security-and-hardening` | Ranh giới tin cậy, G3–G6 | Có phần LLM / prompt injection |
| `observability-and-instrumentation` | Log, trace, chỉ số | |
| `ci-cd-and-automation` | CI (G0), CD (G7) | |
| `performance-optimization` | Khi có số đo chậm | Quy trình gốc gọi là `performance` |
| `shipping-and-launch` | G6–G7 | |

Cập nhật bản mới: chạy lại P0.13 với commit mới, đối chiếu hash, ghi lại commit và ngày ở đây.

## Trong quy trình gốc nhưng không cài — thay bằng tài liệu

`clean-architecture` (chỉ có plugin cộng đồng dạng MCP server + hook, không phải skill) và `secrets-management`
(không tìm thấy nguồn) không cài. Nội dung tương ứng lấy từ:

| Skill gốc | Thay bằng |
|---|---|
| clean-architecture | Spec 5.3; quy trình mục 4.4, 7; contract import-linter trong `pyproject.toml` |
| secrets-management | Spec 10; quy trình mục 10; AGENTS.md mục "Bí mật"; gitleaks + `tests/security/test_no_secrets_in_repo.py`; skill `security-and-hardening` (phần secrets) |

Các skill đã cài có nhắc tới hai skill cùng nguồn nhưng không cài: `debugging-and-error-recovery` → dùng
`superpowers:systematic-debugging`; `deprecation-and-migration` → chưa cần (chưa có API công khai để ngừng hỗ trợ).

Không cài toàn bộ repo dạng plugin: kéo theo 16 skill khác, trong đó `test-driven-development` trùng tên skill superpowers, và các lệnh `/ship`, `/review`, `/test` trùng lệnh có sẵn.

## Theo stack (khi đến giai đoạn)

| Stack | Giai đoạn | Ghi chú |
|---|---|---|
| FastAPI, Pydantic, pytest | G0 | Dùng tài liệu chính thức; chưa cần skill riêng |
| pymilvus / Zilliz | G1 (spike), G2b | Ghi kết quả spike vào ADR |
| Gemini (google-genai) | G3 | Structured output; ghim model id |
| React + TS (frontend) | G6 (P6.2) | Ứng viên cùng nguồn P0.13: `frontend-ui-engineering`, `accessibility-engineering` (MIT). Cài khi bắt đầu P6.2 theo cách P0.13 (ghim commit, đối chiếu hash, rà nội dung, chủ dự án chốt) |
| Docker, GitHub Actions | G0 | Action ghim theo commit SHA |

## Skill riêng của project (tự viết)

| Skill | Viết khi | Nội dung | Trạng thái |
|---|---|---|---|
| `heliosearch-data` | Cuối G1, sau khi duyệt schema + ID | Định danh, đơn vị ms, grain video/shot/keyframe/segment, quy tắc chống fan-out, chuẩn hoá đường dẫn keyframe cũ, red flags theo mã Q# | Chưa |
| `heliosearch-orchestration` | Cuối G3 | Các bước RAG, contract, ngân sách, cách thêm bước/nhánh mới, mã trích dẫn | Chưa |
| `heliosearch-eval-safety` | G6 (bản đầu ở G2a cho phần tìm kiếm) | Cách gán nhãn bộ vàng, chạy bộ chấm, phân loại lỗi; mỗi kiểm soát an toàn N# trỏ tới code + test | Chưa |
| `heliosearch-pipeline` | Cuối G2b | Thêm `Stage`, phiên bản artifact, chạy trên Kaggle, nạp lại idempotent | Chưa |

## Không cần

Skill cho mobile, thanh toán, nhận diện khuôn mặt, DRES/cuộc thi — ngoài phạm vi (spec 2.3).
