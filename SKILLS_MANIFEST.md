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

## Trong quy trình gốc nhưng chưa cài — thay bằng tài liệu

Các skill `incremental-implementation`, `clean-architecture`, `api-and-interface-design`, `code-review-and-quality`, `git-workflow-and-versioning`, `documentation-and-adrs`, `security-and-hardening`, `secrets-management`, `observability-and-instrumentation`, `ci-cd-and-automation`, `performance`, `shipping-and-launch` chưa có trong môi trường. Tạm thời nội dung tương ứng lấy từ:

| Skill gốc | Thay bằng |
|---|---|
| clean-architecture, incremental-implementation | Spec 5.3; quy trình mục 4.4, 7 |
| git-workflow-and-versioning | AGENTS.md mục Git; quy trình mục 11 |
| documentation-and-adrs | Quy trình mục 6, 12.3; `docs/decisions/README.md` |
| security-and-hardening, secrets-management | Spec 10; quy trình mục 10; skill `security-review` |
| observability-and-instrumentation | Spec 6.6, 10 |

Tìm nguồn và cài: task **P0.13** trong `docs/TASKS.md`. Chủ dự án chốt nguồn trước, rồi ghi vào bảng dưới.

| Skill | Nguồn | Phiên bản | Ngày cài |
|---|---|---|---|
| — | — | — | — |

## Theo stack (khi đến giai đoạn)

| Stack | Giai đoạn | Ghi chú |
|---|---|---|
| FastAPI, Pydantic, pytest | G0 | Dùng tài liệu chính thức; chưa cần skill riêng |
| pymilvus / Zilliz | G1 (spike), G2b | Ghi kết quả spike vào ADR |
| Gemini (google-genai) | G3 | Structured output; ghim model id |
| React + TS (frontend) | G6 | Cân nhắc skill thiết kế frontend khi bắt đầu |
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
