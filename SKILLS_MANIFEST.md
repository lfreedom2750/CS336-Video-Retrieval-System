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

## Skill cài thêm, có điều chỉnh cho project (P0.15)

Cài ngày 2026-11-30 vào `.claude/skills/<tên>/`, mỗi thư mục kèm `LICENSE` gốc (MIT). Phần điều chỉnh nằm trong mục
`## HELIOSEARCH adaptation (read first)` ở đầu `SKILL.md` (viết tiếng Anh như phần gốc); mọi file khác giữ nguyên và
khớp mã hash blob git của commit nguồn. Pre-commit bỏ qua các thư mục này như P0.13. Chỉ là Markdown, không script/hook.

| Skill | Nguồn (MIT) | Bước vòng lặp / khi nào | Điều chỉnh |
|---|---|---|---|
| `clean-architecture` | [`wondelai/skills`](https://github.com/wondelai/skills) v1.4.0, commit `c37678106e63ef1c5472d848fb3d8b8c5b33fafe` | 6 Hiện thực; thiết kế port/adapter; rà ranh giới tầng | Bảng ánh xạ vòng tròn → thư mục (spec 5.3, 5.4), contract import-linter, giới hạn "thực dụng"; mục modular monolith (quy trình 7.1–7.2: bảng module được / không được import, shared kernel, sở hữu dữ liệu, khi nào tách service) thay cho skill modular monolith riêng (nguồn tìm được quá mỏng hoặc gắn NestJS/.NET/Spring); bỏ link quảng cáo ở "Further Reading". 6 file `references/` giữ nguyên |
| `secrets-management` | [`wshobson/agents`](https://github.com/wshobson/agents) `plugins/cicd-automation/skills/secrets-management`, commit `c96b5f6552dba32e4492307493ee613581430715` | Mọi thay đổi chạm khoá, `.env`, Settings, log, CI, Docker, Kaggle | **Viết lại phần lớn**: bỏ Vault / AWS / Kubernetes / GitLab (không dùng, ADR-001) và ví dụ action ghim theo tag; thay bằng quy tắc của project (N1, spec 10, P0.2–P0.4, P0.10–P0.12); giữ danh sách best practice, GitHub Secrets, quy trình xoay khoá |
| `frontend-ui-engineering` | `addyosmani/agent-skills` 0.6.18, commit `e997ac5` (như P0.13) | G6 (P6.2), sau khi duyệt wireframe P6.1 | Stack spec 11, ngoài phạm vi (D17, D18), dữ liệu không tin cậy (N8), trích dẫn + `warnings`, chuỗi tiếng Việt trong code |
| `accessibility-engineering` | `addyosmani/agent-skills` 0.6.18, commit `e997ac5` | G6 (P6.2–P6.3), trước UAT | **Không chép** `scripts/audit-a11y.sh` (chỉ nhận Markdown); thay đoạn dùng script và link `accessibility-auditor` (không cài); WCAG 2.2 AA, cổng Vite 5173, chi tiết cho trình phát video, lưới keyframe, trích dẫn, SSE |

Cập nhật bản mới: chép lại từ commit mới, đối chiếu hash các file giữ nguyên, áp lại mục điều chỉnh (so `git diff`).

## Không cài

Mọi skill trong quy trình gốc (mục 12.5) đã có. Các skill được skill đã cài nhắc tới nhưng không cài:
`debugging-and-error-recovery` → dùng `superpowers:systematic-debugging`; `deprecation-and-migration` → chưa cần
(chưa có API công khai để ngừng hỗ trợ); `clean-code`, `domain-driven-design` (trong mô tả `clean-architecture`) →
chưa cần, domain nhỏ.

Không cài toàn bộ repo `addyosmani/agent-skills` dạng plugin: kéo theo các skill khác, trong đó `test-driven-development` trùng tên skill superpowers, và các lệnh `/ship`, `/review`, `/test` trùng lệnh có sẵn. Các skill còn lại của repo đó
không cài vì trùng việc với superpowers (`planning-and-task-breakdown`, `spec-driven-development`,
`code-simplification` ~ `simplify`) hoặc không hợp quy trình (`interview-me`, `idea-refine`, `doubt-driven-development`,
`constraint-driven-development`, `source-driven-development`, `context-engineering`, `using-agent-skills`,
`browser-testing-with-devtools`).

## Theo stack (khi đến giai đoạn)

| Stack | Giai đoạn | Ghi chú |
|---|---|---|
| FastAPI, Pydantic, pytest | G0 | Dùng tài liệu chính thức; chưa cần skill riêng |
| pymilvus / Zilliz | G1 (spike), G2b | Ghi kết quả spike vào ADR |
| Gemini (google-genai) | G3 | Structured output; ghim model id |
| React + TS (frontend) | G6 (P6.2) | Đã cài `frontend-ui-engineering`, `accessibility-engineering` (P0.15) |
| Docker, GitHub Actions | G0 | Action ghim theo commit SHA |

## Skill riêng của project (tự viết)

| Skill | Viết khi | Nội dung | Trạng thái |
|---|---|---|---|
| `heliosearch-data` | Cuối G1, sau khi duyệt schema + ID | Định danh, đơn vị ms, grain video/shot/keyframe/segment, quy tắc chống fan-out, chọn video (bản sao, video hỏng, AV1), red flags theo mã Q# | **Bản nháp 2026-12-01** (`.claude/skills/heliosearch-data/`); cập nhật khi P1.8 chốt schema + ID. Bỏ "chuẩn hoá đường dẫn keyframe cũ" vì dữ liệu cũ đã mất (ADR-005) |
| `heliosearch-orchestration` | Cuối G3 | Các bước RAG, contract, ngân sách, cách thêm bước/nhánh mới, mã trích dẫn | Chưa |
| `heliosearch-eval-safety` | G6 (bản đầu ở G2a cho phần tìm kiếm) | Cách gán nhãn bộ vàng, chạy bộ chấm, phân loại lỗi; mỗi kiểm soát an toàn N# trỏ tới code + test | Chưa |
| `heliosearch-pipeline` | Cuối G2b | Thêm `Stage`, phiên bản artifact, chạy trên Kaggle, nạp lại idempotent | Chưa |

## Không cần

Skill cho mobile, thanh toán, nhận diện khuôn mặt, DRES/cuộc thi — ngoài phạm vi (spec 2.3).
