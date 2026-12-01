# Architecture Decision Records

Mẫu: `docs/QUY_TRINH_XAY_DUNG_PROJECT.md` mục 12.3. Tên file `ADR-NNN-<chu-de>.md`. Không sửa ADR đã Accepted — viết ADR mới và đánh dấu ADR cũ `Superseded by ADR-XXX`.

| ADR | Tiêu đề | Trạng thái | Ngày |
|---|---|---|---|
| [ADR-001](ADR-001-cloud-first-adapters.md) | Hạ tầng cloud-first có lớp adapter | Accepted | 2026-11-27 |
| [ADR-002](ADR-002-storage-allocation.md) | Nơi lưu từng nhóm dữ liệu (gồm schema Zilliz / Mongo) | Accepted (2026-12-01, P1.8) | 2026-11-30 |
| [ADR-003](ADR-003-identifiers-and-time.md) | Định danh (`video_id`, `shot_id`, `keyframe_id`, `segment_id`) và thời gian bằng ms | Accepted | 2026-12-01 |
| [ADR-004](ADR-004-search-metrics.md) | Định nghĩa chỉ số đánh giá tìm kiếm (Hit τ = 2 s, Recall@K, MRR, độ trễ, `no_answer`) | Accepted | 2026-12-01 |
| [ADR-005](ADR-005-legacy-data-loss.md) | Dữ liệu AIC cũ đã mất: dựng lại từ video gốc, baseline trên lô K01, ngừng Elastic | Accepted | 2026-11-30 |
| [ADR-009](ADR-009-llm-gateway-openrouter.md) | Mọi lời gọi API tới model AI đi qua OpenRouter | Accepted | 2026-12-01 |

ADR dự kiến (xem `docs/TASKS.md`): 002 → Accepted khi có số đo (P1.8), 003 định danh + thời gian ms (P1.8), 004 định nghĩa chỉ số đánh giá (P1.8), 006 chọn model + fusion (P2c.5), 007 công nghệ điều phối (P3.1), 008 quyết định nghiệp vụ RAG (P4.1). Số 005 (trước dự kiến cho "ngừng Elastic" ở P2b.6) dùng cho ADR-005, vì việc mất dữ liệu cũ đã quyết định luôn việc ngừng Elastic; nếu G2b giữ Elastic dựng mới cho nhánh ASR thì viết ADR mới (số kế tiếp).
