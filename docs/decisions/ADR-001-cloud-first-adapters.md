# ADR-001: Hạ tầng cloud-first có lớp adapter

## Status
Accepted

## Date
2026-11-27 (chủ dự án duyệt cùng đặc tả v1)

## Context
- Laptop phục vụ: i7-1165G7, 16GB RAM, không có GPU dùng được cho model (`PROJECT_SPEC.md` 2.6).
- Tự cài Milvus + Elasticsearch + MongoDB cần ~8–10GB RAM, vận hành nặng cho một người.
- Chủ dự án ưu tiên dịch vụ cloud và đã quen Zilliz; dữ liệu bản tin là công khai.
- Giai đoạn sau (nhóm công an) có thể yêu cầu chạy nội bộ.

## Decision
- Dữ liệu trên dịch vụ được quản lý: Zilliz Cloud (vector), MongoDB Atlas (dữ liệu ứng dụng), Cloudflare R2 (media), Gemini API (LLM).
- Mọi truy cập dữ liệu / model đi qua port ở tầng application và adapter ở tầng infrastructure; factory chọn nhà cung cấp theo cấu hình (`HELIO_VECTOR_PROVIDER=zilliz|milvus`, `HELIO_LLM_PROVIDER=gemini|qwen`).

## Alternatives considered
- A. Gọn nhẹ tự cài (PostgreSQL + Qdrant): phải viết lại nhiều; vẫn tốn tài nguyên laptop.
- B. Tự cài bộ hiện tại (Milvus + ES + Mongo): quá nặng cho laptop 16GB.

## Consequences
- Vận hành nhẹ nhất; có thể phát sinh chi phí khi vượt gói miễn phí (quyết định mở D2).
- Giới hạn gói miễn phí Zilliz (5GB, 5 collection) ràng buộc thiết kế schema (spec 3.4).
- Chuyển sang chạy nội bộ chỉ cần adapter mới (Milvus tự cài, Qwen tự chạy), không đổi use case.
- G0 không dựng CSDL trong container; tách quyền bằng user chỉ đọc trên dịch vụ cloud (P0.10).
