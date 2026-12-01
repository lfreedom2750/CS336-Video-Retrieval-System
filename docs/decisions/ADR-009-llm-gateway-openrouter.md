# ADR-009: Mọi lời gọi API tới model AI đi qua OpenRouter

## Status
Accepted — chủ dự án chốt 2026-12-01 ("nếu có gọi API đến các mô hình AI, hãy gọi đến OpenRouter").

## Date
2026-12-01

## Context
- Đặc tả v3 (mục 5.3, 11) và ADR-001 dự kiến gọi thẳng Gemini API (`GeminiLlmClient`) cho dịch / viết lại truy vấn,
  hiểu câu hỏi, sinh câu trả lời RAG; phương án dự phòng là Qwen tự chạy.
- P2a.6 (2026-12-01): bước dịch truy vấn của code cũ dùng dịch vụ Google Translate không chính thức
  (`deep-translator`), bị `TooManyRequests` ngay từ máy dev → không ổn định, không có hợp đồng dịch vụ.
- Cần một cổng duy nhất để: đổi model mà không đổi code, theo dõi chi phí / token ở một chỗ (D2: trần 10 USD / tháng),
  và giữ quy tắc "mọi gọi ra ngoài có timeout + retry có giới hạn".

## Decision
1. **Mọi lời gọi API tới model AI (LLM, model đa phương thức) đi qua OpenRouter** (`https://openrouter.ai/api/v1`,
   chuẩn OpenAI chat completions). Không thêm SDK riêng của từng hãng (`google.genai`, `openai`, …) vào code mới.
   Model chạy cục bộ (BEiT-3, TransNetV2, sau này ASR / OCR / embedding văn bản) không thuộc phạm vi ADR này.
2. Port `LlmClient` trong `heliosearch_core.ports` (`complete(messages) -> LlmResult`); adapter duy nhất
   `OpenRouterLlmClient` (httpx) ở `apps/api/.../infrastructure/openrouter.py`. Structured output (G3, P3.3) mở rộng
   port này, vẫn qua OpenRouter.
3. **Ghim model id** bằng `HELIO_LLM_MODEL` (dạng `vendor/model`), không có giá trị mặc định trong code; mỗi lời gọi
   log model thực sự phục vụ và số token (spec 6.6). Khoá ở `HELIO_OPENROUTER_API_KEY` (chỉ trong `.env` / secret
   store), địa chỉ ở `HELIO_OPENROUTER_BASE_URL`.
4. **Quyền riêng tư:** mọi request gửi `provider.data_collection = "deny"` (chỉ định tuyến tới nhà cung cấp không lưu
   / không huấn luyện trên dữ liệu). Truy vấn người dùng đặt trong khối đánh dấu `<query>…</query>` và được nói rõ là
   dữ liệu, không phải lệnh.
5. **Lỗi:** timeout mỗi lời gọi = `HELIO_BRANCH_TIMEOUT_S`; thử lại có giới hạn với 408 / 429 / 5xx và lỗi mạng,
   không thử lại 4xx khác; lỗi nằm trong body HTTP 200 (`error`) cũng là lỗi. Mọi lỗi → `GatewayError("openrouter",
   <loại>)`, không mang body, URL hay khoá.
6. **Dịch truy vấn (P2a.6):** `LlmQueryTranslator` qua `LlmClient` thay `deep-translator`. `HELIO_QUERY_TRANSLATION =
   openrouter | none`. Thiếu khoá hoặc model → tìm kiếm vẫn chạy trên văn bản gốc, response có cảnh báo
   (`translator: NotConfigured`). Văn bản chỉ gồm chữ ASCII / số / khoảng trắng không gửi đi (luật cũ).

## Consequences
- (+) Đổi model (Gemini, Qwen, …) chỉ là đổi `HELIO_LLM_MODEL`; một hoá đơn, một chỗ đặt trần chi tiêu (D2).
- (+) Bỏ phụ thuộc vào dịch vụ dịch không chính thức; dịch truy vấn có timeout, retry, cảnh báo rõ.
- (−) Thêm một bên trung gian: dữ liệu truy vấn đi qua OpenRouter rồi tới nhà cung cấp model; giảm thiểu bằng
  `data_collection = deny` và không gửi dữ liệu cá nhân (D1: dùng nội bộ).
- (−) Phụ thuộc mạng: không có OpenRouter thì không dịch được (tìm kiếm vẫn chạy, có cảnh báo). Model tự chạy (Qwen,
  phương án dự phòng spec 11) nếu cần sẽ có adapter riêng và ADR mới.
- (−) Độ trễ dịch thêm một vòng gọi LLM cho truy vấn không phải ASCII; đo ở P2a.11.
- Thay đổi kèm theo: spec 5.3 (adapter), 11 (LLM qua OpenRouter), `.env.example`, `docs/licenses.md` (bỏ
  `deep-translator`, thêm `httpx`). Biến `HELIO_GEMINI_API_KEY` chỉ còn cho code demo cũ `backend/` tới khi bị thay.
