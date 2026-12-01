# Phương án cho D1–D4 (P-1.4)

Agent chuẩn bị 2026-12-01 theo yêu cầu chủ dự án ("tự tìm hiểu"). Đây là **đề xuất**, chưa phải quyết định: chủ
dự án chốt từng mục, sau đó ghi vào spec 14.1 / 14.2. Số liệu kho từ `docs/data/profiling.md` (P1.2); giá đọc ngày
2026-12-01 từ trang chính thức (nguồn ở cuối), có thể đổi — kiểm lại trước khi trả tiền.

## Tóm tắt đề xuất

| Mã | Câu hỏi | Đề xuất | Chi phí / hệ quả |
|---|---|---|---|
| D1 | Quyền lưu / phát lại video | **Chỉ dùng nội bộ, phi thương mại; không phát lại công khai.** Media trên R2 riêng tư, chỉ qua URL ký tạm (N8); ứng dụng sau lớp chặn truy cập (G7) | Chủ dự án cần xác nhận giấy phép trên trang Kaggle (agent không đọc được) |
| D2 | Ngân sách cloud / tháng | **Gói miễn phí cho Zilliz; trần 10 USD / tháng** cho R2 + Gemini ở MVP | Ước 2–6 USD / tháng; Zilliz miễn phí vẫn vừa toàn kho |
| D3 | Người dùng / đơn vị thử nghiệm | **Không có ở G1** — bỏ phỏng vấn P1.5 (chủ dự án 2026-12-01); persona 2.2 giữ là giả định | UAT P6.6 / chỉ số M7 cần người dùng ở G6 — xem lại khi tới G6 |
| D4 | Quy mô MVP | **Theo bậc:** K01 (baseline G2a) → thêm L21 (G2b, kiểm dữ liệu p2) → **toàn kho 1 478 video / 325 giờ** khi số đo GPU trên K01 cho phép | Toàn kho vừa 5 GB Zilliz miễn phí (ước 0,63–3,16 GB); thời gian GPU là giới hạn chính |

## D1 — Quyền dùng video

**Đã biết:**

- Nội dung là bản tin truyền hình (tiền tố HTV; dữ liệu từ cuộc thi AI Challenge HCMC 2025 — spec 1). Bản quyền nội
  dung thuộc đài phát; dữ liệu cuộc thi thường chỉ cho phép dùng cho nghiên cứu / cuộc thi.
- Trang `kaggle.com/datasets/edwardchou74/htv-dataset-p1` và `-p2` trả **404** khi đọc không đăng nhập, API metadata
  trả 403 → dataset có thể đang để riêng tư. Agent **không xác minh được** giấy phép, nguồn gốc hay điều khoản.

**Đề xuất:**

1. Dùng cho nghiên cứu, nội bộ, phi thương mại. Không phát lại công khai, không chia sẻ link media ra ngoài.
2. Video gốc chỉ ở Kaggle (chỉ đọc). Keyframe và video 480p trên R2 bucket **riêng tư**, chỉ phục vụ qua URL ký tạm
   ngắn hạn (N8); ứng dụng chỉ chạy cục bộ hoặc sau lớp chặn truy cập (spec 8.9, G7).
3. Trích dẫn trong câu trả lời RAG hiển thị mã video + phút (D17), không nhúng đoạn video ra ngoài.

**Chủ dự án cần làm (5 phút):** mở hai trang dataset khi đã đăng nhập Kaggle, ghi lại mục **License** và đoạn mô tả
nguồn gốc; nếu là dữ liệu cuộc thi, kiểm điều khoản dùng dữ liệu của AI Challenge. Nếu giấy phép cấm lưu bản sao
(keyframe / 480p) thì thu hẹp: chỉ lưu vector + văn bản, ảnh keyframe tạo tạm khi cần (đổi ADR-002).

## D2 — Ngân sách cloud

### Zilliz (vector + BM25)

| Mục | Gói miễn phí | Kho đầy đủ (ước) |
|---|---|---|
| Dung lượng | 5 GB / cụm | 0,63–3,16 GB dữ liệu thô, chưa tính chỉ mục (P1.2) |
| vCU / tháng | 2,5 triệu | Ghi: 1 KB = 0,25 vCU → 0,63–3,16 GB ≈ 0,16–0,8 triệu vCU **một lần** (import / bulk insert thì miễn phí) |
| Đọc | (trong 2,5 triệu vCU) | ≥ 6 vCU / lần tìm; ví dụ chính thức ~15 vCU / lần trên 1 triệu vector 768 chiều → ~100 000 lần tìm / tháng |
| Collection | 5 | Cần 2 (`keyframes`, `segments`) + collection tạm của spike |
| Rủi ro | Tạm dừng sau 7 ngày không dùng (bật lại được); chỉ 1 cụm miễn phí / tổ chức | |

→ **Gói miễn phí đủ cho toàn kho** nếu nạp bằng import / bulk insert và dùng float16. Serverless trả phí: 4 USD /
triệu vCU (ví dụ chính thức: nạp 1 triệu vector 768 chiều ≈ 3 USD), giá lưu trữ theo vùng — chỉ cần khi vượt 5 GB.

### Cloudflare R2 (keyframe, video 480p, artifact)

| Mục | Giá | Ước cho toàn kho |
|---|---|---|
| Miễn phí / tháng | 10 GB lưu, 1 triệu thao tác ghi (Class A), 10 triệu đọc (Class B), không phí tải ra | |
| Keyframe webp ≤ 640 px (~30 KB) | 0,015 USD / GB-tháng | 195 000–585 000 ảnh ≈ 6–18 GB → 0–0,12 USD / tháng; số lần ghi 0,2–0,6 triệu (trong miễn phí) |
| Video 480p (~1 Mb/s ≈ 0,45 GB / giờ) | 0,015 USD / GB-tháng | 325 giờ ≈ 146 GB → **~2,2 USD / tháng** |
| Artifact pipeline | như trên | vài GB |

→ ~2–2,5 USD / tháng nếu lưu cả 480p; chỉ keyframe thì gần như miễn phí. Video 480p phụ thuộc D1.

### Gemini (viết lại truy vấn, RAG, tóm tắt)

Giá trả phí đang áp dụng (tới 31-12-2026; từ 1-1-2027 Flash tăng gấp đôi), USD / 1 triệu token:

| Model | Vào | Ra | Batch (−50 %) |
|---|---|---|---|
| `gemini-3.8-flash` | 0,75 | 3,75 | 0,375 / 1,875 |
| `gemini-3.5-flash-lite` | 0,30 | 2,50 | 0,15 / 1,25 |

Ước (giả định ~6 000 token vào gồm ~10 keyframe + ngữ cảnh, ~500 token ra mỗi câu hỏi):

- Hỏi đáp: ~0,003 USD / câu (Flash-Lite) – ~0,006 USD / câu (Flash) → 1 000 câu / tháng ≈ 3–6 USD.
- Tóm tắt cả kho một lần qua Batch: ~15 triệu token vào → ~2–6 USD, có cache (spec 8.7).
- Viết lại / dịch truy vấn: vài trăm token / lần → không đáng kể.

**Lưu ý quyền riêng tư:** gói miễn phí của Gemini **cho phép Google dùng dữ liệu** để cải thiện sản phẩm; gói trả
phí thì không. Truy vấn người dùng và nội dung bản tin đi qua Gemini → đề xuất **dùng gói trả phí** (có trần chi tiêu).

### Kaggle (GPU cho pipeline)

Miễn phí; hạn mức thường được nói là ~30 giờ GPU / tuần, phiên tối đa 9–12 giờ (nguồn thứ cấp, Kaggle không công bố
con số cố định — xem trong tài khoản). Việc nặng nhất là ASR (PhoWhisper-large) trên 325 giờ âm thanh; thời gian thật
đo ở P2a.3 / P2b.5. Nếu thiếu: chạy dần theo tuần (kho cố định, không gấp) hoặc thuê GPU theo giờ.

**Đề xuất D2:** trần **10 USD / tháng** ở MVP (Gemini trả phí + R2), Zilliz giữ miễn phí; đặt cảnh báo chi tiêu ở
Google AI Studio và Cloudflare; xem lại ở P5.3 theo số đo token thật.

## D3 — Người dùng thử

Chủ dự án quyết định 2026-12-01: **không phỏng vấn** (P1.5 bỏ). Hệ quả:

- Persona và user story ở spec 2.2 giữ nguyên là giả định của chủ dự án, không có kiểm chứng ngoài.
- Bộ vàng do chủ dự án gán (P1.6) là nguồn đánh giá chính.
- G6 có UAT 3–5 người (P6.6) và chỉ số M7 — cần quyết định lại khi tới G6 (bỏ, hay chủ dự án tự thử).

## D4 — Quy mô MVP

| Bậc | Lô | Video / giờ | Vì sao |
|---|---|---|---|
| G2a | K01 | 31 / 9,7 | Baseline (ADR-005); đo keyframe / phút, GPU-giờ, giải mã AV1 (Q5) |
| G2b | + L21 | 29 / 8,9 | Kiểm dữ liệu p2 (720p, H.264, FPS 25 / 30, Q8) trước khi nạp hàng loạt |
| MVP | toàn kho K01–K20 + L21–L30 | 1 478 / 324,8 | Vừa 5 GB Zilliz miễn phí; kho cố định (D17) |

Điều kiện chuyển sang toàn kho: số đo P2a.3 trên K01 cho thấy GPU-giờ / giờ video × 325 giờ nằm trong vài tuần hạn
mức Kaggle, và dung lượng thật / giờ video × 325 < 4 GB (chừa chỗ cho chỉ mục).

## Nguồn (đọc 2026-12-01)

- Zilliz: [Serverless cluster cost](https://docs.zilliz.com/docs/serverless-cluster-cost),
  [Limits](https://docs.zilliz.com/docs/limits), [Free and serverless clusters](https://docs.zilliz.com/docs/free-and-serverless-clusters),
  [Storage cost](https://docs.zilliz.com/docs/storage-cost), [Pricing](https://www.zilliz.com/pricing).
- Cloudflare R2: [Pricing](https://developers.cloudflare.com/r2/pricing).
- Gemini: [Pricing](https://ai.google.dev/gemini-api/docs/pricing) (chuyển tới aistudio.google.com/docs/pricing).
- Kaggle GPU (nguồn thứ cấp): [Free cloud GPUs in 2026](https://gpuperhour.com/blog/free-cloud-gpus-and-credits),
  [How Kaggle makes GPUs accessible](https://developer.nvidia.com/blog/how-kaggle-makes-gpus-accessible-to-5-million-data-scientists/).
- Kaggle dataset p1 / p2: không đọc được (404 / 403 khi không đăng nhập).
