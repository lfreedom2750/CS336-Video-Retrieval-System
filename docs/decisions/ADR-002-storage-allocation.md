# ADR-002: Nơi lưu từng nhóm dữ liệu

## Status
Accepted — chủ dự án duyệt 2026-12-01 ở P1.8 (cổng G1), theo mục "Đề xuất chấp nhận" bên dưới. Cấu hình analyzer
của `segments` chốt bằng spike P1.4 trước P2b.2; điều kiện 3 xác nhận ở G2b. Không đạt → ADR mới cho phần đó.

## Date
2026-11-30

## Context
- Hạ tầng cloud-first có lớp adapter (ADR-001): Zilliz Cloud, MongoDB Atlas, Cloudflare R2, Gemini.
- Dữ liệu cũ (AIC2025): vector BEiT-3 768 chiều (cosine, HNSW) trên Zilliz; OCR và ASR trên hai index Elastic
  (BM25; ASR dùng `fuzziness: AUTO`); nhãn vật thể trên Mongo, 1 tài liệu / lần phát hiện, chỉ dùng để lọc và lọc
  sau tìm kiếm (H3, H6). **Đã mất toàn bộ (2026-11-30, ADR-005)**; mọi nhóm dữ liệu dưới đây dựng lại từ video gốc.
- Kho là cố định (D17): `HTV-Dataset-p1` (605 video K01–K20, 194 giờ) + `HTV-Dataset-p2` (873 video L21–L30,
  131 giờ) = **1 478 video, 325 giờ, 245 GB** (P1.1b, `docs/data/raw_manifest.md`; ước cũ ~500 giờ). Ước lượng:
  195 000–585 000 keyframe, ~80 000–235 000 segment ASR + OCR theo keyframe.
- Giới hạn gói miễn phí (theo trang nhà cung cấp, cần kiểm lại): Zilliz 5 GB, 5 collection, tạm dừng sau ~7 ngày
  không hoạt động; MongoDB Atlas M0 ~512 MB, tổng 3 chỉ mục search/vector; R2 10 GB, không phí tải ra.
- Chủ dự án sẽ dùng khung bao vật thể lúc phục vụ: vẽ khung ở trang chi tiết (F6), đánh số vùng và kiểm số lượng
  trong RAG (8.6).

## Decision

| Nhóm dữ liệu | Lưu ở |
|---|---|
| Vector ảnh keyframe + trường đi kèm | Zilliz `keyframes` |
| Nhãn vật thể để lọc (`objects`, `object_counts`) | Zilliz `keyframes` (trường vô hướng) |
| Văn bản ASR / OCR (BM25 + vector 512 chiều) | Zilliz `segments` |
| Khung bao vật thể | MongoDB `detections`, 1 tài liệu / keyframe; bản gốc `detections.parquet` trong artifact |
| Dữ liệu ứng dụng (`videos`, `shots`, `pipeline_runs`, `collections`, `conversations`, cache tóm tắt), `search_logs` | MongoDB Atlas |
| Ảnh keyframe, thumbnail, video 480p, artifact pipeline | Cloudflare R2 |
| Video gốc | Kaggle Dataset (chỉ đọc) |
| Bộ vàng, file cấu hình nhãn | Git |
| Dữ liệu AIC cũ | Không còn (ADR-005); không chuyển, Elastic ngừng ngay |

Chi tiết trường: `PROJECT_SPEC.md` 3.4, 3.5.

## Alternatives considered
- **Khung bao chỉ trong artifact R2:** rẻ nhất, không chạm giới hạn CSDL; loại vì đọc theo từng keyframe lúc phục vụ
  phải tải cả file theo video. Giữ làm dự phòng dạng mỗi keyframe một file JSON.
- **Khung bao trong Zilliz (trường JSON):** một truy vấn ra cả kết quả lẫn khung; loại vì ăn vào 5 GB miễn phí.
- **Giữ Elastic cho văn bản:** phân tích chữ mạnh nhất (ICU folding, fuzzy); loại vì thêm một hệ thống và chi phí.
  Giữ làm dự phòng cho nhánh ASR (D6).
- **Qdrant Cloud, LanceDB trên R2, Pinecone, pgvector, MongoDB Atlas Vector Search, turbopuffer:** không đủ lợi để bù
  công chuyển dữ liệu; gói miễn phí nhỏ hơn hoặc xa (Pinecone chỉ us-east-1) hoặc không miễn phí (turbopuffer).
  LanceDB trên R2 giữ làm dự phòng cho vector nếu giới hạn Zilliz không còn phù hợp.

## Điều kiện xác nhận (P1.8)
Đổi theo ADR-005 (không còn dữ liệu cũ để đo hay so):

1. P1.1b, P1.2: ước tính dung lượng `keyframes` + `segments` từ tổng thời lượng video vừa 5 GB Zilliz miễn phí.
   Xác nhận lại bằng số keyframe / giờ video đo thật trên lô K01 (G2a).
   **Kết quả P1.2 (2026-11-30):** 325 giờ → 0,63–3,16 GB dữ liệu thô, chưa tính chỉ mục (`docs/data/profiling.md`)
   → đạt theo ước tính; mức cao (30 keyframe/phút, 1152 chiều, OCR mọi keyframe) chỉ còn ~1,8 GB dư cho chỉ mục.
2. P1.4: spike phân tích tiếng Việt trên Zilliz (ICU / asciifolding, `đ`→`d`, chuẩn hoá bỏ dấu ở code) tách từ và
   xếp hạng BM25 đúng trên tập câu mẫu có nhãn tay.
3. Chuyển sang G2b (không đo được ở G1): dung lượng `detections` vừa gói Atlas đang dùng; mức mất của nhánh ASR khi
   không có `fuzziness` (so Zilliz BM25 với Elastic dựng mới trên ASR thật). Không đạt → ADR mới cho phần đó.

ADR này chuyển Accepted ở P1.8 khi điều kiện 1–2 đạt; điều kiện 3 xác nhận ở G2b.

### Đề xuất chấp nhận (2026-12-01, chủ dự án đã duyệt)

- Điều kiện 1: **đạt theo ước tính** — 0,63–3,16 GB dữ liệu thô cho toàn kho 1 478 video (`docs/data/profiling.md`);
  xác nhận lại bằng số đo thật trên K01 ở P2a.3.
- Điều kiện 2 (spike tiếng Việt P1.4): đã có script + bản tham chiếu offline (gập dấu: hit@5 = 1,0; không gập: 0,8);
  **chưa chạy trên Zilliz** vì chưa có khoá mới. Collection `segments` (nơi dùng analyzer) chỉ tạo ở G2b (P2b.2);
  G2a chỉ cần `keyframes`. Đề xuất: **Accepted ngay cho toàn bộ bảng nơi lưu**, còn cấu hình analyzer của `segments`
  chốt bằng spike trước P2b.2; nếu Zilliz không gập được dấu thì dùng `code_fold` (bỏ dấu trong code) — không đổi nơi
  lưu.
- Điều kiện 3: giữ ở G2b như cũ.

## Consequences
- Tìm kiếm chỉ cần Zilliz (một truy vấn cho mỗi nhánh, lọc trong truy vấn — S7); RAG và trang chi tiết đọc khung bao
  bằng một lần đọc Mongo theo lô.
- Loader ghi ba nơi (Zilliz, Mongo, R2), idempotent theo khoá (S14); `objects` sinh lại được từ
  `detections.parquet` khi đổi ngưỡng mà không chạy lại GPU.
- Thêm rủi ro: `detections` vượt gói M0; cụm Zilliz miễn phí bị tạm dừng khi không dùng.
- Đổi nhà cung cấp chỉ cần adapter mới ở tầng infrastructure (ADR-001).
