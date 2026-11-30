# ADR-005: Dữ liệu AIC cũ đã mất — dựng lại từ video gốc, ngừng Elastic

## Status
Accepted — chủ dự án duyệt 2026-11-30.

## Date
2026-11-30

## Context
- Kế hoạch v3.2 giả định dữ liệu AIC2025 đã xử lý vẫn còn và chỉ đọc được: Zilliz `video_embeddings_beit3` (vector
  BEiT-3 768 chiều của keyframe), Elastic `national-parks` (OCR) và `search-cse6` (ASR), Mongo
  `object-detection-results` (nhãn vật thể), thư mục keyframe (`L15_V018/1234.jpg`). G1 khảo sát dữ liệu này
  (P1.1, P1.2), G2a tái cấu trúc app cũ trên nó và đo baseline (P2a.10 cũ), G2b chuyển nó sang schema mới (P2b.4),
  rồi ngừng Elastic (P2b.6, D6).
- 2026-11-30, khi chuẩn bị P0.10 / P0.11 với khoá mới: cụm Zilliz hiện có của chủ dự án không có collection
  `video_embeddings_beit3`. Chủ dự án xác nhận **toàn bộ dữ liệu cũ đã mất**: cụm Zilliz cũ, hai index Elastic,
  collection Mongo vật thể và thư mục keyframe. Không còn bản sao.
- Còn lại: video gốc `HTV-Dataset-p1` trên Kaggle (162 GB, chỉ đọc); code cũ `backend/` (logic tìm kiếm: BEiT-3,
  viết lại + dịch truy vấn bằng Gemini, trọng số 0.7/0.15/0.15, lọc vật thể); `videos_fps.csv`, `videos_fps_1.csv`.
- Quy trình (`docs/QUY_TRINH_AP_DUNG.md`) đòi có baseline trước khi đổi bất cứ thứ gì. Bộ vàng gán bằng cách xem
  video, độc lập với hệ thống (spec 12), nên vẫn làm được.

## Decision
1. **Dựng lại dữ liệu từ video gốc** bằng pipeline của dự án; không cố khôi phục hay tái tạo schema cũ.
2. **Baseline = logic tìm kiếm cũ chạy trên dữ liệu dựng lại, trên một lô: `K01`** (31 video). Baseline v0 chỉ có
   nhánh ảnh: BEiT-3 (`beit3_base_patch16_384_coco_retrieval`, 768 chiều) + viết lại / dịch truy vấn như code cũ.
   Các nhánh OCR, ASR, lọc vật thể thêm ở G2b; mỗi nhánh đo riêng so với baseline.
3. **Pipeline tối thiểu chuyển lên G2a:** khung `Stage` + CLI, bước 1–3 của spec 8.8 (thu thập, tách cảnh +
   keyframe, embedding ảnh) và loader cho collection `keyframes` (ADR-002). Ảnh keyframe ở G2a đọc từ thư mục cục bộ
   (`FileSystemKeyframeCatalog`), chưa đưa lên R2 (D1 chưa trả lời).
4. **Bộ vàng v0 (P1.6) gán trên lô `K01`.**
5. **Ngừng Elastic ngay**: không còn dữ liệu để đọc, bỏ adapter Elastic khỏi G2a. Văn bản ASR / OCR đi thẳng vào
   Zilliz `segments` (ADR-002). Elastic chỉ còn là phương án dự phòng cho nhánh ASR (dựng mới), quyết định ở G2b
   bằng số đo trên ASR thật (D6).
6. **Bỏ việc chuyển dữ liệu cũ (P2b.4 cũ)** và mọi task khảo sát dữ liệu đã mất (P1.1 cũ).
7. Hợp đồng API cũ (spec 9.2) vẫn giữ hình dạng trong G2a để giao diện cũ chạy: `path` dựng từ `keyframe_id`;
   tham số `ocr_query`, `audio_query`, `objects` chưa có dữ liệu tới G2b → bỏ qua và nêu trong `warnings`.

## Alternatives considered
- **Khôi phục dữ liệu cũ:** không còn nguồn nào (chủ dự án xác nhận).
- **Chạy lại BEiT-3 trên thư mục keyframe cũ** để dựng lại đúng collection cũ: không làm được, thư mục keyframe cũng
  mất.
- **Dựng lại toàn bộ AIC theo schema cũ rồi mới chuyển:** phải viết pipeline hai lần (schema cũ, schema mới); loại.
- **Bỏ baseline, đi thẳng tới tìm kiếm v2:** vi phạm quy tắc "baseline trước khi đổi"; không đo được tái cấu trúc
  và mọi cải tiến về sau có làm tốt hơn không; loại.
- **Baseline trên toàn bộ bộ dữ liệu:** tốn GPU Kaggle trước khi biết năng lực thực; quy mô MVP còn chờ D4; loại.
  Một lô đủ cho bộ vàng v0 ≥ 50 truy vấn.

## Consequences
- Baseline đến muộn hơn: cần pipeline tối thiểu và một lần chạy GPU trên K01 trước.
- Baseline v0 thấp ở truy vấn lời nói / chữ màn hình (chưa có nhánh văn bản); báo cáo theo loại truy vấn làm rõ
  điều này. So sánh với bản demo AIC gốc không còn làm được.
- Dữ liệu chỉ còn một nguồn sự thật: artifact pipeline (spec 3.5); mọi thứ trên Zilliz / Mongo dựng lại được từ
  video + artifact. Mất cụm cloud không còn là mất dữ liệu nếu artifact được lưu (R2 hoặc Kaggle Output).
- Kiểm quyền Zilliz (P0.11) chạy được khi collection `keyframes` đầu tiên được tạo (G2a); phần Mongo làm được ngay.
- Điều kiện xác nhận của ADR-002 đổi: dung lượng ước tính từ manifest video (P1.1b) và đo thật trên K01;
  dung lượng `detections` đo ở G2b.
- D4 (quy mô MVP), D2 (ngân sách) cần sớm hơn vì toàn bộ dữ liệu tìm kiếm phải nạp từ đầu.
- `HELIO_ZILLIZ_COLLECTION` (script kiểm quyền) sẽ trỏ tới `keyframes`; mặc định `video_embeddings_beit3` trong
  `infra/checks/db_permissions.py` và `.env.example` đổi khi tạo collection đó. Biến cấu hình của app cho
  `keyframes` / `segments` thêm khi làm loader.
