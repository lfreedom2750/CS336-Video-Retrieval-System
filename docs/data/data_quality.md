# Chất lượng dữ liệu (P1.3)

Mỗi vấn đề có mã **Q#** để code, test và tài liệu trỏ tới (spec 3.1). Không đổi nghĩa một mã đã dùng; vấn đề mới
nhận số kế tiếp. Số liệu từ `profiling.md` / `profiling.json` (P1.2) và `raw_manifest.md` (P1.1b), trừ khi ghi khác.

Mức: **Cao** = chặn hoặc làm sai kết quả nếu không xử lý · **Trung bình** = cần xử lý trong pipeline / loader ·
**Thấp** = chỉ ghi nhận.

## Tổng hợp

| Mã | Vấn đề | Mức | Xử lý ở | Trạng thái |
|---|---|---|---|---|
| Q1 | Dữ liệu đã xử lý của AIC2025 mất toàn bộ | Cao | ADR-005 | Đã xử lý bằng quyết định |
| Q2 | 88 bản sao file trong p2 (lô L25) | Trung bình | P2a.3, P2a.4 | Mở |
| Q3 | Lỗ hổng đánh số `Vyyy` ở L21, L24, L26 | Thấp | — | Ghi nhận |
| Q4 | 598 video L01–L20 có trong file FPS cũ nhưng không có dữ liệu | Thấp | — | Ghi nhận (ngoài kho) |
| Q5 | 478 / 605 video p1 mã hoá AV1 | Cao | P2a.3 | Xử lý xong 2026-12-01 (PyAV / dav1d; K01: 19 video AV1 0 lỗi) |
| Q6 | FPS khác nhau giữa các video (25, 30, 29,97, 26,438) | Trung bình | P2a.3 | Mở |
| Q7 | 4 video dọc 720×1280, dưới 60 s (L24) | Thấp | P2a.3 | Mở |
| Q8 | Hai dataset khác độ phân giải, codec và độ dài video | Thấp | P2a.3, P2a.11 | Ghi nhận |
| Q9 | Hai file FPS cũ không phải nguồn sự thật | Thấp | P2a.10 | Mở |
| Q10 | Không có metadata (kênh, ngày, chương trình) | Cao | D17 | Đã xử lý bằng quyết định |
| Q11 | `avg_frame_rate` khác `r_frame_rate` ở 138 video p1 | Thấp | — | Ghi nhận |
| Q12 | Video hỏng / ffprobe không đọc được | Trung bình | P2a.3 | Quy tắc chốt; hiện 0 video |

## Chi tiết

### Q1 — Dữ liệu AIC2025 đã mất

- **Mô tả:** vector BEiT-3 (Zilliz `video_embeddings_beit3`), OCR / ASR (2 index Elastic), nhãn vật thể (Mongo
  `object-detection-results`) và thư mục keyframe không còn; không có bản sao (H10).
- **Bằng chứng:** cụm Zilliz hiện tại không có collection; chủ dự án xác nhận 2026-11-30.
- **Ảnh hưởng:** không có dữ liệu để khảo sát, chuyển đổi hay đo baseline trên bản cũ.
- **Xử lý:** ADR-005 — dựng lại từ video gốc; baseline trên lô K01; bỏ P1.1, P2b.4 cũ.

### Q2 — Bản sao file trong p2

- **Mô tả:** lô L25 có 88 video ở `Videos_L25_a`; thư mục `Videos_L25_a1` (49 file) và `Videos_L25_b` (39 file) là
  bản sao, trùng `video_id` và sha256 từng file với `_a`.
- **Bằng chứng:** `profiling.json` → `flags.duplicate_files` (88 video, 88 bản sao), `flags.id_conflicts` rỗng.
  `video_manifest_summary.md` của p2 đếm theo file nên ghi L25 = 176 video, 72,47 giờ; đúng là 88 video, 36,23 giờ.
- **Ảnh hưởng:** xử lý hai lần, nhân đôi keyframe / segment, kết quả tìm kiếm trùng; số giờ toàn kho bị thổi lên
  36,23 giờ nếu đếm theo file.
- **Xử lý:** pipeline chọn video theo `video_id` duy nhất (giữ đường dẫn đầu tiên theo thứ tự, như
  `profile_manifest.dedupe`); loader idempotent theo `video_id` (S14) để bản sao không tạo bản ghi trùng.
  Một `video_id` có hai checksum khác nhau phải dừng và báo lỗi, không chọn ngầm.
- **Test cần có:** P2a.3 — danh sách video đầu vào không lặp `video_id`; P2a.4 — nạp hai lần cùng video không tăng số bản ghi.

### Q3 — Lỗ hổng đánh số

- **Mô tả:** thiếu L21_V004, L21_V020, L24_V001, L24_V034, L26_V417.
- **Bằng chứng:** `profiling.json` → `datasets.p2.numbering_gaps`; các mã này cũng không có trong `videos_fps_1.csv`
  → thiếu từ dữ liệu gốc, không phải lỗi tải.
- **Xử lý:** không suy ra số video của lô từ số `Vyyy` lớn nhất; luôn đếm theo manifest.

### Q4 — Lô L01–L20 không có dữ liệu

- **Mô tả:** `videos_fps.csv` liệt kê 598 video L01–L20; không dataset nào chứa chúng.
- **Bằng chứng:** `profiling.json` → `csv["videos_fps.csv"].missing_from_manifest_by_group`; chủ dự án xác nhận không
  còn nguồn khác (2026-11-30).
- **Xử lý:** ngoài kho; kho cố định là K01–K20 + L21–L30 (D4 tối đa 1 478 video).

### Q5 — AV1 trong p1

- **Mô tả:** 478 / 605 video p1 (79 %) mã hoá AV1; còn lại và toàn bộ p2 là H.264.
- **Bằng chứng:** `profiling.json` → `datasets.p1.codecs`. Lô K01 (baseline): 19 AV1, 12 H.264.
- **Ảnh hưởng:** bộ giải mã không hỗ trợ AV1 (một số bản OpenCV / ffmpeg, giải mã phần cứng cũ) sẽ không đọc được
  frame → tách cảnh và trích keyframe thất bại hoặc chậm.
- **Xử lý:** P2a.3 kiểm giải mã AV1 trên Kaggle (ffmpeg có `libdav1d` / OpenCV build) trên một video K01 trước khi
  chạy cả lô; nếu không được hoặc quá chậm thì chuẩn hoá sang H.264 ở bước 1 của pipeline (spec 8.8). Ghi thời gian
  giải mã / phút video vào số đo của P2a.3.
- **Test cần có:** stage đọc video có test trên clip AV1 ngắn tự sinh (bỏ qua có lý do khi máy không có encoder AV1).
- **Kết quả 2026-12-01:** PyAV 18.1.1 (bộ giải mã `libdav1d`) đọc được cả 19 video AV1 của K01 trên Kaggle, 0 lỗi;
  AV1 chỉ chậm hơn H.264 ~7 % (14,97 so với 13,98 s xử lý / phút video). Không cần chuẩn hoá sang H.264.
  Test `test_keyframe_stage_writes_shots_keyframes_and_images[libsvtav1]` chạy trên clip AV1 tự sinh.

### Q6 — FPS khác nhau

- **Mô tả:** `r_frame_rate` có 4 giá trị: 25/1 (993 video), 30/1 (454), 30000/1001 (30, ở L25), 13219/500 = 26,438
  (1, L24_V044). Mỗi lô trộn 25 và 30.
- **Bằng chứng:** `profiling.json` → `datasets.*.fps`, `flags.nonstandard_fps`; `flags.fps_inconsistent` rỗng
  (frame ÷ thời lượng lệch ≤ 0,24 % ở mọi video).
- **Xử lý:** lưu mọi thời điểm bằng ms tính từ timestamp của frame (spec 3.2). Khi buộc phải quy đổi frame → ms,
  dùng phân số `r_frame_rate` chính xác, không dùng `fps` đã làm tròn (29,97 thay cho 30000/1001 lệch ~4 ms
  sau 1 giờ; dùng nhầm 30 cho video 30000/1001 lệch ~3,6 s sau 1 giờ).
- **Chủ dự án chốt 2026-11-30:** giữ nguyên FPS đo được của từng video (kể cả 30000/1001 và 13219/500 của
  L24_V044); **không chuẩn hoá về 25 / 30**, không sửa file — FPS sai làm lệch khung so với thời điểm khi truy vấn.
- **Test cần có:** P2a.3 — quy đổi frame → ms của video 30000/1001 và 13219/500 khớp timestamp ffprobe.

### Q7 — Video dọc ngắn

- **Mô tả:** L24_V040, L24_V041, L24_V044, L24_V045 là 720×1280, dài 32,6–37,8 s (có thể là clip mạng xã hội).
- **Bằng chứng:** `profiling.json` → `flags.portrait`, `flags.short_videos`.
- **Xử lý:** xử lý như video thường; resize keyframe giữ tỉ lệ (cạnh dài ≤ 640, spec 3.4), không cắt về 16:9.
  Theo dõi chất lượng tìm kiếm trên các video này khi có bộ vàng phủ L24.

### Q8 — Hai dataset khác nhau

- **Mô tả:** p1: 1920×1080, 79 % AV1, 12,8–25,0 phút / video (trung vị 19,4). p2: 1280×720, H.264, 0,5–45,6 phút
  (trung vị 5,4); L26 có 498 video ngắn.
- **Ảnh hưởng:** số keyframe / phút và chất lượng OCR có thể khác giữa p1 và p2; baseline chỉ đo trên K01 (p1) nên
  chưa nói được gì về p2.
- **Xử lý:** P2a.3 đo số keyframe / phút trên K01; khi mở rộng (G2b) đo lại trên một lô p2 và báo cáo chất lượng
  theo dataset.

### Q9 — File FPS cũ

- **Mô tả:** `videos_fps.csv`, `videos_fps_1.csv` là di sản AIC (code cũ quy đổi frame → thời gian, H9). Khớp
  manifest nhưng không ghi nguồn, không có thời lượng.
- **Xử lý:** manifest là nguồn sự thật về FPS; không đọc hai file này trong code mới. Bỏ cùng code cũ (P2a.10).

### Q10 — Không có metadata

- **Mô tả:** không có kênh, ngày / giờ phát, chương trình; chỉ có mã file và thông số kỹ thuật.
- **Xử lý:** D17 — chỉ tìm theo nội dung; không lọc / hiển thị theo kênh, ngày, chương trình (spec 2.4, 3.1).

### Q11 — `avg_frame_rate` khác `r_frame_rate`

- **Mô tả:** 138 video p1 có `avg_frame_rate` là phân số lạ (ví dụ 545745/18191) thay vì 25/1 hoặc 30/1.
- **Bằng chứng:** `nb_frames ÷ thời lượng` lệch tối đa 0,0085 % so với `r_frame_rate` ở p1 → chỉ do thời lượng bị
  làm tròn ở cuối file, không phải video tốc độ khung thay đổi.
- **Xử lý:** dùng `r_frame_rate` (Q6); không dùng `avg_frame_rate`.

### Q12 — Video hỏng

- **Mô tả:** video ffprobe không đọc được (`error` khác `null` trong manifest) hoặc giải mã lỗi giữa chừng khi
  chạy pipeline.
- **Bằng chứng:** hiện **0** video lỗi ở cả p1 và p2 (`profiling.json` → `flags.probe_errors`).
- **Chủ dự án chốt 2026-11-30:** video hỏng thì **bỏ qua**, không sửa / mã hoá lại để cứu.
- **Xử lý:** pipeline bỏ video có `error` trong manifest và video giải mã lỗi; ghi `video_id` + loại lỗi vào log và
  báo cáo lần chạy (không dừng cả lô, không bỏ qua âm thầm); không nạp dữ liệu dở dang của video đó.
- **Test cần có:** P2a.3 — một video hỏng trong lô thì các video khác vẫn xong, video hỏng có trong báo cáo lỗi.
