# ADR-003: Định danh và đơn vị thời gian

## Status
Accepted — chủ dự án duyệt 2026-12-01 ở P1.8 (cổng G1). Hướng đã chốt 2026-11-30 (D10).

## Date
2026-12-01

## Context
- Dữ liệu cũ dùng `Lxx_Vxxx/<số frame>.jpg` và quy đổi frame → thời gian lúc truy vấn qua bảng FPS (H9). Dữ liệu cũ đã
  mất (ADR-005), mọi thứ dựng lại từ video gốc.
- Kho cố định 1 478 video (P1.1b, P1.2): tên file `Kxx_Vyyy` / `Lxx_Vyyy` đều đúng quy ước, không trùng mã sau khi bỏ
  88 bản sao (Q2); số `Vyyy` có lỗ hổng (Q3). FPS khác nhau giữa các video, gồm 30000/1001 và 13219/500 (Q6); chủ dự
  án chốt giữ nguyên FPS đo được.
- Video dài 0,5–45,6 phút; dài nhất trong kho < 1 giờ.
- Loader phải idempotent (S14): nạp lại cùng artifact không tạo bản ghi trùng → khoá phải **xác định được từ dữ liệu**,
  không sinh ngẫu nhiên.
- Không có metadata kênh / ngày (D17): mã video là thông tin duy nhất ngoài nội dung.

## Decision

| Tên | Định dạng | Ví dụ |
|---|---|---|
| `video_id` | tên file bỏ `.mp4`, khớp `^[KL]\d{2}_V\d{3}$` | `K01_V001` |
| `collection_group` | phần trước `_` của `video_id`; partition key trên Zilliz | `K01` |
| `shot_id` | `{video_id}_s{n:04d}`, `n` từ 1 theo thứ tự thời gian | `K01_V001_s0007` |
| `keyframe_id` | `{video_id}_{timestamp_ms:09d}` | `K01_V001_000412800` |
| `segment_id` | `{video_id}_{source}_{start_ms:09d}`, `source` ∈ `asr`, `ocr`, `caption` | `K01_V001_asr_000012000` |

Thời gian:

1. Mọi thời điểm lưu và truyền giữa các tầng là **số nguyên mili giây** (`timestamp_ms`, `start_ms`, `end_ms`,
   `duration_ms`). Không có float giây, không có số frame trong dữ liệu đã nạp.
2. `timestamp_ms` của keyframe lấy từ timestamp của frame khi giải mã (pts × time_base), làm tròn half-up.
3. Khi buộc phải đổi số frame → ms, dùng phân số chính xác `r_frame_rate` của **từng video** (manifest P1.1b):
   `ms = round(frame × 1000 × mẫu / tử)`. Không dùng FPS làm tròn, không dùng một FPS chung cho lô.
4. Trùng khoá trong một video là lỗi pipeline (hai keyframe cùng ms, hai segment cùng nguồn cùng `start_ms`): stage
   phải báo lỗi, không tự đổi khoá.

## Alternatives considered
- **UUID / id tự tăng:** không xác định được từ dữ liệu → nạp lại sinh bản ghi trùng (vi phạm S14), khó đọc khi gỡ lỗi; loại.
- **Giữ số frame như dữ liệu cũ:** phụ thuộc FPS, phải tra bảng FPS lúc truy vấn (H9), sai khi FPS không nguyên; loại.
- **Thời gian bằng giây (float):** sai số làm tròn, so sánh bằng không ổn định; loại.
- **Băm nội dung làm khoá:** ổn định nhưng không đọc được và không sắp theo thời gian; loại.
- **Thêm hậu tố thư mục p2 (`_a`, `_a1`) vào mã:** đó là cách chia file khi tải lên, không phải dữ liệu (Q2); loại.

## Consequences
- Khoá đọc được, sắp theo thời gian, nạp lại idempotent; trích dẫn RAG hiển thị mã video + phút (D17) trực tiếp từ khoá.
- `keyframe_id` 9 chữ số ms đủ tới ~277 giờ / video; `shot_id` 4 chữ số đủ 9 999 shot / video — rộng so với kho.
- Pipeline cần `r_frame_rate` của từng video: lấy từ manifest, có test cho 30000/1001 và 13219/500 (Q6).
- Đổi định dạng khoá sau khi đã nạp = nạp lại toàn bộ; vì vậy chốt trước G2a.
