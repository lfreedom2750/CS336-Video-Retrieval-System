# Từ điển dữ liệu (P1.3)

Mô tả dữ liệu **đang có** của dự án: video gốc, manifest và profiling sinh ra từ video, hai file FPS cũ. Schema
đích (Zilliz `keyframes` / `segments`, MongoDB, R2, artifact pipeline) ở spec 3.2–3.5 và ADR-002; file này không
lặp lại. Vấn đề chất lượng ghi ở `data_quality.md` (mã `Q#`). Số liệu lấy từ `profiling.md` (P1.2).

Dữ liệu đã xử lý của AIC2025 (vector, OCR, ASR, nhãn vật thể, keyframe) **không còn** (Q1, ADR-005).

## 1. Nguồn gốc

| Nguồn | Nơi lưu | Quyền | Nội dung |
|---|---|---|---|
| `HTV-Dataset-p1` | Kaggle Dataset (v2) | Chỉ đọc | 605 video lô K01–K20 |
| `HTV-Dataset-p2` | Kaggle Dataset `edwardchou74/htv-dataset-p2` | Chỉ đọc | 961 file = 873 video lô L21–L30 + 88 bản sao (Q2) |

Kho cố định (D17; chủ dự án xác nhận 2026-11-30): **1 478 video, 324,82 giờ, 245,15 GB**. Không có metadata
(kênh, ngày phát, chương trình) — chỉ có mã file và thông số kỹ thuật đo bằng ffprobe.

### Cấu trúc thư mục

```
p1: Videos_<lô>/video/<video_id>.mp4          ví dụ Videos_K01/video/K01_V001.mp4
p2: Videos_<lô>_<phần>/video/<video_id>.mp4   ví dụ Videos_L26_c/video/L26_V250.mp4
```

Phần thư mục `_a`, `_b`, … ở p2 chỉ là cách chia file khi tải lên, **không mang nghĩa** và không phải một phần của
mã video. L25 có thư mục `_a1`, `_b` chứa bản sao (Q2).

## 2. Định danh

| Tên | Định nghĩa | Ví dụ | Quy tắc |
|---|---|---|---|
| `video_id` | Tên file bỏ đuôi `.mp4` | `K01_V001` | Khớp `^[KL]\d{2}_V\d{3}$`; duy nhất trong kho sau khi bỏ bản sao; giữ nguyên làm khoá (spec 3.2) |
| `collection_group` | Phần lô của `video_id` (trước `_`) | `K01`, `L26` | 30 giá trị: K01–K20, L21–L30; partition key ở Zilliz (D9) |
| Số `Vyyy` | Số thứ tự trong lô | `V001` | Không liên tục ở vài lô (Q3) — không suy ra số video từ số lớn nhất |

`K` / `L` chỉ là tiền tố lô của bộ dữ liệu gốc, không có nghĩa nghiệp vụ được biết (H9).

## 3. `manifest/…/video_manifest.jsonl` (P1.1b)

Một dòng JSON cho mỗi file `.mp4`, sắp theo `relative_path`. Sinh bởi `scripts/data/video_manifest.py`; giữ nguyên
như Kaggle trả về (`manifest/` cho p1, `manifest/p2/` cho p2; sha256 ở `raw_manifest.md`).

| Trường | Kiểu | Đơn vị / miền | Nguồn | Ghi chú |
|---|---|---|---|---|
| `relative_path` | string | đường dẫn POSIX tính từ gốc dataset | hệ thống file | Duy nhất trong một dataset; không duy nhất theo video ở p2 (Q2) |
| `video_id` | string \| null | xem mục 2 | tên file | `null` nếu sai quy ước (hiện: 0 file) |
| `collection_group` | string \| null | `K01`…`L30` | tên file | |
| `size_bytes` | int | byte | hệ thống file | |
| `sha256` | string (64 hex) \| null | | băm toàn file | `null` chỉ khi chạy `--no-checksum`; dùng để phát hiện bản sao |
| `duration_ms` | int \| null | mili giây | ffprobe `format.duration`, làm tròn half-up | Đơn vị thời gian chung của dự án (spec 3.2) |
| `bit_rate` | int \| null | bit/s | ffprobe `format.bit_rate` | p1 1,03–3,89 Mb/s; p2 0,48–2,37 Mb/s |
| `video_codec` | string \| null | `av1`, `h264` | luồng video đầu tiên | Q5 |
| `width`, `height` | int \| null | pixel | luồng video đầu tiên | p1 1920×1080; p2 1280×720, 4 video 720×1280 (Q7) |
| `r_frame_rate` | string \| null | phân số `tử/mẫu` | ffprobe | **Nguồn chuẩn của FPS** (Q6, Q11) |
| `avg_frame_rate` | string \| null | phân số | ffprobe | Khác `r_frame_rate` ở 138 file p1 do làm tròn thời lượng (Q11) — không dùng |
| `fps` | float \| null | khung/giây, 3 chữ số thập phân | `r_frame_rate` làm tròn | Chỉ để đọc / thống kê; **không** dùng quy đổi frame → ms |
| `nb_frames` | int \| null | khung | ffprobe | Có ở mọi file; dùng kiểm chéo FPS |
| `audio_codec` | string \| null | `aac` | luồng âm thanh đầu tiên | `null` = không có âm thanh (hiện: 0 video) |
| `audio_channels` | int \| null | | | 2 ở mọi video |
| `audio_sample_rate` | int \| null | Hz | | 44 100 ở mọi video |
| `error` | string \| null | | ffprobe | `null` = đọc được; ngược lại là loại lỗi + mô tả ngắn (hiện: 0 file lỗi) |

Grain: **1 dòng = 1 file**. Sau khi bỏ bản sao (cùng `video_id` + `sha256`, giữ đường dẫn đầu tiên theo thứ tự):
**1 dòng = 1 video**.

## 4. `manifest/…/video_manifest_summary.{json,md}`

Tóm tắt do cùng script sinh ra: theo lô (số video, giờ, GB), phân phối FPS và độ phân giải, file lỗi, tên sai, nhóm
checksum trùng, video không âm thanh. **Đếm theo file, chưa bỏ bản sao** — số theo video ở `profiling.md`.

## 5. `profiling.{json,md}` (P1.2)

Sinh bởi `scripts/data/profile_manifest.py` từ hai manifest + hai file FPS (sha256 của từng đầu vào ghi trong
`inputs`). Số theo video sau khi bỏ bản sao.

| Khoá JSON | Nội dung |
|---|---|
| `inputs` | Tên, đường dẫn, sha256, số dòng của từng đầu vào |
| `datasets.<tên>` | `files`, `videos`, `copies`, `errors`, `hours`, `size_gb`, `groups` (theo lô), `duration_min` (min / p5 / trung vị / p95 / max, phút), `codecs`, `fps` (theo `r_frame_rate`), `resolutions`, `numbering_gaps` |
| `total` | `videos`, `hours`, `size_gb` toàn kho |
| `flags` | `probe_errors`, `invalid_names`, `duplicate_files`, `id_conflicts`, `no_audio`, `portrait`, `short_videos` (< 60 s), `nonstandard_fps`, `fps_inconsistent` (frame ÷ thời lượng lệch > 1 %) |
| `csv.<file>` | `rows`, `in_manifest`, `missing_from_manifest_by_group`, `fps_mismatches` |
| `csv_overlap`, `manifest_not_in_any_csv` | Giao giữa hai file FPS; video không có trong file FPS nào |
| `storage_estimate` | `assumptions` (mọi giả định) + `scenarios.low/high` (keyframe, segment, GB thô, chưa tính chỉ mục) |

## 6. File FPS cũ ở gốc repo (di sản AIC, chỉ để đối chiếu)

| File | Cột | Dòng | Phủ | Ghi chú |
|---|---|---|---|---|
| `videos_fps_1.csv` | `video_id` (string), `fps` (float) | 1 478 | Đúng 1 478 video của kho (K01–K20, L21–L30) | FPS khớp manifest 100 % |
| `videos_fps.csv` | như trên | 726 | L01–L24 | 128 dòng trùng `videos_fps_1.csv` (L21–L24); 598 video L01–L20 không có dữ liệu (Q4) |

Code cũ dùng hai file này để quy đổi frame → thời gian (H9). Hệ thống mới lưu thời gian bằng ms và lấy FPS từ
manifest; hai file **không** là nguồn sự thật (Q9).
