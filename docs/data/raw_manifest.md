# Manifest dữ liệu gốc (P1.1b)

Nguồn dữ liệu duy nhất của dự án (ADR-005): hai dataset Kaggle `HTV-Dataset-p1` (lô K) và `HTV-Dataset-p2`
(lô L). Chỉ đọc; không sửa các file trong `manifest/`. Phần đầu là p1; p2 và tổng hợp ở cuối.

## Lần chạy

| Mục | Giá trị |
|---|---|
| Dataset | Kaggle `HTV-Dataset-p1` v2 |
| Công cụ | `scripts/data/video_manifest.py` qua `notebooks/kaggle/p1_1b_video_manifest.ipynb` |
| Commit code | `c0375d5` (`main`, sau PR #10) |
| Ngày | 2026-11-30 (chủ dự án chạy trên Kaggle, CPU) |
| Kết quả | 605 file, 0 lỗi ffprobe, mã thoát 0 |

File output (giữ nguyên như Kaggle trả về):

| File | Nội dung | sha256 |
|---|---|---|
| `manifest/video_manifest.jsonl` | 1 dòng / video: mã, lô, kích thước, sha256, thời lượng ms, FPS, độ phân giải, codec, âm thanh | `a08b7d7f9116db2c5da79cc60997aa5f497f47979444ff6f4e16594f640fc639` |
| `manifest/video_manifest_summary.json` | Tóm tắt máy đọc | `38f0dad9e612a675565e3cb1fc89b934a535794d7ffbd56037844bf38f54bd0d` |
| `manifest/video_manifest_summary.md` | Tóm tắt dạng bảng | `18e40b785725d9153931ef3d6de33220bc0a2c871157124da24a933504c734da` |

## Tổng quan

| Chỉ số | Giá trị |
|---|---|
| Số video | **605**, lô **K01–K20** (28–32 video / lô) |
| Tổng thời lượng | **194,14 giờ** |
| Tổng dung lượng | 162,16 GB |
| Thời lượng / video | 12,8 – 25,0 phút (trung vị 19,4) |
| Độ phân giải | 1920×1080 cho cả 605 file |
| FPS | 30: 393 file · 25: 212 file — lô nào cũng trộn cả hai |
| Codec hình | **AV1: 478** · H.264: 127 |
| Âm thanh | AAC, 2 kênh, 44,1 kHz cho cả 605 file |
| Bitrate | 1,03 – 3,89 Mb/s (trung vị 1,69) |
| Tên file | Đều đúng quy ước `Kxx_Vyyy` |
| Checksum trùng | Không có |

Lô **K01** (baseline, ADR-005): 31 video, 9,70 giờ, 10,08 GB; 22 video 30 fps, 9 video 25 fps.

## Kiểm chéo sơ bộ

Kiểm bằng script tạm trên `video_manifest.jsonl`; P1.2 làm lại bằng script profiling có test.

- **FPS:** `r_frame_rate` chỉ có `25/1` hoặc `30/1`. 138 file có `avg_frame_rate` khác `r_frame_rate` nhưng
  `nb_frames ÷ thời lượng` lệch tối đa 0,0085 % so với FPS danh định (K03_V026: 29,997 so với 30) — chỉ là
  làm tròn thời lượng ở cuối file, không phải video tốc độ khung thay đổi. Không file nào lệch quá 1 %.
  `nb_frames` có ở mọi file.
- **`videos_fps_1.csv`** (1 478 dòng): chứa đủ 605 video K01–K20 của manifest, **FPS khớp 100 %**; số video từng lô
  K khớp manifest. 873 dòng còn lại là lô L21–L30, không có trong dataset này.
- **`videos_fps.csv`** (726 dòng): chỉ có lô L01–L24, không video nào trong dataset này. Hai file CSV giao nhau 128
  dòng (L21–L24).
- Như vậy các lô **L** (L01–L30, khoảng 1 600 video theo hai file CSV) không nằm trong `HTV-Dataset-p1`.

## Hệ quả

- **Dung lượng nhỏ hơn ước lượng cũ.** Spec 3.4 và ADR-002 ước "~500 giờ"; thực tế 194 giờ. Ở 10–30
  keyframe / phút: khoảng 117 000 – 350 000 keyframe, thấp hơn nhiều mức 0,5–1 triệu đã ước. Điều kiện 1 của
  ADR-002 (vừa 5 GB Zilliz) nhiều khả năng đạt; số keyframe / phút thật đo trên K01 ở P2a.3.
- **AV1 chiếm 79 %.** Bước đọc video của pipeline (tách cảnh, trích keyframe) phải giải mã được AV1 — kiểm ffmpeg /
  OpenCV trên Kaggle ở P2a.3; spec 8.8 bước 1 đã có "chuẩn hoá mp4 H.264" nếu cần. Ghi thành Q# ở P1.3.
- **FPS trộn 25 / 30 trong cùng lô:** pipeline lưu thời gian bằng ms (spec 3.2), không phụ thuộc FPS; khi quy đổi
  frame → ms dùng phân số `r_frame_rate`, không dùng FPS đã làm tròn.
- Các lô L nằm ở dataset thứ hai **Kaggle `HTV-Dataset-p2`** (`edwardchou74/htv-dataset-p2`, chủ dự án cho biết
  2026-11-30); manifest ở mục dưới.

## Dataset thứ hai: `HTV-Dataset-p2` (lô L21–L30)

| Mục | Giá trị |
|---|---|
| Dataset | Kaggle `edwardchou74/htv-dataset-p2` |
| Commit code | `c0375d5`; chủ dự án chạy 2026-11-30, 961 file, 0 lỗi ffprobe |
| Output | `manifest/p2/` (giữ nguyên) |

| File | sha256 |
|---|---|
| `manifest/p2/video_manifest.jsonl` | `abffd43b11f8743a1cdf45b9fbaeb3ac02d8183f3e0eb8989211954dd5f500ab` |
| `manifest/p2/video_manifest_summary.json` | `296a2a6666c13f1a77ea4d89bbe329032c4cb7ef1132ef93b944e8b4a2bd6442` |
| `manifest/p2/video_manifest_summary.md` | `1c2969f866ae177e49dc6417a96ba70f25ce84c9b9b24299b6a2997d6d96fd51` |

Lưu ý: bảng theo lô trong `video_manifest_summary.md` của p2 **đếm cả bản trùng** (961 file); số dưới đây đã khử
trùng theo `video_id` (cùng `video_id` luôn cùng checksum).

| Chỉ số | Giá trị |
|---|---|
| File | 961 = **873 video khác nhau** + 88 bản sao |
| Bản sao | Lô L25 nằm ở 3 thư mục: `Videos_L25_a` (88 video) và hai thư mục con chép lại `Videos_L25_a1` (49) + `Videos_L25_b` (39), trùng checksum từng file với `_a` |
| Lô | L21–L30; L26 có 498 video ngắn (5 thư mục `_a`…`_e`) |
| Tổng thời lượng | **130,68 giờ** (khử trùng; tóm tắt gốc ghi 166,91 giờ vì đếm cả bản sao) |
| Tổng dung lượng | 82,98 GB (khử trùng; 95,83 GB nếu đếm bản sao) |
| Thời lượng / video | 0,54 – 45,6 phút (trung vị 5,4) |
| Độ phân giải | 1280×720: 869 · **720×1280 (dọc): 4** — L24_V040, L24_V041, L24_V044, L24_V045, đều dưới 1 phút |
| FPS (`r_frame_rate`) | 25/1: 781 · 30/1: 61 · 30000/1001 (29,97): 30, đều ở L25 · **13219/500 (26,438): 1** — L24_V044 |
| Codec | H.264 cả 873; AAC 2 kênh 44,1 kHz cả 873 |

Kiểm chéo: `nb_frames ÷ thời lượng` lệch tối đa 0,24 % (L24_V041) so với FPS danh định, không file nào quá 1 %.
`videos_fps_1.csv` chứa đúng 873 video L21–L30 này, FPS khớp hết (sai số ≤ 0,01).

## Toàn bộ kho (p1 + p2)

| | Video | Giờ | GB |
|---|---|---|---|
| p1 — K01–K20 | 605 | 194,14 | 162,16 |
| p2 — L21–L30 (khử trùng) | 873 | 130,68 | 82,98 |
| **Tổng** | **1 478** | **324,82** | **245,14** |

- 1 478 video **trùng khớp đúng** danh sách `videos_fps_1.csv` (1 478 dòng), FPS khớp toàn bộ.
- **Lô L01–L20 không có ở p1 lẫn p2:** `videos_fps.csv` liệt kê 598 video L01–L20 (và 128 video L21–L24 đã có ở p2).
  Chủ dự án xác nhận 2026-11-30: **không có dataset nào khác** — kho cố định là p1 + p2, 1 478 video / 325 giờ.
- Dung lượng ước tính (spec 3.4): 325 giờ × 10–30 keyframe/phút ≈ 195 000–585 000 keyframe; segment ASR 5–15 s ≈
  78 000–234 000, thêm OCR theo keyframe → khoảng 1–2,5 GB trên Zilliz, vẫn trong 5 GB.

Mục cho `data_quality.md` (P1.3):

- Bản sao L25 trong p2 → pipeline lấy danh sách video theo `video_id` duy nhất; loader idempotent theo `video_id`
  (S14) nên nạp lại bản sao không tạo bản ghi trùng.
- 4 video dọc 720×1280 ngắn ở L24 (có thể là clip mạng xã hội) → keyframe vẫn trích được; cân nhắc gắn cờ.
- 1 video FPS lạ 26,438 (L24_V044) → thời gian lưu bằng ms nên không ảnh hưởng; quy đổi frame dùng phân số.
- Hai dataset khác nhau: p1 1080p, 79 % AV1, video 13–25 phút; p2 720p, H.264, phần lớn video ngắn (L26).
