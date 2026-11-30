# Manifest dữ liệu gốc (P1.1b)

Nguồn dữ liệu duy nhất của dự án (ADR-005). Chỉ đọc; không sửa các file trong `manifest/`.

## Lần chạy

| Mục | Giá trị |
|---|---|
| Dataset | Kaggle `HTV-Dataset-p1` v2 |
| Công cụ | `infra/data/video_manifest.py` qua `notebooks/kaggle/p1_1b_video_manifest.ipynb` |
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
  2026-11-30). Chạy cùng notebook với dataset đó để có manifest riêng → `manifest/p2/`; kho đầy đủ = p1 + p2 (D4).
