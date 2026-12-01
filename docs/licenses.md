# Giấy phép model và thư viện

Quy tắc (AGENTS.md, spec N7): model chỉ dùng giấy phép Apache-2.0 / MIT / BSD / CC-BY; không dùng Ultralytics YOLO,
InsightFace. Mọi model hoặc thư viện xử lý dữ liệu mới thêm vào đây trong cùng PR. Kiểm ngày 2026-12-01.

## Model

| Thành phần | Phiên bản / nguồn | Giấy phép | Dùng cho | Ghi chú |
|---|---|---|---|---|
| TransNetV2 (tách cảnh) | Gói `transnetv2-pytorch` 1.0.5 (PyPI), kèm trọng số `transnetv2-pytorch-weights.pth` (30,5 MB) chuyển từ bản TensorFlow gốc `soCzech/TransNetV2` | MIT (code gốc © Souček, Lokoč; bản PyTorch © Allen Day) | Pipeline bước 2 (P2a.3) | Trọng số gốc không ghi giấy phép riêng; repo gốc MIT. Gói do một người bảo trì → ghim `==1.0.5`, `uv.lock` ghi hash. Gói cài kèm thư mục `tests/` ở site-packages (không ảnh hưởng test của dự án) |
| BEiT-3 base, COCO retrieval (`beit3_base_patch16_384_coco_retrieval.pth`, `beit3.spm`) | README chính thức `microsoft/unilm/beit3` trỏ tới GitHub release `addf400/files` (tác giả BEiT) | MIT (repo `microsoft/unilm`) | Embedding ảnh / văn bản 768 chiều (P2a.2) | Tải 2026-12-01 về `D:/heliosearch-data/models/beit3/` (ngoài git): checkpoint 445 MB fp16, sha256 `df39666a88508ccd356567616582bc62cd56fa86ad6a8f8e50471b35217c8629`; `beit3.spm` sha256 `6f5e2fefcf793761a76a6bfb8ad35489f9c203b25557673284b6d032f41043f4`. Nạp bằng `torch.load(weights_only=True)` |

## Thư viện xử lý dữ liệu

| Thư viện | Phiên bản | Giấy phép | Dùng cho | Ghi chú |
|---|---|---|---|---|
| PyAV (`av`) | 18.1.1 | BSD-3-Clause | Giải mã video trong pipeline | Wheel kèm FFmpeg (LGPL) có `libdav1d` (giải mã AV1, Q5) và `libsvtav1` (chỉ dùng trong test để sinh clip). 19.x cần Python ≥ 3.12; 18.1.0, 19.0.0, 19.0.1 bị rút (lỗi giải mã âm thanh) |
| pyarrow | 26.0.1 | Apache-2.0 | Ghi `shots.parquet`, `keyframes.parquet` (spec 3.5) | |
| Pillow | 13.0.0 | MIT-CMU (HPND) | Lưu keyframe WebP, dHash | |
| NumPy | 2.4.6 | BSD-3-Clause | Mảng khung hình | |
| PyTorch / torchvision | 2.9.1 / 0.24.1 (CPU) | BSD-3-Clause | Chạy model | Ghim theo `requirements.txt` cũ (P0.5) |
| torchscale | 0.2.0 | MIT (`microsoft/torchscale`) | Kiến trúc BEiT-3 (P2a.2) | Kéo theo `timm` 0.4.12 (Apache-2.0) và `fairscale` 0.4.0 (BSD-3-Clause); code dự án không gọi trực tiếp hai gói này |
| httpx | 0.29.0 | BSD-3-Clause | Gọi OpenRouter (ADR-009) | `deep-translator` (Google Translate không chính thức) đã bỏ 2026-12-01 |
| pymilvus | 3.0.3 | Apache-2.0 | Loader Zilliz (P2a.4) và adapter tìm kiếm (P2a.5) | Gọi `load_dotenv()` lúc import (nạp `.env` vào môi trường tiến trình) — test bỏ `HELIO_*` bằng `conftest.py` gốc |
| nltk + WordNet | 3.10.4 | Apache-2.0 (nltk); WordNet license (Princeton, cho phép dùng tự do) | Mở rộng truy vấn (P2a.6) | Dữ liệu `nltk_data/` cục bộ, không đưa vào git |
| python-multipart | 0.0.34 | Apache-2.0 | Form của API cũ | |
| sentencepiece | 0.2.3 | Apache-2.0 | Tokenizer BEiT-3 (thay cho cả gói `transformers`) | Khớp `XLMRobertaTokenizer` trên 7 câu thử (kiểm 2026-12-01) |

## Giao diện và hạ tầng

| Thành phần | Phiên bản | Giấy phép | Dùng cho | Ghi chú |
|---|---|---|---|---|
| TailAdmin free (mẫu dashboard) | bản cộng đồng | MIT | Tham khảo bố cục, bảng màu cho `apps/web` (P2a.10) | Không chép code: CSS viết tay theo bố cục |
| Inter, JetBrains Mono (font) | Google Fonts | SIL OFL 1.1 | Chữ giao diện web | Tải từ Google Fonts lúc mở trang; không có mạng thì dùng font hệ thống |
| nginx-unprivileged | 1.27-alpine | BSD-2-Clause (nginx) | Phục vụ web + proxy API trong compose (P2a.12) | |
