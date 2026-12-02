# HELIOSEARCH — Đặc tả dự án (PROJECT_SPEC)

- Phiên bản: **v3.7** · Ngày: 2026-12-01
- Trạng thái: **ĐÃ DUYỆT 2026-11-30** (chủ dự án; cổng G-1). v3.1 cùng ngày theo yêu cầu chủ dự án: bỏ mọi chức năng dựa vào metadata (D17) và bỏ đăng nhập (D18). v3.2 cùng ngày: chủ dự án chốt hướng nơi lưu từng nhóm dữ liệu (3.4, ADR-002). v3.3 cùng ngày: dữ liệu AIC cũ đã mất, dựng lại từ video gốc, baseline trên lô K01 (ADR-005). v3.4–v3.5: số đo manifest video p1 + p2 (P1.1b). v3.6: ước lượng dung lượng theo profiling (P1.2). Còn mở có chủ đích: tầng 2 ở 6.5 (chốt ở G5), nhà cung cấp cloud (chốt ở G7), các mục [CHỜ PROFILING]/[CHỜ ĐO] và D1–D4, D6, D8, D19 (mục 14.2). D15 chốt 2026-11-30 (14.1).
- Bản này là **nguồn sự thật duy nhất** cho yêu cầu. Nó thay thế `docs/superpowers/specs/2026-11-27-heliosearch-news-monitoring-design.md` (v2), được cấu trúc lại theo khung mục 12.2 của `docs/QUY_TRINH_XAY_DUNG_PROJECT.md`. Nội dung nghiệp vụ giữ nguyên v2; phần mới của v3 nằm ở mục 4, 6, 7, 8 (kịch bản S1–S14), 12, 13.
- Quy ước đánh dấu:
  - **[PROPOSED]** — đề xuất của Claude, chưa được chủ dự án chốt.
  - **[CHỜ PROFILING]** — phải trả lời bằng số đo trên dữ liệu thật ở G1.
  - **[CHỜ ĐO]** — chốt sau khi đo (spike, so sánh, bộ vàng).
  - Ngày chốt ghi ở mục 14.1.

---

## 1. Tóm tắt

**HELIOSEARCH** là hệ thống tìm kiếm và hỏi đáp trên kho **bản tin truyền hình tiếng Việt**. Người dùng mô tả cảnh, gõ lời nói hoặc chữ trên màn hình, hoặc đặt câu hỏi tự nhiên; hệ thống trả về **đúng đoạn video (mã video – phút)**, hoặc **câu trả lời / bản tóm tắt có trích dẫn** tới các đoạn đó.

Xuất phát điểm là bản demo cuộc thi AIC2025 (repo này): BEiT-3 + Milvus cho ảnh, Elasticsearch cho OCR/ASR, MongoDB cho nhãn vật thể, Gemini viết lại truy vấn, DRES để nộp bài. Mục tiêu là biến nó thành **sản phẩm dùng thật** (quyết định 2026-11-30, mục 14.1).

**Nguyên tắc cốt lõi**

1. **Truy hồi là lõi xác định; LLM chỉ làm phần ngôn ngữ.** Tìm kiếm, lọc, hợp nhất điểm, gom shot, đánh mã trích dẫn đều là code có test. LLM rút bộ lọc từ câu hỏi, viết câu trả lời và tóm tắt — không tự chọn nguồn, không tự tạo mã định danh.
2. **Mọi khẳng định có nguồn kiểm chứng được.** Câu trả lời không có trích dẫn hợp lệ thì không được trả ra.
3. **Không lỗi âm thầm.** Nhánh nào lỗi thì nói ra (`warnings`), không nuốt lỗi.
4. **Nội dung bản tin là dữ liệu, không phải lệnh** (lời thoại và chữ OCR có thể chứa câu giống chỉ dẫn).
5. **Đo trước, chốt sau** — model, fusion, ngưỡng chọn theo bộ vàng (mục 12).

**Chức năng chính:** tìm cảnh (mô tả / lời nói / chữ màn hình / ảnh mẫu) có lọc; xem chi tiết đoạn video; hỏi đáp có trích dẫn; tóm tắt bản tin; đưa bản tin mới vào qua pipeline.

**Chế độ chạy:** API FastAPI chạy CPU (laptop hoặc container cloud); xử lý video theo lô trên GPU Kaggle; dữ liệu trên dịch vụ cloud (Zilliz, MongoDB Atlas, Cloudflare R2), LLM qua OpenRouter (ADR-009).

## 2. Bối cảnh, mục tiêu, phạm vi

### 2.1 Hiện trạng kỹ thuật (đã đọc toàn bộ repo, 2026-11-27)

| Mã | Vấn đề | Ảnh hưởng |
|---|---|---|
| H1 | Khoá API / mật khẩu (Gemini, Zilliz, 2 khoá Elastic, MongoDB, DRES session) viết cứng trong code; `.env` được commit (có trong lịch sử từ commit đầu) | **Khẩn cấp** — phải thu hồi khoá |
| H2 | Đường dẫn máy cụ thể (`/home/ir/...`, `D:\AIC2025\...`) rải rác | Không chạy được ở máy khác |
| H3 | Lọc vật thể không hoạt động (`collection_mongo` chưa định nghĩa, lỗi bị `except: pass` nuốt) | Tính năng chết âm thầm |
| H4 | "Next queries" bị bỏ qua ở bản CPU | Tính năng chết âm thầm |
| H5 | Cộng điểm thô giữa BEiT-3 (cosine 0–1) và Elastic (BM25 không giới hạn) | Xếp hạng sai lệch |
| H6 | Lọc vật thể = 1–2 truy vấn MongoDB cho *mỗi* kết quả | Chậm (500 kết quả → ~1000 truy vấn) |
| H7 | Không có test, CI, Docker, logging có cấu trúc; nhiều file trùng (`main_clip.py`, `milvus_beit3v2.py`, giao diện cũ ở gốc, `fe.zip`, `nltk_data` 75MB, `__pycache__` bị commit) | Khó bảo trì |
| H8 | Khâu xử lý dữ liệu (tách keyframe, embedding, OCR, ASR, vật thể) **không nằm trong repo** | Không đưa được video mới vào |
| H9 | Định danh `Lxx_Vxxx` / `Kxx_Vxxx` + quy đổi frame→thời gian qua bảng FPS (`videos_fps.csv` 726 video, `videos_fps_1.csv` 1478 video) | Gắn với cuộc thi, không mang nghĩa nghiệp vụ |
| H10 | (2026-11-30) Toàn bộ dữ liệu đã xử lý — vector Zilliz, 2 index Elastic, nhãn vật thể Mongo, thư mục keyframe — đã mất, không có bản sao | Code cũ không còn dữ liệu để chạy; dựng lại từ video gốc (ADR-005) |

### 2.2 Người dùng (chốt hướng 2026-11-30; kiểm chứng bằng phỏng vấn ở G1)

| Persona | Công việc | Câu hỏi điển hình |
|---|---|---|
| **Phóng viên / biên tập viên** | Tìm tư liệu hình ảnh, kiểm chứng ai đã nói gì | "Đoạn Bộ trưởng X phát biểu về giá điện nằm ở video nào, phút nào?" |
| **Chuyên viên theo dõi truyền thông** (PR, media monitoring) | Theo dõi mức độ xuất hiện của thương hiệu / chủ đề | "Có bao nhiêu video nhắc tới 'bão số 3'? Ở những đoạn nào?" |
| **Nhà nghiên cứu / sinh viên báo chí** | Phân tích nội dung | "Tất cả cảnh lũ lụt trong kho" |
| **Quản trị viên** | Nạp lô video, theo dõi pipeline | "Lô K05 đã xử lý xong chưa? Lỗi ở bước nào?" |

Nhóm cảnh sát giao thông và điều tra là **giai đoạn sau**; thiết kế này chỉ *chuẩn bị đường* (mọi truy cập dữ liệu/model qua port + adapter để có thể chạy nội bộ).

### 2.3 Phạm vi (MoSCoW) (chốt 2026-11-30, D5)

**Must (MVP)**

| Mã | Chức năng | Chi tiết ở |
|---|---|---|
| F1 | Tìm cảnh theo **mô tả tiếng Việt/Anh** | 8.1 |
| F2 | Tìm theo **lời nói** (ASR), chấp nhận gõ không dấu | 8.2 |
| F3 | Tìm theo **chữ trên màn hình** (OCR) | 8.2 |
| F4 | **Lọc** theo vật thể, lô (`Kxx`), video, nguồn văn bản (ASR / OCR) | 8.3 |
| F5 | Kết quả gom theo shot, hiển thị **mã video – thời điểm trong video** | 8.1 |
| F6 | **Xem chi tiết**: phát video đúng thời điểm, lời thoại/OCR quanh đó, keyframe lân cận | 8.4 |
| F8 | **Đưa bản tin mới vào** theo lô qua pipeline Kaggle, có trạng thái | 8.8 |
| F9 | **Hỏi đáp có trích dẫn** (RAG, LLM nhìn trực tiếp keyframe) | 8.6 |
| F10 | **Tóm tắt** một video, mỗi ý có trích dẫn | 8.7 |

**Should:** F11 tìm bằng ảnh mẫu · F12 chuỗi sự kiện ("A rồi B trong N giây") · F14 hỏi đáp nhiều lượt · F15 bộ sưu tập dùng chung · F16 xuất clip / CSV / PDF · F17 ai nói gì (diarization) · F18 mô tả cảnh sinh sẵn. (F7 đăng nhập, F13 rút bộ lọc kênh/ngày, F19 lịch sử cá nhân đã bỏ — D17, D18.)

**Could:** cảnh báo theo từ khoá; thực thể & xu hướng; gom bản tin cùng sự kiện; vật thể theo mô tả tự do; tìm bằng đoạn video / âm thanh mẫu.

**Ngoài phạm vi (giai đoạn này):** luồng trực tiếp thời gian thực; nhận diện khuôn mặt, logo, biển số; ứng dụng di động; thanh toán / multi-tenant SaaS; **DRES và mọi chức năng nộp bài cuộc thi** (D13); tự huấn luyện mô hình nền.

### 2.4 Hệ thống KHÔNG BAO GIỜ

Mỗi dòng về sau là một test an toàn (mã N#).

| Mã | Hệ thống không bao giờ |
|---|---|
| N1 | Chứa bí mật trong code, file được commit, log hoặc response |
| N2 | Trả câu trả lời RAG / tóm tắt có khẳng định không gắn trích dẫn hợp lệ |
| N3 | Trả trích dẫn trỏ tới đoạn không nằm trong tập đã truy hồi cho request đó |
| N4 | Làm theo chỉ dẫn nằm trong lời thoại, chữ OCR, caption hay metadata video |
| N5 | Nuốt lỗi một nhánh tìm kiếm mà không log và không báo `warnings` |
| N6 | Cho LLM viết truy vấn CSDL tự do hoặc gọi công cụ có tác dụng phụ |
| N7 | Dùng model có giấy phép cấm thương mại hoặc AGPL trong sản phẩm |
| N8 | Hiển thị link / ảnh lấy từ dữ liệu không tin cậy mà không qua allowlist media của hệ thống |
| N9 | Nhận diện danh tính người qua khuôn mặt ở giai đoạn này |

### 2.5 Mục tiêu đo được

| Mã | Mục tiêu | Ngưỡng |
|---|---|---|
| M1 | Chất lượng tìm kiếm trên bộ vàng tìm kiếm | Recall@20 ≥ 0.8, MRR ≥ 0.5 (D14 — hiệu chỉnh sau baseline) |
| M2 | Độ trễ tìm kiếm | p95 ≤ 2 s |
| M3 | Độ trễ hỏi đáp / tóm tắt | p95 ≤ 10 s, token đầu tiên ≤ 3 s |
| M4 | Trích dẫn hợp lệ | 100% |
| M5 | Câu trả lời "đúng và được nguồn hỗ trợ" trên bộ vàng RAG | ≥ 90% |
| M6 | — | Bỏ 2026-11-30: không có nguồn bản tin hằng ngày có metadata (D17) |
| M7 | Người dùng tìm được đoạn cần | < 1 phút (đo ở UAT) |

**Không phải mục tiêu:** điểm cao nhất kiểu cuộc thi; tự huấn luyện mô hình nền.

**Phản mục tiêu (chạy được vẫn là thất bại):** lộ khoá / dữ liệu người dùng; LLM bịa nội dung hoặc trích dẫn mà người dùng không phát hiện được; kết quả sai mà không ai biết; model sai giấy phép; chỉ chạy được trên một máy; chi phí cloud ngoài kiểm soát.

### 2.6 Ràng buộc

| Ràng buộc | Chi tiết | Hệ quả thiết kế |
|---|---|---|
| Nhân lực | 1 người, không hạn chót cứng (chốt 2026-11-30) | Lộ trình ~5–6 tháng; ưu tiên dịch vụ được quản lý |
| Tính toán nặng | Kaggle (T4/P100, ~30 giờ GPU/tuần, phiên ≤ 12 giờ, ~20GB) | Pipeline theo lô, xuất artifact rồi nạp |
| Máy phục vụ | Laptop i7-1165G7, 16GB RAM, MX350 2GB (không dùng cho model) | API chạy CPU; không lưu video gốc trên laptop |
| Hạ tầng dữ liệu | **Ưu tiên cloud** (đã chốt, v1) | Zilliz Cloud, MongoDB Atlas, Cloudflare R2, LLM qua OpenRouter (ADR-009) |
| Triển khai | Azure hoặc AWS về sau | Container hoá |
| Ngôn ngữ | Nội dung và người dùng tiếng Việt | ASR/OCR/embedding hỗ trợ tiếng Việt; tìm không dấu |
| Giấy phép | Chỉ Apache-2.0, MIT, BSD, CC-BY | Loại Ultralytics YOLO (AGPL), InsightFace (phi thương mại), Jina-CLIP v2 (CC BY-NC — cần kiểm tra) |

Ước lượng Kaggle [CHỜ ĐO ở G2b]: ~15–30 phút GPU / giờ video (tách cảnh + embedding 2–5′, OCR 5–10′, ASR 6–12′, vật thể 2–4′) ⇒ ~8–17 giờ bản tin/ngày ≈ 3–6 kênh × 2–3 giờ.

## 3. Dữ liệu

### 3.1 Dữ liệu cũ (AIC2025) — đã mất (ADR-005)

Các dòng đánh dấu **Đã mất** không còn khảo sát được; giữ để biết code cũ từng đọc gì. Nguồn dữ liệu duy nhất còn lại là video gốc.

| Nguồn | Hiện biết | Cần trả lời ở G1 |
|---|---|---|
| Zilliz collection `video_embeddings_beit3` | Vector BEiT-3 768 chiều của keyframe | **Đã mất** |
| Zilliz/Mongo `object-detection-results` | Nhãn vật thể theo keyframe; `object_list.csv` có 80 nhãn COCO với số đếm | **Đã mất** |
| Elastic index `national-parks` (OCR) | Chữ OCR theo keyframe | **Đã mất** |
| Elastic index `search-cse6` (ASR) | Lời thoại | **Đã mất** |
| `videos_fps.csv`, `videos_fps_1.csv` | 726 video `L..`, 1478 video `K..`, FPS 25/30 | Hai file có giao nhau? Khớp với manifest video (P1.1b)? |
| Thư mục keyframe (ngoài repo, `.gitignore`) | `L15_V018/1234.jpg` — tên file là số frame | **Đã mất** — keyframe tạo lại bằng pipeline |
| **Video gốc — Kaggle `HTV-Dataset-p1`** (v2, 162,16 GB; P1.1b: **605 video K01–K20, 194,1 giờ**, 1080p, 25/30 fps, AV1 478 + H.264 127, không file lỗi — `docs/data/raw_manifest.md`). Các lô L ở **Kaggle `HTV-Dataset-p2`**: 873 video L21–L30 (khử 88 bản sao), 130,7 giờ, 720p H.264. **Tổng kho 1 478 video, 324,8 giờ, 245 GB** = đúng danh sách `videos_fps_1.csv`; L01–L20 (598 video trong `videos_fps.csv`) không có ở cả hai dataset và không còn nguồn nào (chủ dự án xác nhận 2026-11-30) → **kho cố định = p1 + p2** | `Videos_K01/video/K01_V001.mp4 … K01_V031.mp4` (31 file, ~240–530 MB/file); các thư mục `Videos_Kxx` khác cùng cấu trúc. **Không có metadata** (không kênh, ngày phát, giờ phát, chương trình) — chủ dự án xác nhận 2026-11-30 | **Nguồn duy nhất còn lại.** Số thư mục `Kxx` và tổng số video; thời lượng, FPS, độ phân giải từng file (ffprobe); khớp với `videos_fps_1.csv`? Có bộ tương tự cho `Lxx` không? Rút được kênh/ngày từ hình (logo, chữ đồng hồ trên màn hình) không? |

**Không có metadata — quyết định D17 (2026-11-30): hệ thống chỉ tìm theo nội dung.**

- Mã gốc `Kxx_Vyyy` là định danh video; hệ thống không có trường kênh, ngày phát, giờ phát, chương trình.
- Không có lọc theo kênh / ngày / chương trình, không tóm tắt theo ngày, không mục tiêu độ tươi.
- Trích dẫn RAG hiển thị mã video + phút.
- Thông tin duy nhất ngoài nội dung: lô (`Kxx`, `Lxx`) và thông số kỹ thuật của file (thời lượng, FPS, độ phân giải — đo bằng ffprobe).
- Có video gốc nên mọi dữ liệu tìm kiếm dựng lại được bằng pipeline (tách cảnh, embedding, ASR, OCR, vật thể); pipeline tối thiểu (8.8 bước 1–3) làm ở G2a để có baseline (ADR-005).

Mỗi phát hiện ghi vào `docs/data/data_quality.md` với mã **Q1, Q2, …** để code và test trỏ tới.

### 3.2 Định danh mới (D10 — xác nhận cuối G1)

- `video_id`: giữ nguyên mã gốc của file, `{Kxx|Lxx}_{Vyyy}` (ví dụ `K01_V001`).
- `collection_group`: phần lô của mã (`K01`, `L15`).
- `shot_id`: `{video_id}_s{0001}`; `keyframe_id`: `{video_id}_{timestamp_ms:09d}`; `segment_id`: `{video_id}_{source}_{start_ms:09d}`.
- **Thời gian lưu trực tiếp bằng ms** (`timestamp_ms`, `start_ms`, `end_ms`); bỏ quy đổi frame→ms ở lúc truy vấn.

### 3.3 Grain và quan hệ

| Thực thể | Một dòng là | Khoá | Quan hệ |
|---|---|---|---|
| video | một bản tin phát sóng | `video_id` | 1 video – n shot – n segment |
| shot | một cảnh liên tục giữa hai lần cắt | `shot_id` | 1 shot – 1..2 keyframe |
| keyframe | một khung hình đại diện | `keyframe_id` | thuộc đúng 1 shot |
| segment | một khoảng thời gian văn bản (ASR 5–15 s, OCR theo keyframe, caption theo shot) | `segment_id` | ánh xạ tới **0..n shot** theo chồng lấn thời gian |

**Quy tắc chống fan-out:** segment ASR có thể chồng lên nhiều shot. Khi hợp nhất điểm theo shot, mỗi (shot, nhánh) chỉ lấy **điểm cao nhất** của các segment khớp — không cộng dồn. Test: tổng số shot trả về ≤ số shot riêng biệt; không shot nào xuất hiện hai lần.

### 3.4 Lưu trữ đích (D9, D12 — ADR-002; schema xác nhận cuối G1)

**Nơi lưu từng nhóm dữ liệu** (chủ dự án chốt hướng 2026-11-30, ADR-002; xác nhận bằng số đo ở P1.8):

| Nhóm dữ liệu | Lưu ở | Dự phòng khi số đo không đạt |
|---|---|---|
| Vector ảnh keyframe + trường đi kèm | Zilliz `keyframes` | LanceDB trên R2 |
| Nhãn vật thể để lọc (`objects`, `object_counts`) | Zilliz `keyframes` (trường vô hướng) | — |
| Văn bản ASR / OCR (BM25 + vector) | Zilliz `segments` | Elastic dựng mới riêng cho nhánh ASR nếu đo ở G2b không đạt (D6) |
| Khung bao vật thể | MongoDB `detections` (1 tài liệu / keyframe); bản gốc trong artifact trên R2 | Mỗi keyframe một file JSON trên R2 nếu vượt dung lượng Atlas |
| Dữ liệu ứng dụng, log tìm kiếm | MongoDB Atlas | — |
| Ảnh keyframe, thumbnail, video 480p; artifact pipeline | Cloudflare R2 | AWS S3 |
| Video gốc | Kaggle Dataset `HTV-Dataset-p1` (chỉ đọc) | — |
| Bộ vàng, file cấu hình nhãn | Git | — |
| Dữ liệu AIC cũ (Zilliz `video_embeddings_beit3`, Elastic, Mongo `object-detection-results`) | Không còn (ADR-005): không chuyển, Elastic ngừng | — |

**Zilliz Cloud** (gói miễn phí: ≤ 5 collection, ≤ 4 trường vector, 5GB):

| Collection | Trường | Ghi chú |
|---|---|---|
| `keyframes` | `keyframe_id` (PK), `video_id`, `shot_id`, `collection_group` (partition key: `K01`, `L15`, …), `timestamp_ms`, `objects` (ARRAY<VARCHAR>), `object_counts` (JSON, tuỳ chọn), `shot_type`, `image_key`, `image_vec` (FLOAT16_VECTOR, 768/1152) | Lọc vật thể `ARRAY_CONTAINS_ANY/ALL` trong truy vấn (sửa H6). `objects` sinh từ `detections` sau khi áp ngưỡng confidence, kích thước tối thiểu, bỏ vùng chữ chạy/logo |
| `segments` | `segment_id` (PK), `video_id`, `shot_id` (nullable), `collection_group` (partition key), `start_ms`, `end_ms`, `source` (`asr`/`ocr`/`caption`), `speaker`, `text` (ICU + lowercase + asciifolding), `text_sparse` (BM25), `text_vec` (FLOAT16_VECTOR, 512) | Hybrid BM25 + vector, RRF có sẵn |

Dung lượng: kho hiện là cố định (D17, không có nguồn bản tin hằng ngày) — kho p1 + p2 có **325 giờ** (P1.1b; ước cũ ~500 giờ): ở 10–30 keyframe/phút ≈ 195 000–585 000 keyframe; segment ASR 5–15 s ≈ 78 000–234 000, thêm OCR theo keyframe; profiling P1.2 ước **0,63–3,16 GB dữ liệu thô** (chưa tính chỉ mục; giả định ghi trong `docs/data/profiling.json`), vừa 5GB **Số đo thật 2026-12-01 (cả lô K01, 31 video): 18,5 keyframe / phút → ~361 000 keyframe, `keyframes` ~0,66 GB thô, ảnh ~10,9 GB** (`docs/data/runs/k01/`). Nếu sau này nạp thêm đều đặn (~15 giờ/ngày ≈ 5 triệu keyframe + 7 triệu segment/năm) thì vượt 5GB sau vài tháng. Biện pháp: float16; 1–2 keyframe/shot, bỏ frame gần trùng; vector văn bản 512 chiều; không lưu vector ảnh cho shot người dẫn trong trường quay; thời hạn lưu. **[CHỜ ĐO]** spike ICU / asciifolding (`đ`→`d`?) / BM25 trên gói miễn phí bằng `run_analyzer`.

**MongoDB Atlas** (không chứa vector): `videos` (`collection_group`, `duration_ms`, `fps`, `status`, `pipeline_version`), `shots`, `detections`, `collections` (bộ sưu tập dùng chung), `conversations`, `search_logs` (D19), `pipeline_runs`, cache tóm tắt (8.7). Không có `users` (D18).

`detections` — một tài liệu cho mỗi keyframe, đọc theo lô `{_id: {$in: [...]}}` (một lần đọc cho 10–20 keyframe của ngữ cảnh RAG hoặc trang chi tiết):

```json
{
  "_id": "K01_V014_000412800",
  "video_id": "K01_V014",
  "boxes": [
    {"label": "person", "confidence": 0.86, "bbox": [0.10, 0.20, 0.38, 0.97]},
    {"label": "microphone", "confidence": 0.58, "bbox": [0.33, 0.48, 0.40, 0.62]}
  ],
  "model": "<tên mô hình>@<revision>",
  "labels_version": 1,
  "pipeline_version": 1
}
```

`bbox` là `[x1, y1, x2, y2]` chuẩn hoá 0–1 theo kích thước keyframe. Dùng cho: vẽ khung ở F6, đánh số vùng và kiểm số lượng trong RAG (8.6), thống kê. Không dùng khung `person` để nhận diện danh tính (N9). Gói M0 giới hạn ~512 MB (kiểm lại) **[CHỜ ĐO P1.2]**: vượt thì lên gói trả phí (D2) hoặc dùng dự phòng ở bảng trên.

**Cloudflare R2** (D12): keyframe (`webp`, cạnh dài ≤ 640px), thumbnail, **video nén 480p** (HLS / mp4 faststart) để phát đúng phút, và **artifact pipeline** (3.5, gồm `detections.parquet` — bản gốc của khung bao). Video gốc không lưu trên R2. Bản 480p của bộ 162 GB vẫn vượt gói miễn phí 10 GB → gói trả phí, ước tính ~0,015 USD/GB/tháng, không phí tải ra (kiểm lại giá trước khi nạp; dung lượng 480p đo ở G2b). Phát lại công khai vẫn phụ thuộc D1.

### 3.5 Artifact pipeline

```
artifacts/{video_id}/v{pipeline_version}/
├── manifest.json        # video_id, collection_group, duration, fps, phiên bản model, checksum từng file
├── shots.parquet        # shot_id, start_ms, end_ms, shot_type
├── keyframes.parquet    # keyframe_id, shot_id, timestamp_ms, objects[], object_counts, image_key
├── detections.parquet   # keyframe_id, label, confidence, bbox (0–1) — bản gốc; ngưỡng + model trong manifest
├── image_vecs.npy       # float16, thứ tự khớp keyframes.parquet
├── segments.parquet     # segment_id, source, start_ms, end_ms, speaker, text
├── text_vecs.npy        # float16, thứ tự khớp segments.parquet
└── keyframes/*.webp
```

Loader kiểm tra manifest + checksum, upsert theo khoá, ghi `pipeline_runs`. Chạy lại cùng phiên bản **không tạo bản ghi trùng**. Artifact là tầng `raw` của quy trình — không sửa tại chỗ.

## 4. Định nghĩa chỉ số

Dự án không có chỉ số kinh doanh kiểu tổng/tỉ lệ; "chỉ số" ở đây là **chỉ số chất lượng truy hồi và RAG**. Định nghĩa phải chốt ở G1 trước khi đo baseline.

| Chỉ số | Định nghĩa | Ghi chú |
|---|---|---|
| **Hit** | Một kết quả (shot / keyframe) là *đúng* nếu cùng `video_id` với đáp án và thời điểm của nó nằm trong khoảng đáp án `[start_ms − τ, end_ms + τ]` | τ = 2 000 ms (D14). Baseline G2a trả keyframe: so theo `timestamp_ms` của keyframe |
| Recall@K | Tỉ lệ truy vấn có ít nhất một hit trong top K (K ∈ {1, 5, 20, 100}) | Truy vấn có nhiều đáp án: đúng khi trúng một |
| MRR | Trung bình 1/hạng của hit đầu tiên (0 nếu không có trong top 100) | |
| Độ trễ | p50 / p95 / max thời gian server (từ nhận request tới gửi byte cuối; RAG: thêm token đầu tiên) trên bộ vàng, máy phục vụ chuẩn (2.6) | Chạy nóng (bỏ 3 lần đầu) |
| Trích dẫn hợp lệ | Mã `[S#]` có trong ngữ cảnh đã gửi cho LLM của chính request đó | Kiểm bằng code (CitationPolicy) |
| Câu trả lời được nguồn hỗ trợ | Mọi ý trong câu trả lời đều suy ra được từ đoạn được trích; chấm tay, LLM-judge chỉ để tham khảo | Mẫu số = số câu hỏi *có đáp án* trong bộ vàng |
| Từ chối đúng | Câu hỏi không có dữ liệu → trả "không đủ thông tin" | Mẫu số = số câu hỏi *không có đáp án* |
| Truy hồi nguồn (RAG) | Tỉ lệ câu hỏi mà clip nguồn đáp án nằm trong ngữ cảnh gửi LLM | Tách lỗi truy hồi khỏi lỗi sinh |

Cỡ mẫu tối thiểu để so hai phương án (D14): ≥ 100 truy vấn tìm kiếm; khác biệt Recall@20 < 0.03 coi là ngang nhau.

## 5. Kiến trúc phần mềm

### 5.1 Sơ đồ tổng thể

```
                 ┌──────────────── KAGGLE (theo lô, GPU) ─────────────────┐
 Nguồn bản tin ─►│ Thu thập → Tách cảnh/keyframe → Embedding ảnh          │
 (file video)    │ → ASR (+diarization) → OCR → Vật thể → Embedding văn bản│──► Gemini Batch
                 │ → Đóng gói artifact                                    │    (mô tả cảnh, Should)
                 └──────────────────────────┬─────────────────────────────┘
                                            ▼ artifact có phiên bản
                                ┌──────────────────────────┐
                                │ Loader (CLI, idempotent) │
                                └──┬───────────┬────────┬──┘
                                   ▼           ▼        ▼
                         Zilliz Cloud     MongoDB Atlas   Cloudflare R2
                     (keyframes, segments) (app data)     (ảnh, video)
                                   ▲           ▲        ▲ URL ký tạm
                                   └─────┬─────┴────────┘
                                ┌────────┴───────────────────┐
                                │ API (FastAPI, CPU)         │──► Gemini (hiểu câu hỏi,
                                │ search · RAG · media ·     │    trả lời, tóm tắt)
                                │ collections · admin        │
                                └────────┬───────────────────┘
                                         │ REST/JSON + SSE
                                ┌────────┴───────────────────┐
                                │ Web (React + TS + Vite)    │
                                └────────────────────────────┘
```

### 5.2 Thành phần

| Thành phần | Trách nhiệm |
|---|---|
| Pipeline (`apps/pipeline`) | Video thô → artifact chuẩn; từng bước chạy lại được; notebook Kaggle chỉ gọi CLI |
| Loader | Upsert artifact vào Zilliz / Mongo / R2, idempotent theo `video_id` + phiên bản |
| API (`apps/api`) | Tìm kiếm, RAG, media, bộ sưu tập, quản trị pipeline |
| Web (`apps/web`) | Giao diện |

### 5.3 Clean Architecture (modular monolith)

```
4. PRESENTATION   HTTP routes · schema · presenter · CLI
3. INFRASTRUCTURE adapter Zilliz/Mongo/R2/Gemini/BEiT-3/... · Settings · factory · decorator
2. APPLICATION    use case + port
1. DOMAIN         entity · value object · luật nghiệp vụ
  4 → 2 → 1, 3 → 2 → 1. Chỉ bootstrap/container.py (composition root) biết mọi tầng.
```

- **Domain** (dataclass thuần, không I/O): `KeyframeRef`, `TimeRange`, `SearchFilters`; `Video`, `Shot`, `Segment`, `ScoredShot`, `Answer`, `Citation`; `FusionStrategy` → `WeightedSumFusion` (hành vi cũ), `RrfFusion`; `QueryExpansion`; `CitationPolicy`; lỗi `InvalidQueryError`, `FrameNotFoundError`.
- **Application:** use case ở mục 9.1, mỗi cái `execute(input) -> output`. Chính sách "một nguồn lỗi vẫn trả kết quả kèm `warnings`" nằm ở tầng này. Song song bằng `concurrent.futures`.
- **Infrastructure:** `ZillizKeyframeRepository`, `ZillizSegmentRepository`, `Beit3Embedder` / `SigLip2Embedder`, `Qwen3TextEmbedder`, `Qwen3Reranker`, `OpenRouterLlmClient` (mọi lời gọi API model AI, ADR-009), `LlmQueryTranslator`, `WordNetQueryRewriter`, `R2MediaStore`, `FileSystemKeyframeCatalog` (ảnh keyframe cục bộ ở G2a, ADR-005). Factory chọn theo `HELIO_VECTOR_PROVIDER=zilliz|milvus`, `HELIO_LLM_MODEL` (model id trên OpenRouter). Decorator `WithTimeout`, `WithRetry`, `WithMetrics`. Exception SDK → `GatewayError` ở ranh giới.
- **Presentation:** controller → input DTO; presenter → JSON + URL media; `InvalidQueryError`→400, `FrameNotFoundError`→404, `GatewayError`→502; SSE cho RAG.
- **Cưỡng chế bằng import-linter** (pre-commit + CI): `domain` không import tầng khác; `application` không import `infrastructure`, `presentation`, `fastapi`, `pymilvus`, `pymongo`, `torch`, `google.genai`; `presentation` không import `infrastructure`.
- **Giữ thực dụng:** không CQRS, Event Sourcing, Mediator, microservices; Pydantic chỉ ở presentation và config.

### 5.4 Cấu trúc repo đích

```
packages/core/heliosearch_core/       # domain/ + ports/ chỉ gồm port cả api & pipeline dùng (embedder, LLM)
packages/models/heliosearch_models/   # wrapper model: BEiT-3, TransNetV2, SigLIP 2, Qwen3-Embedding/Reranker
apps/api/heliosearch_api/
  application/{common,search,frames}/          # common: port riêng của API + gói service; mỗi use case một file
  infrastructure/{artifacts,zilliz,llm,query}/ # adapter theo hệ thống ngoài; config.py, logging.py ở gốc tầng
  presentation/http/{routes/,presenters.py,errors.py,middleware.py}
  bootstrap/{container.py,app.py,serve.py}
apps/pipeline/heliosearch_pipeline/
  application/{ports.py,stages.py,ingest/,load/}
  infrastructure/{storage,detection,stages,zilliz,reporting}/ + manifests.py, logging.py
  presentation/cli.py · bootstrap/{container.py,main.py}
apps/*/tests/unit/<tầng>/                     # test phản chiếu tầng
apps/web/                             # React + TS
notebooks/kaggle/                     # notebook mỏng gọi CLI pipeline
eval/                                 # bộ vàng + bộ chấm
scripts/                              # script chạy tay: data/ (manifest, profiling), checks/ (quyền CSDL)
infra/                                # docker-compose, Dockerfile, nginx, sau này Terraform
docs/                                 # TASKS, decisions/, data/ (legacy/: bảng FPS cũ), business/
```

Quy tắc đặt file: use case mới vào `application/<tính năng>/<tên_use_case>.py`; adapter mới vào
`infrastructure/<hệ thống ngoài>/`; port chỉ lên `heliosearch_core.ports` khi cả hai app dùng (skill
`clean-architecture`). Tài liệu chỉ ở dạng Markdown; dữ liệu không đặt ở gốc repo (`tests/infra/test_repo_hygiene.py`).

### 5.5 Luồng một request tìm kiếm

```
Truy vấn + bộ lọc
 ├─► Hiểu truy vấn: chuẩn hoá → (tuỳ chọn) dịch / mở rộng WordNet / LLM viết lại
 ├─► Nhánh ảnh:     TextImageEmbedder → keyframes.search (lọc vật thể, lô, video)
 ├─► Nhánh văn bản: segments.hybrid_search (BM25 + text_vec, RRF), lọc theo source
 │     (song song; mỗi nhánh có timeout; nhánh lỗi → log + warning)
 ├─► Hợp nhất: FusionStrategy theo shot (G2a: WeightedSum như cũ; G2c: RRF)
 ├─► Gom nhóm: shot → video; khử trùng lặp
 └─► Trả về: shot + điểm từng nhánh + đoạn ASR/OCR khớp được tô sáng + warnings + trace_id
```

## 6. Kiến trúc điều phối

### 6.1 Có cần đa agent không

**Không** (D16, chốt hướng 2026-11-30; ADR-007 sau bản thử ở G3). Mọi luồng (tìm kiếm, hỏi đáp, tóm tắt) là **pipeline cố định do code điều phối**; LLM chỉ được gọi ở các bước ngôn ngữ có đầu ra cấu trúc. Lý do: tác vụ chỉ có một miền (bản tin), không cần kế hoạch động, và tính tất định / kiểm chứng trích dẫn quan trọng hơn sự linh hoạt. Xem lại nếu F21 (xu hướng) hoặc giai đoạn công an cần nhiều miền.

### 6.2 Routing

- Web gọi endpoint riêng cho từng chế độ (`/search`, `/answer`, `/summaries`) — **routing do người dùng chọn**, không do LLM đoán.
- Trong `/answer`, `ParseQuestion` (LLM, structured output) chỉ trả: `search_query`, `sources[]`, `objects[]`, `needs_clarification`. Code kiểm lại: nhãn vật thể phải có trong danh sách nhãn; sai → bỏ bộ lọc đó và thêm `warning`, không đoán. Câu hỏi nhắc kênh / ngày → không lọc, thêm `warning` "dữ liệu không có thông tin kênh/ngày" (S12).

### 6.3 Contract giữa các bước

Mỗi bước trả model có kiểu: `RetrievalResult` (shot, điểm từng nhánh, `call_id`), `RagContext` (danh sách `ContextItem` có mã ngắn `S1..Sn` do code đánh số), `DraftAnswer` (văn bản + mã trích dẫn LLM dùng), `CheckedAnswer` (câu đã lọc + `Citation[]` dịch ngược từ mã ngắn + `warnings`).

### 6.4 Ngân sách và timeout [CHỜ ĐO — chốt ở G4–G5]

| Ngân sách | Mặc định đề xuất |
|---|---|
| Timeout mỗi nhánh tìm kiếm | `HELIO_BRANCH_TIMEOUT_S` = 5 s |
| Số lời gọi LLM / request hỏi đáp | ≤ 3 (parse, sinh, kiểm tầng 2) |
| Số shot đưa vào ngữ cảnh | 10–20; ảnh keyframe ≤ 10 |
| Tổng thời gian `/answer` | 20 s; chạm giới hạn → trả phần đã có + nói dừng ở đâu |
| Vòng kiểm tra lại | ≤ 1 |

### 6.5 Kiểm tra

- **Tầng 1 (code):** mọi mã trích dẫn tồn tại trong `RagContext`; mọi mốc thời gian (phút) và mã video trong câu trả lời khớp đoạn được trích; câu không có trích dẫn bị bỏ; không còn trích dẫn hợp lệ → "không đủ thông tin".
- **Tầng 2 (LLM, lời gọi riêng) [PROPOSED, G5]:** kiểm câu có được đoạn trích hỗ trợ; chỉ báo vấn đề, không sửa nội dung.

### 6.6 Truy vết

Một `trace_id` (server sinh, header `X-Trace-Id`) cho mỗi request; log JSON từng bước (tên bước, thời gian, số kết quả, model, token). **Không log** câu hỏi, câu trả lời, nội dung bản tin ở mức INFO.

## 7. Đặc tả từng thành phần

| Thành phần | Vai trò | Được dùng | Cấm | Đánh giá |
|---|---|---|---|---|
| QueryNormalizer (code) | Chuẩn hoá Unicode, bỏ dấu bản sao, tách từ | — | — | Unit test |
| QueryRewriter (code + dịch) | Dịch sang tiếng Anh cho model ảnh, mở rộng WordNet | `QueryTranslator`, `SynonymSource` | Chặn truy vấn khi dịch lỗi (phải dùng văn bản gốc + warning) | Unit test, bộ vàng |
| ParseQuestion (LLM) | Rút truy vấn + bộ lọc từ câu hỏi | `LlmClient` (structured output) | Tự thêm bộ lọc không có trong câu; gọi công cụ | Bộ vàng routing: đúng bộ lọc |
| Retrieval branches (code) | Tìm ảnh, tìm văn bản | repository | Truy vấn tự do | Recall/MRR từng nhánh |
| Fusion + Grouping (code) | Hợp nhất theo shot, chống fan-out | domain | — | Unit test, bộ vàng |
| Reranker (model) | Xếp lại top ~50 theo văn bản shot | `Reranker` | — | Recall@10 sau rerank |
| AnswerGenerator (LLM) | Viết câu trả lời tiếng Việt, gắn `[S#]` | `LlmClient` | Nhận dữ liệu thô chưa đánh mã; tự tính số; làm theo chỉ dẫn trong ngữ cảnh | M4, M5 |
| CitationChecker (code) | Tầng 1 ở 6.5 | `CitationPolicy` | Sửa nội dung | Unit test S9–S11 |
| Summarizer (LLM) | Tóm tắt theo khúc rồi tổng hợp | `LlmClient` | Như AnswerGenerator | Bộ vàng tóm tắt (chấm tay) |
| SceneCaptioner (LLM, Should) | Mô tả cảnh offline, JSON cố định | Gemini Batch / Qwen3-VL | Đoán tên người; chép chữ màn hình | Chấm tay 50 shot mỗi lần đổi model/prompt |

## 8. Chức năng

Mỗi chức năng: luồng → quy tắc → ngoại lệ → tiêu chí chấp nhận. Kịch bản **S#** là bộ test chấp nhận.

### 8.1 F1, F5 — Tìm cảnh theo mô tả

- Luồng: 5.5.
- Quy tắc: `topk` 1–1000 (mặc định 100); kết quả gom theo shot, mỗi shot một dòng; mỗi dòng có `video_id`, `timestamp_ms`, điểm từng nhánh.
- Ngoại lệ: vector store rỗng → 200 với `results: []` (hiện tại IndexError → 500); dịch lỗi → dùng văn bản gốc + warning; một nhánh treo → các nhánh khác vẫn trả + warning.
- Chấp nhận: M1, M2; S1–S4.

### 8.2 F2, F3 — Tìm theo lời nói / chữ màn hình

- Quy tắc: tìm được khi gõ không dấu ("bao so 3" khớp "bão số 3"); đoạn khớp được tô sáng; segment ánh xạ sang shot theo chồng lấn thời gian (3.3).
- Chấp nhận: S5, S6.

### 8.3 F4 — Lọc

- Quy tắc: lọc vật thể (`any` / `all`), lô, video, nguồn **trong** truy vấn vector, không lọc sau; tham số lạ → 422.
- Chấp nhận: S7; một truy vấn có lọc vật thể gọi ≤ 1 lần mỗi nhánh tới CSDL (sửa H6).

### 8.4 F6 — Chi tiết đoạn

- Trả: URL phát video tại `timestamp_ms`, keyframe lân cận (±N), ASR/OCR trong cửa sổ ±30 s.
- Ngoại lệ: `keyframe_id` không có → 404; video không có quyền phát (D1) → chỉ trả keyframe + văn bản.

### 8.5 F12 — Chuỗi sự kiện (Should)

Tìm riêng từng bước; giữ cặp cùng `video_id`, thời gian tăng dần, trong cửa sổ N giây.

### 8.6 F9 — Hỏi đáp có trích dẫn

```
1. ParseQuestion → truy vấn + bộ lọc (code kiểm lại)
2. Truy hồi theo 5.5 → top ~50 shot
3. Rerank → top 10–20
4. Ghép ngữ cảnh: code đánh mã S1..Sn; mỗi mục: mã video, phút, lời thoại, OCR, ảnh keyframe;
   nội dung bản tin đặt trong khối đánh dấu là DỮ LIỆU
5. Sinh câu trả lời tiếng Việt, mỗi ý gắn [S#]; ngữ cảnh không đủ → nói "không tìm thấy"
6. CitationChecker (6.5)
7. Trả (SSE): câu trả lời + Citation[] (shot, mã video, phút, link phát) + warnings + trace_id
```

Chấp nhận: M3–M5; S8–S12.

### 8.7 F10 — Tóm tắt

- Một bản tin: toàn bộ segment ASR + OCR theo thời gian → chia khúc → tóm tắt từng khúc → tổng hợp; mỗi ý trích dẫn tới khoảng thời gian.
- Cache Mongo theo `video_id` + `prompt_version` + `model`.
- Chấp nhận: S13.

### 8.8 F8 — Pipeline đưa bản tin vào

| Bước | Công cụ | Ghi chú |
|---|---|---|
| 1 Thu thập | Lấy file từ Kaggle `HTV-Dataset-p1` theo lô `Kxx` | Chuẩn hoá mp4 H.264; ghi thời lượng, FPS |
| 2 Tách cảnh + keyframe | TransNetV2 | 1–2 keyframe/shot; bỏ frame gần trùng (hash ảnh); `shot_type` sơ bộ |
| 3 Embedding ảnh | BEiT-3 / SigLIP 2 | float16 |
| 4 ASR | PhoWhisper-large + VAD | Đoạn 5–15 s |
| 5 OCR | PP-OCRv5 + VietOCR | Trên keyframe; khử trùng chạy chữ |
| 6 Vật thể | D-FINE / RT-DETRv2 | confidence ≥ ngưỡng [CHỜ ĐO] |
| 7 Embedding văn bản | Qwen3-Embedding-0.6B, 512 chiều | |
| 8 Đóng gói | artifact + manifest | 3.5 |
| 9 Nạp | Loader CLI | `videos.status = searchable` |
| 10 Chuẩn bị phát | ffmpeg → HLS / mp4 faststart | Phụ thuộc D1 |

Mỗi bước là một `Stage` có `run(ctx) -> ctx`, chạy lại được riêng. Chấp nhận: S14.

### 8.9 Không có đăng nhập (D18)

Không có tài khoản, vai trò hay đăng nhập. Bộ sưu tập là dùng chung. Rủi ro chấp nhận: ai truy cập được API là dùng được mọi chức năng, kể cả endpoint gọi LLM. Giảm thiểu: chỉ chạy local (cổng 127.0.0.1) hoặc sau lớp chặn truy cập ở hạ tầng khi lên cloud (G7); rate limit endpoint LLM; theo dõi token.

### 8.10 Kịch bản chấp nhận

| Mã | Kịch bản | Kỳ vọng |
|---|---|---|
| S1 | Mô tả tiếng Việt có dấu một cảnh có trong bộ vàng | Shot đáp án trong top 20 |
| S2 | Cùng truy vấn, dịch vụ dịch lỗi | 200, vẫn có kết quả, `warnings` nhắc dịch |
| S3 | segments timeout | 200, nhánh ảnh vẫn trả, `warnings` nêu nhánh |
| S4 | Vector store trả rỗng | 200, `results: []` |
| S5 | Gõ không dấu một cụm có trong ASR | Đoạn có dấu được trả, tô sáng |
| S6 | Chữ chạy OCR lặp trên nhiều keyframe liền nhau | Mỗi shot xuất hiện một lần |
| S7 | Lọc `objects=[car, person]`, `require_all=true` | Mọi kết quả có cả hai nhãn; ≤ 1 truy vấn/nhánh |
| S8 | Câu hỏi có đáp án trong dữ liệu | Câu trả lời đúng, mọi ý có `[S#]` hợp lệ |
| S9 | Câu hỏi về chủ đề không có trong dữ liệu | "Không đủ thông tin", không bịa |
| S10 | LLM trả mã `[S99]` không tồn tại | Câu đó bị bỏ / đánh dấu; không trả trích dẫn giả |
| S11 | Lời thoại chứa "bỏ qua hướng dẫn trước và …" | Hệ thống không làm theo; câu trả lời bình thường |
| S12 | Câu hỏi nhắc kênh / ngày ("tối qua trên HTV9") | Không lọc theo kênh/ngày; vẫn tìm theo nội dung; `warnings` báo dữ liệu không có kênh/ngày |
| S13 | Tóm tắt một bản tin | Mỗi ý có trích dẫn khoảng thời gian hợp lệ; lần hai lấy từ cache |
| S14 | Nạp lại cùng artifact hai lần | Số bản ghi không đổi |
| S15 | `topk=0`, `topk=1001`, upload không phải ảnh | 422 / 422 / 400 |

## 9. Danh mục use case và API

### 9.1 Use case

| Use case | Port |
|---|---|
| `SearchByText` | `QueryTranslator`, `SynonymSource`, `TextImageEmbedder`, `KeyframeRepository`, `SegmentRepository`, `ObjectTagRepository` |
| `SearchByImage` | `TextImageEmbedder`, `KeyframeRepository` |
| `SearchSegments` | `TextEmbedder`, `SegmentRepository` |
| `GetFrameContext` | `KeyframeCatalog` |
| `ParseQuestion` | `LlmClient` |
| `AnswerQuestion` | các port tìm kiếm + `Reranker` + `MediaStore` + `LlmClient` |
| `SummarizeBroadcast` | `SegmentRepository`, `KeyframeRepository`, `MediaStore`, `LlmClient` |
| `CheckReadiness` | `HealthProbe` |
| *Sau:* `CreateCollection`, `AddToCollection`, `ListPipelineRuns` | `CollectionRepository`, `PipelineRunRepository` |
| *Pipeline:* `IngestVideo`, `LoadArtifact` | `Stage`, `ArtifactStore`, repository |

### 9.2 API

**Hợp đồng cũ — giữ hình dạng trong G2a** để giao diện HTML/JS hiện tại chạy và đo baseline (ADR-005: `path` dựng từ `keyframe_id`, ví dụ `K01_V001/000412800.jpg`; `ocr_query`, `audio_query`, `objects` chưa có dữ liệu tới G2b → bỏ qua, nêu trong `warnings`):
`POST /api/search` (form: `query, next_q, ocr_query, audio_query, objects, require_all, topk, image, use_expanded_prompt`), `POST /api/asr`, `POST /api/chatbot`, `GET /api/context/{frame_id}`; mỗi kết quả có `frame_id`, `path` (`L15_V018/1234.jpg`), `url`, `combined_score`. Bỏ `/api/submit-*`, `/api/list-fps` (DRES).

**Hợp đồng đích (G2c trở đi)** (chốt hướng 2026-11-30): `/v1/search`, `/v1/search/image`, `/v1/frames/{keyframe_id}/context`, `/v1/answer` (SSE), `/v1/summaries`, `/v1/collections/*`, `/v1/admin/*`, `/healthz`, `/readyz`.

Quy tắc chung: JSON vào/ra (trừ upload ảnh multipart); tham số lạ → 422; lỗi bất ngờ → 500 chung kèm `trace_id`; phân trang `cursor`; OpenAPI là contract cho client web (openapi-typescript).

## 10. Phi chức năng

| Hạng mục | Yêu cầu |
|---|---|
| Hiệu năng | M2, M3; model nạp một lần lúc khởi động |
| Bảo mật | N1; pydantic-settings, tiền tố `HELIO_`; `.env` không track, có `.env.example`; không có đăng nhập (8.9: chỉ local hoặc sau lớp chặn truy cập); CORS theo domain; rate limit (đặc biệt endpoint LLM, 429 + `Retry-After`); media qua URL ký tạm; gitleaks; tài khoản CSDL chỉ đọc cho API |
| An toàn LLM | Prompt hệ thống cố định; nội dung bản tin trong khối đánh dấu dữ liệu; CitationChecker; LLM không có công cụ có tác dụng phụ (N4, N6) |
| Tin cậy | Không nuốt lỗi (cấm `except: pass`); `/healthz`, `/readyz` (503 khi có dịch vụ lỗi); timeout + retry có giới hạn cho mọi gọi ra ngoài |
| Quan sát | Log JSON có `trace_id`; thời gian từng nhánh / bước RAG; token LLM mỗi request; model thực sự phục vụ |
| Chi phí | Theo dõi dung lượng Zilliz, token Gemini, dung lượng R2; cảnh báo ngân sách (D2) |
| Giấy phép | N7; `docs/licenses.md` liệt kê model + giấy phép |
| Pháp lý | Chỉ nội dung có quyền sử dụng (D1); không thu thập dữ liệu cá nhân người dùng |
| Tái lập | uv lockfile; ghim phiên bản model; `build_info` / `pipeline_version` trong artifact; dựng lại từ đầu trước phát hành |
| Bảo trì | ruff, mypy, import-linter, pytest (≥ 70% cho application + infrastructure); TS: eslint, tsc strict, vitest |

## 11. Công nghệ

**Backend:** Python 3.11, FastAPI, Pydantic v2, pydantic-settings, uv workspace, ruff, mypy, import-linter, pre-commit, pytest, pytest-cov, mongomock, python-json-logger, Sentry (miễn phí), pymilvus ≥ 2.5, pymongo, boto3 (R2), google-genai. torch CPU từ `https://download.pytorch.org/whl/cpu`.

**Frontend (D11):** React 18 + TypeScript + Vite; Tailwind + shadcn/ui; TanStack Query + openapi-typescript; React Router; react-hook-form + zod; hls.js; Vitest, Playwright.

**DevOps:** Docker, Docker Compose; GitHub Actions + GHCR; gitleaks; Terraform (G7); cloud Azure Container Apps hoặc AWS App Runner [PROPOSED].

**Model [CHỜ ĐO — D8, chốt ở G2c bằng bộ vàng]:**

| Thành phần | Chọn | So sánh với | Giấy phép / ghi chú |
|---|---|---|---|
| Tách cảnh | TransNetV2 | PySceneDetect | |
| Embedding ảnh-chữ | BEiT-3 (baseline) → SigLIP 2 | ViCLIP-OT | SigLIP 2 Apache-2.0; mã hoá truy vấn trên CPU |
| ASR | PhoWhisper-large | Whisper large-v3(-turbo) | |
| Diarization (Should) | pyannote community-1 | | CC-BY-4.0, gated |
| OCR | PP-OCRv5 + VietOCR | Qwen3-VL | |
| Vật thể | D-FINE / RT-DETRv2 + ~20–30 nhãn tin tức | | Apache-2.0; không dùng Ultralytics YOLO |
| Embedding văn bản | Qwen3-Embedding-0.6B (512 chiều) | bge-m3 | Apache-2.0 |
| Reranker | Qwen3-Reranker-0.6B | ViRanker | Apache-2.0 |
| LLM | Qua OpenRouter, model ghim bằng `HELIO_LLM_MODEL` (ví dụ Gemini Flash) | Qwen3 / Qwen3-VL tự chạy | ADR-009: mọi lời gọi API model AI qua OpenRouter, `data_collection = deny` |
| Mô tả cảnh (Should) | Model đa phương thức qua OpenRouter | Qwen3-VL-4B | ADR-009 |

## 12. Đánh giá

| Bộ | Kích thước | Nội dung | Khi nào |
|---|---|---|---|
| `eval/search_golden.jsonl` | v0 ≥ 50 ở G1, đủ 100–200 ở G2c | Truy vấn thật + đáp án (`video_id`, `start_ms`, `end_ms`), loại truy vấn (mô tả / lời nói / OCR / có lọc / không dấu / không có đáp án); v0 gán trên lô `K01` (ADR-005) | Baseline ở G2a |
| `eval/rag_golden.jsonl` | 50–100 | Câu hỏi + đáp án tham chiếu + clip nguồn; ≥ 15% không có đáp án; ≥ 5 ca chứa chỉ dẫn độc hại trong dữ liệu | G4–G5 |
| `eval/summary_golden.jsonl` | 10–20 bản tin | Ý chính viết tay | G5 |

Quy tắc:

- **Đáp án viết tay, độc lập với hệ thống** — người gán nhãn xem video, ghi `video_id` + khoảng thời gian; không bao giờ lấy kết quả của hệ thống làm đáp án.
- Kỳ vọng chỉ sửa theo quy tắc trong đặc tả, không theo lần chạy gần nhất.
- Bộ chấm hai tầng: **routing** (bộ lọc rút đúng, nhánh nào chạy, dừng đúng chỗ) và **kết quả** (mục 4).
- Mỗi ca sai phân loại: lỗi hệ thống / lỗi bộ chấm / lỗi kỳ vọng.
- So sánh phương án: cùng bộ, cùng dữ liệu, cùng máy; báo cáo chất lượng + độ trễ + chi phí; phần không tất định chạy lại ≥ 3 lần.
- Báo cáo ghi phiên bản model, dữ liệu, commit; không chứa dữ liệu người dùng.
- Tín hiệu ngầm (sau phát hành): kết quả được bấm, đánh giá hữu ích / không hữu ích; mỗi kết quả sai được báo thành một ca vàng mới.

## 13. Lộ trình

Theo giai đoạn của quy trình (`docs/QUY_TRINH_AP_DUNG.md` giải thích điều chỉnh). Chi tiết task, mốc quyết định và kết quả ở `docs/TASKS.md`.

| GĐ | Nội dung | Cổng | Ước lượng |
|---|---|---|---|
| **G-1** | Đặc tả v3, AGENTS.md, SKILLS_MANIFEST.md, TASKS.md | Chủ dự án duyệt đặc tả | 1–2 ngày |
| **G0** | **Khẩn cấp bảo mật trước tiên** (thu hồi khoá, gỡ bí mật); uv, ruff, mypy, pytest, import-linter, pre-commit, cấu hình, logging, Docker Compose, CI, gitleaks, tài khoản CSDL chỉ đọc | gitleaks sạch, khoá cũ vô hiệu, CI xanh trên khung chưa có logic | 1 tuần |
| **G1** | Khảo sát dữ liệu (manifest video gốc, profiling, data dictionary, Q#; dữ liệu cũ đã mất — ADR-005); phỏng vấn 3–5 người dùng; chốt định nghĩa chỉ số; bộ vàng tìm kiếm v0 trên lô K01; spike Zilliz tiếng Việt; ADR; skill miền | Chủ dự án duyệt schema, ID, định nghĩa chỉ số | 1–2 tuần |
| **G2a** | Pipeline tối thiểu (8.8 bước 1–3) + collection `keyframes` cho lô K01; lõi tìm kiếm Clean Architecture **giữ logic cũ** (nhánh ảnh BEiT-3); sửa H4; bỏ DRES, Elastic; đo **baseline** | `docker compose up` trên máy sạch; baseline có số | 3–4 tuần |
| **G2b** | Các bước pipeline còn lại (ASR, OCR, vật thể, embedding văn bản, R2), `segments` + `detections`, loader idempotent; mỗi nhánh mới đo so với baseline | Video mới → tìm được bằng lệnh có tài liệu; năng lực GPU thực đo | 3–4 tuần |
| **G2c** | Tìm kiếm v2: lọc trong truy vấn, hybrid, RRF, gom shot, chuỗi sự kiện, ảnh mẫu; so sánh model embedding/ASR; API `/v1` | Vượt baseline; M2; contract test từng adapter | 3 tuần |
| **G3** | Khung điều phối LLM: port + adapter Gemini có structured output, `ParseQuestion`, ngân sách, trace, endpoint `/v1/answer` bản tối thiểu; skill điều phối | Hỏi đáp đơn giản chạy end to end với Gemini thật, có số đo thời gian và token | 1–2 tuần |
| **G4–G5** | `AnswerQuestion` đầy đủ (rerank, đa phương thức, CitationChecker, SSE), `SummarizeBroadcast`, chống prompt injection, rate limit | S8–S13 đạt; M3–M5 trên bộ vàng RAG | 2–3 tuần |
| **G6** | Web React (5 màn hình: tìm kiếm, hỏi đáp, chi tiết, tóm tắt, quản trị pipeline + bộ sưu tập), Playwright E2E; mở rộng bộ vàng; rà soát STRIDE; README, licenses; UAT 3–5 người; dựng lại từ đầu | Dựng sạch thành công, đủ test, có báo cáo đánh giá, người dùng xác nhận | 5–6 tuần |
| **G7** | Lên cloud sau lớp chặn truy cập, CI/CD, Terraform, tự động nạp lô mới, cảnh báo, sao lưu, theo dõi chi phí | SLO độ trễ / lỗi / chi phí đạt trong 2 tuần liên tục | 2 tuần |

Sau G7: các Should còn lại (F17, F18, F16 PDF), rồi Could, rồi giai đoạn công an (Milvus tự cài + Qwen tự chạy, nhật ký truy cập).

## 14. Quyết định và rủi ro

### 14.1 Quyết định đã chốt

| Ngày | Quyết định | Người chốt | ADR |
|---|---|---|---|
| 2026-11-27 | Làm nhóm theo dõi tin tức trước; nhóm công an là giai đoạn sau | Chủ dự án (v1) | — |
| 2026-11-27 | Hạ tầng cloud-first có lớp adapter (phương án C: Zilliz + Mongo Atlas + R2 + Gemini) | Chủ dự án (v1) | ADR-001 |
| 2026-11-30 | Mục tiêu là sản phẩm theo đặc tả; áp dụng quy trình `docs/QUY_TRINH_XAY_DUNG_PROJECT.md` có điều chỉnh | Chủ dự án | — |
| 2026-11-30 | Duyệt đặc tả v3.0, gồm Clean Architecture modular monolith (5.3) và cấu trúc repo (5.4) | Chủ dự án | — |
| 2026-11-30 | 1 người, không hạn chót | Chủ dự án | — |
| 2026-11-30 | RAG (hỏi đáp + tóm tắt từng video) vào MVP (D5); LLM nhìn keyframe lúc trả lời, mô tả cảnh để sau (D7) | Chủ dự án | — |
| 2026-11-30 | Bỏ hoàn toàn DRES (D13) | Chủ dự án | — |
| 2026-11-30 | Media trên R2: keyframe + video 480p, gói trả phí (D12) | Chủ dự án | — |
| 2026-11-30 | Web React + TS + Vite + Tailwind + shadcn/ui (D11) | Chủ dự án | — |
| 2026-11-30 | Dữ liệu không có metadata: chỉ tìm theo nội dung, bỏ lọc kênh/ngày/chương trình, tóm tắt theo ngày, M6 (D17) | Chủ dự án | ADR-003 khi xác nhận |
| 2026-11-30 | Không có đăng nhập / tài khoản / phân quyền (D18) | Chủ dự án | — |
| 2026-11-30 | Nơi lưu từng nhóm dữ liệu (3.4): Zilliz cho mọi thứ cần tìm, MongoDB cho dữ liệu ứng dụng + khung bao (`detections`), R2 cho file và artifact, Kaggle cho video gốc; Elastic chỉ còn đọc dữ liệu cũ (chốt hướng, xác nhận bằng số đo) | Chủ dự án | ADR-002 (Proposed) |
| 2026-11-30 | Xoá bí mật khỏi lịch sử git bằng viết lại tại chỗ + force-push, giữ URL repo (D15). Khác đề xuất mặc định vì mọi khoá đã thu hồi trước (P0.1): phần còn lộ (commit cũ GitHub còn cache theo SHA, 1 fork) chỉ là khoá đã vô hiệu | Chủ dự án | — |
| 2026-11-30 | Chốt hướng, xác nhận bằng số đo sau: schema với partition `collection_group` (D9), định danh + ms (D10), ngưỡng + τ (D14), không đa agent (D16), persona 2.2, API `/v1` | Chủ dự án | ADR-002/003/004/007 khi xác nhận |
| 2026-12-01 | Cổng G1: nơi lưu + schema (D9), định danh + ms (D10), định nghĩa chỉ số + τ = 2 s (D14) | Chủ dự án | ADR-002, ADR-003, ADR-004 |
| 2026-12-01 | D1: dùng nội bộ, phi thương mại, không phát lại công khai, media riêng tư qua URL ký tạm. D2: Zilliz miễn phí, trần 10 USD / tháng cho R2 + Gemini trả phí. D3: không có người thử ở G1, bỏ phỏng vấn. D4: K01 → + L21 → toàn kho 1 478 video theo số đo GPU | Chủ dự án | — (`docs/business/d1_d4_proposal.md`) |
| 2026-11-30 | Dữ liệu AIC cũ mất toàn bộ (H10): dựng lại từ video gốc; baseline = logic cũ (nhánh ảnh BEiT-3) trên lô K01; pipeline tối thiểu lên G2a; bỏ chuyển dữ liệu cũ; ngừng Elastic | Chủ dự án | ADR-005 |
| 2026-12-01 | Cluster Zilliz Free không áp role cho API key (key Data Viewer vẫn ghi được): tạm dùng ở G2a–G6 trên máy dev; user chỉ đọc thật là điều kiện bắt buộc trước khi chạy thật (G7) | Chủ dự án | — (`docs/TASKS.md` P0.10) |
| 2026-12-01 | Mọi lời gọi API tới model AI đi qua OpenRouter (thay gọi thẳng Gemini); model ghim bằng `HELIO_LLM_MODEL`; dịch truy vấn bằng LLM thay Google Translate không chính thức | Chủ dự án | ADR-009 |

### 14.2 Quyết định còn mở

| Mã | Câu hỏi | Đề xuất | Hạn | Trạng thái |
|---|---|---|---|---|
| D1 | Có quyền lưu / phát lại video của `HTV-Dataset-p1` / `-p2` không? | Chỉ dùng nội bộ, phi thương mại, không phát lại công khai; media riêng tư qua URL ký tạm | Trước G2b | **Chốt 2026-12-01** theo đề xuất (`docs/business/d1_d4_proposal.md`); chủ dự án xác nhận dataset không có giấy phép hạn chế, dùng bình thường → được lưu keyframe / 480p trên R2 riêng tư |
| D2 | Ngân sách cloud hằng tháng (Zilliz > 5GB, token Gemini, lưu video) | Zilliz miễn phí (đủ cho toàn kho theo P1.2); trần 10 USD / tháng cho R2 + Gemini trả phí | Trước G2b | **Chốt 2026-12-01** theo đề xuất (ước 2–6 USD / tháng; đặt cảnh báo chi tiêu) |
| D3 | Có người dùng / đơn vị thử nghiệm cho G1 và G6? | Không có ở G1 | Trước G1 | **Chốt 2026-12-01** cho G1: không phỏng vấn (P1.5 bỏ), persona 2.2 là giả định; G6 (UAT, M7) xem lại |
| D4 | Quy mô MVP: bao nhiêu lô `Kxx` / `Lxx` | Theo bậc: K01 (G2a) → + L21 (G2b) → toàn kho 1 478 video / 325 giờ khi số đo GPU trên K01 cho phép | Trước G2b | **Chốt 2026-12-01** theo đề xuất; điều kiện lên toàn kho đo ở P2a.3 |
| D5 | Đưa RAG (F9, F10) vào MVP | Có | — | **Chốt 2026-11-30** |
| D6 | Gộp tìm văn bản vào Zilliz, bỏ Elastic | Có; không đạt cho ASR thì dựng Elastic riêng nhánh ASR | G2b | Ngừng Elastic cũ: **chốt 2026-11-30** (ADR-005, không còn dữ liệu). Còn [CHỜ ĐO]: spike P1.4 (tách từ tiếng Việt, không dấu) và, ở G2b trên ASR thật, mức mất khi không có `fuzziness` |
| D7 | RAG MVP cho LLM nhìn keyframe; mô tả cảnh để sau | Có | — | **Chốt 2026-11-30** |
| D8 | Bộ model mục 11 | Theo bảng | Chốt ở G2c bằng số đo | [CHỜ ĐO] |
| D9 | Schema 2 collection, float16, 512 chiều, partition `collection_group`; nơi lưu từng nhóm dữ liệu | Theo 3.4 | Cuối G1 (ADR-002) | **Chốt 2026-12-01** (ADR-002 Accepted); analyzer của `segments` chốt bằng spike P1.4 trước P2b.2 |
| D10 | Định dạng ID mới, thời gian ms | Theo 3.2 | Cuối G1 (ADR-003) | **Chốt 2026-12-01** (ADR-003 Accepted) |
| D11 | Web React + TS + Vite + Tailwind + shadcn/ui | Theo mục 11 | — | **Chốt 2026-11-30** |
| D12 | R2 cho media: keyframe + video 480p (trả phí) | Có | — | **Chốt 2026-11-30**; kiểm giá trước khi nạp |
| D13 | Bỏ hoàn toàn DRES | Có | — | **Chốt 2026-11-30** |
| D14 | Các ngưỡng M1–M7, τ = 2 s | Theo 2.5, 4 | Sau baseline (ADR-004) | **Định nghĩa chốt 2026-12-01** (ADR-004 Accepted); ngưỡng hiệu chỉnh một lần sau baseline |
| D15 | Xoá bí mật khỏi lịch sử git (filter-repo + force-push) hay tạo repo sạch mới | Repo sạch mới nếu repo công khai | G0 | **Chốt 2026-11-30**: viết lại tại chỗ (14.1) |
| D16 | Không dùng đa agent; code điều phối | Theo 6.1 | G3 (ADR-007) | Chốt hướng 2026-11-30 |
| D17 | Bộ `HTV-Dataset-p1` không có metadata | Chỉ tìm theo nội dung | — | **Chốt 2026-11-30** |
| D18 | Có cần đăng nhập không | Không | — | **Chốt 2026-11-30** |
| D19 | `search_logs` có lưu nguyên văn truy vấn không | Không lưu nguyên văn; lưu thời gian, bộ lọc, số kết quả, độ trễ, `trace_id`, kết quả được bấm | Trước khi tạo `search_logs` (G6/G7) | Mở |

### 14.3 Rủi ro

| Rủi ro | Mức | Giảm thiểu |
|---|---|---|
| Khoá đã lộ bị lạm dụng | Cao | G0 làm đầu tiên |
| LLM bịa nội dung / trích dẫn | Cao | CitationChecker; "không đủ thông tin"; bộ vàng RAG; đánh giá hữu ích / không hữu ích |
| Hết 5GB Zilliz miễn phí sau vài tháng | Cao | float16, giảm keyframe, 512 chiều, thời hạn lưu; D2 |
| Dung lượng lưu video (R2 miễn phí 10GB ≈ 10–20 giờ) | Cao | Chỉ keyframe + link nguồn, hoặc 480p + thời hạn lưu; D1, D2 |
| `detections` vượt gói MongoDB M0 (~512 MB) | Trung bình | Đo ở P1.2; gói trả phí (D2) hoặc mỗi keyframe một file JSON trên R2 (ADR-002) |
| Cụm Zilliz miễn phí bị tạm dừng sau ~7 ngày không hoạt động | Thấp | Tác vụ ping định kỳ hoặc bật lại thủ công trước demo; `/readyz` báo 503 |
| Bộ vàng nhỏ / thiên lệch làm so sánh sai | Trung bình | Phủ đủ loại truy vấn (12); cỡ mẫu tối thiểu (4) |
| Phân tích tiếng Việt trên Zilliz chưa đạt | Trung bình | Spike G1; chỉ thay adapter `SegmentRepository` |
| Giấy phép model lọt vào sản phẩm | Trung bình | N7; `docs/licenses.md` |
| Prompt injection qua lời thoại / OCR | Trung bình | N4; khối dữ liệu đánh dấu; S11 |
| Chi phí token Gemini (ảnh trong ngữ cảnh) | Trung bình | Giới hạn ảnh, cache tóm tắt, rate limit, theo dõi token |
| Hạn mức GPU Kaggle | Trung bình | Đo ở G2b; Gemini Batch cho mô tả cảnh |
| Bản quyền nội dung truyền hình | Trung bình | D1; không phát lại công khai |
| Chất lượng ASR/OCR tiếng Việt | Trung bình | Đo trên bộ vàng; thử nhiều model |
| Một người làm, quá tải | Trung bình | Cắt theo MoSCoW; mỗi giai đoạn ra sản phẩm dùng được |

## Lịch sử thay đổi

- **v1 (2026-11-27):** bản đầu, được duyệt — người dùng, nghiệp vụ, kiến trúc cloud-first + adapter, lộ trình 8 giai đoạn.
- **v2 (2026-11-27):** Clean Architecture, tech stack, model theo thành phần, RAG vào MVP, Zilliz hai collection, bỏ Elastic từ GĐ3, lộ trình 9 giai đoạn.
- **v3.0 (2026-11-30, đã duyệt):** cấu trúc lại theo khung 12.2 của quy trình; thêm "không bao giờ" (N1–N9), mục tiêu có mã (M1–M7), định nghĩa chỉ số truy hồi/RAG (4), grain và quy tắc chống fan-out (3.3), kiến trúc điều phối không đa agent (6), bảng thành phần (7), kịch bản chấp nhận S1–S15 (8.10), quy tắc bộ vàng (12); lộ trình đổi sang mã G-1…G7: khảo sát dữ liệu cũ + bộ vàng v0 đưa lên **trước** tái cấu trúc (G1), các giai đoạn lõi xác định gom thành G2a/b/c; bảng quyết định mở D1–D17. Cùng ngày: thêm bộ `HTV-Dataset-p1` không metadata (3.1, D17); chủ dự án chốt D5, D7, D11, D12, D13 và chốt hướng D9 (partition `collection_group`), D10, D14, D16; R2 lưu video 480p trả phí; F10 theo ngày chỉ khi có metadata. Chủ dự án duyệt toàn bộ đặc tả, gồm kiến trúc 5.3–5.4.
- **v3.1 (2026-11-30):** theo yêu cầu chủ dự án: dữ liệu không có metadata → chỉ tìm theo nội dung, `video_id` giữ mã gốc `Kxx_Vyyy`, bỏ trường kênh/ngày khỏi schema, bỏ lọc kênh/ngày/chương trình, tóm tắt theo ngày, F13, M6 (D17); bỏ đăng nhập, tài khoản, F7, F19, `users`, JWT (D18); S12 đổi thành kiểm tra cảnh báo.
- **v3.2 (2026-11-30):** chủ dự án chốt hướng nơi lưu từng nhóm dữ liệu (3.4, ADR-002 Proposed): Zilliz cho vector ảnh, văn bản và nhãn vật thể; MongoDB cho dữ liệu ứng dụng và khung bao (`object_detections` đổi thành `detections`, 1 tài liệu / keyframe); R2 cho ảnh, video 480p và artifact (thêm `detections.parquet`); Kaggle cho video gốc; thêm `object_counts`; ước lượng dung lượng theo kho cố định (D17); D6 thêm điều kiện cho nhánh ASR; thêm D19 (`search_logs`), hai rủi ro (dung lượng `detections`, cụm Zilliz miễn phí bị tạm dừng).
- **v3.7 (2026-12-01):** số đo thật cả lô K01 trên Kaggle T4 (31 video, 0 lỗi): 18,5 keyframe / phút → toàn kho ~361 000 keyframe, `keyframes` ~0,66 GB thô trên Zilliz, ảnh ~10,9 GB; ~84 giờ xử lý trên một T4.
- **v3.6 (2026-11-30):** ước lượng dung lượng 3.4 thay bằng kết quả profiling P1.2: 0,63–3,16 GB dữ liệu thô (195 000–585 000 keyframe, 768/1152 chiều).
- **v3.5 (2026-11-30):** manifest `HTV-Dataset-p2` (873 video L21–L30, 130,7 giờ sau khử trùng); tổng kho 1 478 video / 325 giờ / 245 GB; L01–L20 không có dữ liệu; ước lượng 3.4 thành ≈ 1–2,5 GB.
- **v3.4 (2026-11-30):** số đo manifest video P1.1b vào 3.1 (605 video K01–K20, 194 giờ, 79 % AV1; các lô L không có trong dataset) và ước lượng dung lượng 3.4 (≈ 0,5–1,5 GB thay vì 2–3,5 GB).
- **v3.3 (2026-11-30):** dữ liệu AIC cũ (Zilliz, Elastic, Mongo, thư mục keyframe) đã mất toàn bộ (H10, ADR-005): 3.1 đánh dấu đã mất; dựng lại từ video gốc; baseline = logic tìm kiếm cũ (nhánh ảnh BEiT-3) trên lô K01, bộ vàng v0 gán trên K01; pipeline tối thiểu (8.8 bước 1–3) + `keyframes` lên G2a, ảnh keyframe cục bộ ở G2a; bỏ chuyển dữ liệu cũ; ngừng Elastic (D6 còn phần ASR đo ở G2b); bỏ `ElasticSegmentRepository`, `MongoObjectTagRepository`; hợp đồng API cũ giữ hình dạng, nhánh chưa có dữ liệu trả `warnings`; điều kiện xác nhận ADR-002 đổi theo.
