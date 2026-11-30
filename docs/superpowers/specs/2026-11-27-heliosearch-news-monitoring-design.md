# HELIOSEARCH — Thiết kế sản phẩm: Hệ thống truy vấn & hỏi đáp bản tin truyền hình

- Ngày: 2026-11-27 · Phiên bản: **v2**
- Trạng thái: v1 đã duyệt; v2 bổ sung Clean Architecture, tech stack, tính năng RAG, mô hình cho từng thành phần, lựa chọn CSDL vector (xem *Lịch sử thay đổi* cuối tài liệu).
- Phạm vi: Giai đoạn 1 của sản phẩm (nhóm người dùng *theo dõi tin tức*). Nhóm cảnh sát giao thông và điều tra hình sự là các giai đoạn sau, chỉ được *chuẩn bị đường* trong thiết kế này.

> Quy ước: mục nào ghi **[Đề xuất]** là lựa chọn của Claude, chưa được chủ dự án xác nhận riêng — hãy kiểm tra kỹ các mục này khi đọc (tổng hợp ở mục 16).

---

## 1. Bối cảnh và lý do

HELIOSEARCH hiện là bản demo cho cuộc thi AIC2025: tìm keyframe trong kho bản tin truyền hình Việt Nam bằng mô tả văn bản / ảnh (BEiT-3 + Milvus), kết hợp OCR, ASR (Elasticsearch), lọc vật thể (MongoDB), chatbot viết lại truy vấn (Gemini) và nộp kết quả lên DRES.

Chủ dự án muốn đưa nó thành **sản phẩm dùng thực tế**. Đối tượng dài hạn gồm: người theo dõi bản tin truyền hình hằng ngày, cảnh sát giao thông, cơ quan điều tra. Quyết định: **làm nhóm theo dõi tin tức trước** — vì dữ liệu sẵn có chính là bản tin, các năng lực hiện có (tìm theo mô tả, OCR, ASR) khớp nhất, và rào cản pháp lý thấp nhất.

Sản phẩm đi từ **tìm kiếm** (trả về cảnh) lên **RAG** (trả lời câu hỏi và tóm tắt, có trích dẫn kênh – ngày – phút), theo khung chung của các hệ thống Video RAG gần đây: chia video thành đơn vị cảnh, đánh chỉ mục đa phương thức (hình + chữ), truy hồi rồi để LLM tổng hợp ([VideoRAG – HKU](https://arxiv.org/abs/2502.01549), [VideoRAG – KAIST](https://arxiv.org/html/2501.05874v1), [SceneRAG](https://arxiv.org/pdf/2506.07600v1)).

### Hiện trạng kỹ thuật (đã đọc toàn bộ repo)

| Vấn đề | Ảnh hưởng |
|---|---|
| Khoá API / mật khẩu (Gemini, Zilliz, 2 khoá Elastic, MongoDB, DRES session) viết cứng trong code, `.env` bị commit, repo công khai | **Khẩn cấp** — phải thu hồi khoá |
| Đường dẫn máy cụ thể (`/home/ir/...`, `D:\AIC2025\...`) rải rác | Không chạy được ở máy khác |
| Lọc vật thể không hoạt động (`collection_mongo` chưa định nghĩa, lỗi bị `except: pass` nuốt) | Tính năng chết âm thầm |
| "Next queries" bị bỏ qua ở bản CPU | Tính năng chết âm thầm |
| Cộng điểm thô giữa BEiT-3 (cosine 0–1) và Elastic (BM25 không giới hạn) | Xếp hạng sai lệch |
| Lọc vật thể = 1–2 truy vấn MongoDB cho *mỗi* kết quả | Chậm (500 kết quả → ~1000 truy vấn) |
| Không có test, CI, Docker, logging có cấu trúc; nhiều file trùng lặp (`main_clip.py`, `milvus_beit3v2.py`, giao diện cũ ở gốc, `fe.zip`, `nltk_data` 75MB, `__pycache__`) | Khó bảo trì |
| Khâu xử lý dữ liệu (tách keyframe, embedding, OCR, ASR, nhận diện vật thể) **không nằm trong repo** | Không thể đưa video mới vào |
| Định danh `Lxx_Vxxx` + quy đổi frame→thời gian qua bảng FPS | Gắn với cuộc thi, không mang nghĩa nghiệp vụ |

## 2. Người dùng và nghiệp vụ

### 2.1 Chân dung người dùng [Đề xuất — cần kiểm chứng bằng phỏng vấn ở Giai đoạn 1]

| Persona | Công việc | Câu hỏi điển hình |
|---|---|---|
| **Phóng viên / biên tập viên** | Tìm tư liệu hình ảnh, kiểm chứng ai đã nói gì | "Đoạn Bộ trưởng X phát biểu về giá điện, phát lúc nào, kênh nào?" |
| **Chuyên viên theo dõi truyền thông** (PR doanh nghiệp, ban tuyên giáo, đơn vị media monitoring) | Theo dõi mức độ xuất hiện của thương hiệu / chủ đề | "Tuần này có bao nhiêu bản tin nhắc tới 'bão số 3'? Ở những kênh nào?" |
| **Nhà nghiên cứu / sinh viên báo chí** | Phân tích nội dung theo thời gian | "Tất cả cảnh lũ lụt trên VTV1 trong tháng 9" |
| **Quản trị viên hệ thống** | Thêm kênh, theo dõi pipeline, quản lý tài khoản | "Bản tin hôm qua đã được xử lý chưa? Lỗi ở bước nào?" |

### 2.2 Ca sử dụng (ưu tiên MoSCoW)

**Must (MVP)**
1. Tìm cảnh theo **mô tả bằng tiếng Việt hoặc tiếng Anh** ("lính cứu hoả dập lửa ban đêm").
2. Tìm theo **lời nói** trong bản tin (ASR), chấp nhận gõ không dấu.
3. Tìm theo **chữ hiện trên màn hình** (OCR: tít, chạy chữ, biển hiệu).
4. **Lọc** theo kênh, khoảng ngày phát, chương trình, vật thể có trong cảnh.
5. Kết quả hiển thị **kênh – ngày – giờ phát – thời điểm trong video**, gom theo shot.
6. Bấm kết quả → **phát video đúng thời điểm**, xem lời thoại và chữ OCR quanh đó, xem các keyframe lân cận.
7. **Đăng nhập**, phân quyền cơ bản (admin / editor / viewer).
8. **Đưa bản tin mới vào hệ thống** theo lô qua pipeline Kaggle, có trạng thái xử lý.
9. **Hỏi đáp có trích dẫn (RAG)** [Đề xuất]: "Tuần này VTV1 nói gì về giá điện?" → câu trả lời tiếng Việt + danh sách clip nguồn (kênh – ngày – phút). LLM đọc lời thoại, chữ OCR và **nhìn trực tiếp keyframe** của các cảnh được truy hồi.
10. **Tóm tắt bản tin** [Đề xuất]: tóm tắt một bản tin; tóm tắt các bản tin trong ngày theo kênh — mỗi ý có trích dẫn.

**Should**
11. Tìm bằng **ảnh mẫu**.
12. **Truy vấn chuỗi sự kiện**: "cảnh A rồi cảnh B trong vòng N giây".
13. **Hiểu câu hỏi tự nhiên**: LLM rút bộ lọc từ câu ("tối qua trên HTV9" → `channel=htv9, date=D-1`).
14. **Hỏi đáp nhiều lượt** (hỏi tiếp trong cùng ngữ cảnh).
15. **Bộ sưu tập**: lưu kết quả, ghi chú, chia sẻ trong nhóm.
16. **Xuất clip** và xuất danh sách kết quả / câu trả lời kèm trích dẫn (CSV, PDF).
17. **Ai nói gì**: tách người nói (diarization), lọc theo người nói.
18. **Mô tả cảnh** (scene caption) sinh sẵn cho mỗi shot — hiển thị dưới kết quả và làm thêm một kênh tìm kiếm văn bản (mục 8.3).
19. Lịch sử tìm kiếm / hỏi đáp cá nhân.

**Could**
20. Cảnh báo theo từ khoá / chủ đề (saved search + thông báo khi có bản tin mới khớp; cảnh báo khi số lần nhắc tăng đột biến).
21. Thực thể & xu hướng: trích người / tổ chức / địa danh, biểu đồ số lần nhắc theo ngày / kênh.
22. Gom các bản tin cùng sự kiện giữa các kênh; phát hiện đoạn phát lại.
23. Nhận diện vật thể theo **mô tả tự do** (open-vocabulary) cho các nhãn ngoài COCO.
24. Tìm bằng **đoạn video mẫu** / **đoạn âm thanh mẫu**.

**Won't (giai đoạn này)**
- Xử lý luồng trực tiếp (live stream) thời gian thực.
- Nhận diện khuôn mặt, logo, biển số (vướng giấy phép model và thuộc giai đoạn công an).
- Ứng dụng di động; thanh toán / multi-tenant SaaS.

### 2.3 Đầu vào hệ thống nhận

**Lúc truy vấn**

| Đầu vào | Ví dụ | Xử lý bởi | Ưu tiên |
|---|---|---|---|
| Văn bản mô tả cảnh (Việt/Anh, có/không dấu) | "lính cứu hoả dập lửa ban đêm" | Embedding ảnh-chữ | Must |
| Từ khoá lời nói / chữ màn hình | "bão số 3" | BM25 + vector văn bản trên `segments` | Must |
| Câu hỏi tự nhiên | "Bộ Y tế nói gì về sốt xuất huyết tuần này?" | Hiểu câu hỏi → truy hồi hybrid → LLM | Must |
| Bộ lọc có cấu trúc | kênh, ngày, chương trình, vật thể | Lọc vô hướng trong Zilliz | Must |
| Ảnh mẫu | ảnh chụp hiện trường | Embedding ảnh | Should |
| Chuỗi sự kiện / hội thoại nhiều lượt | "cảnh A rồi B", "còn kênh khác thì sao?" | Use case temporal / lịch sử hội thoại | Should |
| Đoạn video mẫu, đoạn âm thanh mẫu | clip 10 giây; giọng một người | Embedding nhiều frame / embedding giọng | Could |

**Lúc đưa dữ liệu vào:** file video + metadata (kênh, chương trình, giờ phát); URL nếu nguồn cho phép (Câu hỏi mở #1). Luồng trực tiếp để giai đoạn sau.

## 3. Mục tiêu, không phải mục tiêu, phản mục tiêu

**Mục tiêu**
- Người dùng tìm được đoạn bản tin cần trong **dưới 1 phút** thay vì tua video thủ công.
- Chất lượng tìm kiếm đo được: trên bộ truy vấn đánh giá, **Recall@20 ≥ 0.8** và **MRR ≥ 0.5** (hiệu chỉnh sau khi có baseline).
- Độ trễ tìm kiếm **p95 ≤ 2 giây**; hỏi đáp / tóm tắt **p95 ≤ 10 giây** (có hiển thị dần).
- **Mọi câu trả lời RAG đều có trích dẫn**, và **100% trích dẫn trỏ tới clip có thật** trong kết quả truy hồi; trên bộ đánh giá RAG, ≥ 90% câu trả lời được chấm "đúng và được nguồn hỗ trợ".
- Bản tin của ngày D có thể tìm được trước **12:00 ngày D+1**.
- Mã nguồn đạt chuẩn dự án chuyên nghiệp: Clean Architecture có kiểm tra tự động, cấu hình theo môi trường, không bí mật trong code, test, CI, Docker, tài liệu.

**Không phải mục tiêu**
- Không cố đạt điểm cao nhất kiểu cuộc thi; ưu tiên trải nghiệm và độ tin cậy.
- Không tự huấn luyện mô hình nền (chỉ dùng mô hình có sẵn, có thể fine-tune nhẹ sau).

**Phản mục tiêu (dù chạy được vẫn coi là thất bại)**
- Lộ khoá / dữ liệu người dùng.
- LLM **bịa nội dung hoặc bịa trích dẫn** mà người dùng không phát hiện được.
- Kết quả sai mà không ai biết (lỗi bị nuốt, tính năng chết âm thầm).
- Dùng mô hình có giấy phép cấm thương mại / AGPL trong sản phẩm.
- Hệ thống chỉ chạy được trên đúng một máy; chi phí cloud tăng ngoài kiểm soát.

## 4. Ràng buộc

| Ràng buộc | Chi tiết | Hệ quả thiết kế |
|---|---|---|
| Nhân lực | **[Giả định]** 1 người, không có hạn chót cứng | Lộ trình ~5–6 tháng; ưu tiên dịch vụ được quản lý |
| Tính toán nặng | Kaggle (GPU T4/P100, ~30 giờ GPU/tuần, phiên ≤ 12 giờ, `/kaggle/working` ~20GB) | Pipeline theo lô trên Kaggle, xuất artifact rồi nạp lên cloud |
| Máy phục vụ | Laptop i7-1165G7, 16GB RAM, GPU MX350 2GB (không dùng cho model), D: trống 77GB | API chạy CPU; mã hoá truy vấn trên CPU; không lưu video gốc trên laptop |
| Hạ tầng dữ liệu | **Ưu tiên dịch vụ cloud** (quyết định của chủ dự án) | Zilliz Cloud, MongoDB Atlas, Cloudflare R2, Gemini |
| Triển khai tương lai | Azure hoặc AWS | Container hoá; không phụ thuộc dịch vụ riêng của laptop |
| Ngôn ngữ | Nội dung và người dùng tiếng Việt | ASR/OCR/embedding hỗ trợ tiếng Việt; tìm không dấu |
| **Giấy phép mô hình** | Chỉ dùng mô hình cho phép thương mại (Apache-2.0, MIT, BSD, CC-BY) | Loại Ultralytics YOLO (AGPL-3.0), model InsightFace (phi thương mại), Jina-CLIP v2 (theo hiểu biết hiện tại là CC BY-NC — cần kiểm tra) |
| Giai đoạn sau | Công an có thể yêu cầu chạy nội bộ | Mọi truy cập dữ liệu/model đi qua port + adapter; Zilliz ↔ Milvus tự cài, Gemini ↔ Qwen tự chạy |

### Ước lượng năng lực Kaggle

Ước lượng thô cho 1 giờ bản tin trên T4: tách cảnh + embedding ảnh ~2–5 phút, OCR ~5–10 phút, ASR (PhoWhisper-large) ~6–12 phút, nhận diện vật thể ~2–4 phút → **~15–30 phút GPU / giờ video** (chưa tính mô tả cảnh). ~30 giờ GPU/tuần ⇒ ~**8–17 giờ bản tin/ngày ≈ 3–6 kênh × 2–3 giờ**. Mô tả cảnh nếu tự chạy Qwen3-VL sẽ tốn thêm ~10–40 phút/giờ video → vì vậy mặc định dùng Gemini Batch (mục 8.3). Con số chính xác đo ở Giai đoạn 3.

## 5. Các phương án đã cân nhắc

### 5.1 Hạ tầng tổng thể

| | A. Gọn nhẹ tự cài (PostgreSQL + Qdrant) | B. Tự cài bộ hiện tại (Milvus + ES + Mongo) | **C. Cloud-first có lớp adapter (đã chọn)** |
|---|---|---|---|
| Vận hành | Trung bình | Nặng (3 hệ CSDL, ~8–10GB RAM trên laptop 16GB) | **Nhẹ nhất** |
| Viết lại | Nhiều | Ít | Ít–trung bình |
| Chi phí | Gần 0 | Gần 0 | Có thể phát sinh khi vượt free tier |
| Đường sang nhóm công an | Sẵn | Sẵn | Thay adapter sang bản tự cài |

**Chọn C** — chủ dự án ưu tiên cloud, đã quen Zilliz; laptop không đủ tài nguyên tự chạy nhiều hệ CSDL; dữ liệu bản tin công khai.

### 5.2 Nơi tìm kiếm văn bản ASR/OCR

| | **A. Gộp vào Zilliz (đã chọn [Đề xuất])** | B. Giữ Elastic Cloud |
|---|---|---|
| Khả năng | BM25 tích hợp, ICU tokenizer (Milvus ≥ 2.5.11, beta), bộ lọc `asciifolding`, **hybrid search + RRF có sẵn** ([ICU](https://milvus.io/docs/icu-tokenizer.md), [asciifolding](https://milvus.io/docs/ascii-folding-filter.md)) | Phân tích tiếng Việt mạnh nhất, tìm mờ (`fuzziness`) |
| Chi phí | Nằm trong cụm Zilliz đang dùng | Không có gói miễn phí lâu dài (~100 USD/tháng gói nhỏ, cần kiểm tra) |
| Gộp với vector | Một truy vấn hybrid | Tự gộp ở tầng ứng dụng |
| Đánh đổi | Không có tìm mờ; cần kiểm thử tiếng Việt | Thêm một dịch vụ trả phí |

Giai đoạn 2 vẫn đọc Elastic hiện có (để đo baseline); Giai đoạn 3 nạp ASR/OCR vào Zilliz và **ngừng dùng Elastic**. Nếu kiểm thử tiếng Việt trên Zilliz không đạt, chỉ thay adapter `SegmentRepository`.

### 5.3 Hiểu hình ảnh cho RAG

| | **A. LLM đa phương thức nhìn keyframe lúc trả lời (MVP)** | B. Sinh mô tả cảnh trước (offline) |
|---|---|---|
| GPU / chi phí xử lý | Không thêm | Thêm một bước pipeline |
| Mỗi câu hỏi | Thêm token ảnh, chậm hơn 1–3s | Chỉ gửi chữ |
| Phạm vi | LLM chỉ thấy cảnh đã được truy hồi | Mọi cảnh có mô tả → thêm kênh tìm kiếm |

**Chọn A cho MVP, bổ sung B sau MVP** (mục 2.2 #18) khi bộ đánh giá cho thấy truy hồi bỏ sót cảnh có hành động / số lượng / quan hệ.

## 6. Kiến trúc

### 6.1 Sơ đồ tổng thể

```
                 ┌──────────────── KAGGLE (theo lô, GPU) ─────────────────┐
 Nguồn bản tin ─►│ Thu thập → Tách cảnh/keyframe → Embedding ảnh          │
 (file video)    │ → ASR (+diarization) → OCR → Vật thể → Embedding văn bản│──► Gemini Batch
                 │ → Đóng gói artifact                                    │    (mô tả cảnh, Should)
                 └──────────────────────────┬─────────────────────────────┘
                                            │ artifact có phiên bản (parquet + npy + jpg + manifest)
                                            ▼
                                ┌──────────────────────────┐
                                │ Loader (CLI, idempotent) │
                                └──┬───────────┬────────┬──┘
                                   ▼           ▼        ▼
               ┌──────────────────────────┐ ┌─────────────┐ ┌───────────────────┐
               │ Zilliz Cloud (Milvus)    │ │ MongoDB     │ │ Cloudflare R2     │
               │ • keyframes (vector ảnh, │ │ Atlas       │ │ keyframe, video   │
               │   lọc kênh/ngày/vật thể) │ │ kênh, video,│ │ (HLS/mp4),        │
               │ • segments (ASR/OCR/     │ │ shot, user, │ │ thumbnail         │
               │   caption: BM25 + vector │ │ bộ sưu tập, │ └─────────▲─────────┘
               │   văn bản, hybrid RRF)   │ │ lịch sử,    │           │ URL ký tạm
               └────────────▲─────────────┘ │ pipeline    │           │
                            │               └──────▲──────┘           │
                            │   ┌──────────────────┴─────────┐        │
                            └───┤ API (FastAPI, CPU)         ├────────┘
                                │ Clean Architecture:        │──► Gemini (hiểu câu hỏi,
                                │ search · RAG · media ·     │    trả lời có trích dẫn,
                                │ auth · collections · admin │    tóm tắt — đa phương thức)
                                └─────────────┬──────────────┘
                                              │ REST/JSON + SSE (stream câu trả lời)
                                              ▼
                                ┌────────────────────────────┐
                                │ Web (React + TS + Vite)    │
                                └────────────────────────────┘
```

### 6.2 Thành phần và trách nhiệm

| Thành phần | Trách nhiệm |
|---|---|
| **Pipeline** (`apps/pipeline`) | Biến video thô thành artifact chuẩn; chạy lại được từng bước; notebook Kaggle chỉ gọi CLI |
| **Loader** (trong pipeline) | Upsert artifact vào Zilliz / Mongo / R2, idempotent theo `video_id` + phiên bản |
| **API** (`apps/api`) | Tìm kiếm, RAG (hỏi đáp, tóm tắt), phục vụ media, xác thực, bộ sưu tập, quản trị |
| **Web** (`apps/web`) | Giao diện người dùng |
| **Zilliz Cloud** | Toàn bộ vector + BM25 (mục 7.2) |
| **MongoDB Atlas** | Dữ liệu ứng dụng, không chứa vector |
| **Cloudflare R2** | File ảnh / video |
| **Gemini** | Hiểu câu hỏi, sinh câu trả lời / tóm tắt có trích dẫn (đa phương thức), mô tả cảnh theo lô |

### 6.3 Clean Architecture

**Bốn tầng, phụ thuộc chỉ hướng vào trong:**

```
┌──────────────────────────────────────────────────────────────┐
│ 4. PRESENTATION   HTTP routes · schema · presenter · CLI     │
├──────────────────────────────────────────────────────────────┤
│ 3. INFRASTRUCTURE adapter Zilliz/Mongo/R2/Gemini/BEiT-3/...  │
│                   Settings · factory · decorator             │
├──────────────────────────────────────────────────────────────┤
│ 2. APPLICATION    use case + port                            │
├──────────────────────────────────────────────────────────────┤
│ 1. DOMAIN         entity · value object · luật nghiệp vụ     │
└──────────────────────────────────────────────────────────────┘
  4 → 2 → 1, 3 → 2 → 1. Tầng 1–2 không import fastapi, pymilvus, pymongo, torch, google-genai.
  Chỉ bootstrap/container.py (composition root) biết mọi tầng.
```

**Tầng 1 — Domain** (dataclass thuần, không I/O): `KeyframeRef`, `TimeRange`, `SearchFilters` (value object); `Video`, `Channel`, `Shot`, `Segment`, `ScoredShot`, `Answer`, `Citation` (entity); `FusionStrategy` → `WeightedSumFusion` (hành vi cũ), `RrfFusion` (Giai đoạn 4); `QueryExpansion`; `CitationPolicy` (luật hợp lệ của trích dẫn); lỗi miền `InvalidQueryError`, `FrameNotFoundError`.

**Tầng 2 — Application**

| Use case | Port sử dụng |
|---|---|
| `SearchByText` | `QueryTranslator`, `SynonymSource`, `TextImageEmbedder`, `KeyframeRepository`, `SegmentRepository`, `ObjectTagRepository` |
| `SearchByImage` | `TextImageEmbedder`, `KeyframeRepository` |
| `SearchSegments` (lời nói / chữ màn hình) | `TextEmbedder`, `SegmentRepository` |
| `GetFrameContext` | `KeyframeCatalog` |
| `RefineQuery` / `ParseQuestion` (rút bộ lọc) | `LlmClient` |
| **`AnswerQuestion`** (RAG) | các port tìm kiếm + `Reranker` + `MediaStore` (lấy ảnh keyframe) + `LlmClient` |
| **`SummarizeBroadcast`** | `SegmentRepository`, `KeyframeRepository`, `MediaStore`, `LlmClient` |
| `CheckReadiness` | `HealthProbe` |
| *Sau:* `Login`, `CreateCollection`, `AddToCollection`, `ListPipelineRuns` | `UserRepository`, `PasswordHasher`, `TokenIssuer`, `CollectionRepository`, `PipelineRunRepository` |
| *Pipeline:* `IngestVideo`, `LoadArtifact` | `Stage` (Pipeline pattern), `ArtifactStore`, các repository |

Mỗi use case có `execute(input) -> output`. Chính sách "một nguồn lỗi vẫn trả kết quả kèm `warnings`" nằm ở tầng này.

**Tầng 3 — Infrastructure:** `ZillizKeyframeRepository`, `ZillizSegmentRepository`, `MongoObjectTagRepository` (tạm, tới khi nhãn vật thể nằm trong Zilliz), `Beit3Embedder` / `SigLip2Embedder`, `Qwen3TextEmbedder`, `Qwen3Reranker`, `GeminiLlmClient`, `GoogleTranslator`, `WordNetSynonyms`, `R2MediaStore`, `FileSystemKeyframeCatalog`; `ElasticSegmentRepository` (chỉ dùng ở Giai đoạn 2 để đọc dữ liệu cũ).
- **Factory**: `build_keyframe_repository(settings)` chọn theo `HELIO_VECTOR_PROVIDER=zilliz|milvus`; tương tự cho LLM (`gemini|qwen`).
- **Decorator**: `WithTimeout`, `WithRetry`, `WithMetrics` bọc mọi adapter.
- **Dịch lỗi ở ranh giới**: exception của SDK → `GatewayError` (định nghĩa ở tầng application).

**Tầng 4 — Presentation:** controller (parse + kiểm tra đầu vào → input DTO), presenter (domain → JSON, gắn URL media), exception handler (`InvalidQueryError`→400, `FrameNotFoundError`→404, `GatewayError` của LLM→502), SSE cho câu trả lời RAG. Pipeline có CLI là tầng presentation riêng.

**Bắt buộc bằng công cụ:** import-linter trong CI với các hợp đồng: `domain` không import tầng nào khác; `application` không import `infrastructure`, `presentation`, `fastapi`, `pymilvus`, `pymongo`, `torch`, `google.genai`; `presentation` không import `infrastructure` (chỉ `bootstrap` ghép).

**Kiểm thử theo tầng:** domain — unit thuần; application — fake cho mọi port (lỗi, timeout, rỗng); infrastructure — contract test chạy cùng bộ test với fake và dịch vụ thật (`integration`); presentation — TestClient với use case giả.

**Giữ thực dụng:** use case được trả domain object (không tạo DTO ở mọi ranh giới); Pydantic chỉ ở presentation và config; chạy song song bằng `concurrent.futures` trong use case. Không dùng CQRS, Event Sourcing, Mediator, microservices.

### 6.4 Cấu trúc repo

```
heliosearch/
├── packages/
│   ├── core/heliosearch_core/       # [1] domain + port dùng chung (api & pipeline)
│   └── models/heliosearch_models/   # [3] wrapper model: BEiT-3, SigLIP 2, Qwen3-Embedding/Reranker
├── apps/
│   ├── api/heliosearch_api/
│   │   ├── application/             # [2] use_cases/, ports.py, dto.py
│   │   ├── infrastructure/          # [3] zilliz/, mongo/, r2/, gemini/, translation/, filesystem/,
│   │   │                            #     elastic/ (tạm), decorators.py, factories.py, config.py
│   │   ├── presentation/http/       # [4] routers/, schemas.py, presenters.py, error_handlers.py
│   │   └── bootstrap/container.py
│   ├── pipeline/heliosearch_pipeline/   # cùng mô hình 4 tầng; presentation = cli.py
│   └── web/                         # React + TS
├── notebooks/kaggle/                # notebook mỏng gọi CLI pipeline
├── eval/                            # bộ đánh giá tìm kiếm + RAG
├── infra/                           # docker-compose, Dockerfile, sau này Terraform
├── docs/                            # kiến trúc, ADR, runbook, đặc tả
└── .github/workflows/
```

### 6.5 Tech stack

**Backend**

| Hạng mục | Chọn |
|---|---|
| Ngôn ngữ / framework | Python 3.11, FastAPI |
| Validation / config | Pydantic v2, pydantic-settings |
| Package / chất lượng | uv workspace; ruff, mypy, import-linter, pre-commit |
| Test | pytest, pytest-cov, mongomock |
| Xác thực | PyJWT + argon2; admin tạo tài khoản, không tự đăng ký [Đề xuất] |
| Log / lỗi | python-json-logger, Sentry (gói miễn phí) |
| SDK dữ liệu | pymilvus ≥ 2.5, pymongo, boto3 (R2 tương thích S3), google-genai |

**Frontend:** React 18 + TypeScript + Vite (SPA); Tailwind CSS + shadcn/ui; TanStack Query + client sinh từ OpenAPI (openapi-typescript); React Router; react-hook-form + zod; hls.js; Vitest, Playwright.

**DevOps:** Docker, Docker Compose (dev); GitHub Actions + GHCR; gitleaks; cloud sau này: Azure Container Apps + Static Web Apps, hoặc AWS App Runner + S3/CloudFront; Terraform từ Giai đoạn 8; điều phối pipeline: GitHub Actions theo lịch gọi `kaggle kernels push` rồi chạy loader.

**Mô hình cho từng thành phần** (chạy trên Kaggle trừ khi ghi khác)

| Thành phần | Chọn | Thay thế / so sánh | Giấy phép, ghi chú |
|---|---|---|---|
| Tách cảnh | TransNetV2 | PySceneDetect | |
| Embedding ảnh-chữ | BEiT-3 (baseline) → **SigLIP 2** | ViCLIP-OT (riêng tiếng Việt, [2026](https://arxiv.org/html/2602.22678)); Jina-CLIP v2 chỉ để tham khảo | SigLIP 2: Apache-2.0. Chọn theo đo đạc ở Giai đoạn 4. Mã hoá truy vấn chạy trên CPU của API |
| ASR | **PhoWhisper-large** | Whisper large-v3(-turbo), VietASR | PhoWhisper thường thắng Whisper trên tiếng Việt thuần ([PhoWhisper](https://arxiv.org/pdf/2406.02555)); Whisper tốt hơn khi xen tiếng Anh ([ViMedCSS](https://arxiv.org/pdf/2602.12911)) |
| Tách người nói (Should) | pyannote speaker-diarization-community-1 | | CC-BY-4.0, model gated trên HF |
| OCR | PP-OCRv5 (phát hiện) + **VietOCR** (nhận dạng) | Qwen3-VL làm OCR | PP-OCRv5 chưa có model nhận dạng tiếng Việt chính thức |
| Vật thể (danh sách cố định) | **D-FINE** hoặc RT-DETRv2 + bộ ~20–30 nhãn tin tức bổ sung | | Apache-2.0. **Không** dùng Ultralytics YOLO (AGPL-3.0) |
| Vật thể theo mô tả tự do (Could) | Grounding DINO | | Apache-2.0, chậm, chỉ offline |
| Embedding văn bản (ASR/OCR/caption) | **Qwen3-Embedding-0.6B**, cắt 512 chiều | bge-m3 | Apache-2.0, >100 ngôn ngữ; chạy được trên CPU cho truy vấn |
| Reranker | **Qwen3-Reranker-0.6B** | ViRanker (riêng tiếng Việt) | Apache-2.0 |
| LLM (hiểu câu hỏi, trả lời, tóm tắt) | **Gemini Flash** (API, đa phương thức) | Qwen3 / Qwen3-VL tự chạy (giai đoạn công an) | Model cụ thể đặt bằng cấu hình `HELIO_LLM_MODEL` |
| Mô tả cảnh (Should) | **Gemini Batch API** | Qwen3-VL-4B trên Kaggle | Qwen3-VL: Apache-2.0 |
| Khuôn mặt / logo | Không làm giai đoạn này | | Model InsightFace chỉ phi thương mại |

## 7. Mô hình dữ liệu

### 7.1 Định danh (thay `Lxx_Vxxx`)

- `channel_id`: mã ngắn (`vtv1`, `htv9`).
- `video_id`: `{channel_id}_{YYYYMMDD}_{HHMM}_{slug-chương-trình}`, ví dụ `vtv1_20261126_1900_thoi-su`. Dữ liệu AIC cũ ánh xạ sang `aic_{Lxx}_{Vxxx}`, giữ metadata gốc.
- `shot_id`: `{video_id}_s{0001}`; `keyframe_id`: `{video_id}_{timestamp_ms:09d}`; `segment_id`: `{video_id}_{source}_{start_ms:09d}`.
- **Lưu `timestamp_ms` / `start_ms` / `end_ms` trực tiếp** — bỏ quy đổi frame→ms qua bảng FPS.

### 7.2 Zilliz Cloud — toàn bộ vector

Một cụm, mỗi loại dữ liệu một collection (gói miễn phí: tối đa 5 collection, 4 trường vector/collection, 5GB — [giới hạn](https://docs.zilliz.com/docs/limits)).

| Collection | Trường | Ghi chú |
|---|---|---|
| **`keyframes`** | `keyframe_id` (PK), `video_id`, `shot_id`, `channel_id` (**partition key**), `broadcast_date` (INT64 YYYYMMDD), `timestamp_ms`, `objects` (ARRAY<VARCHAR>), `shot_type`, `image_key`, `image_vec` (FLOAT16_VECTOR, 768/1152) | Lọc vật thể bằng `ARRAY_CONTAINS_ANY/ALL` **trong** truy vấn — thay hàng trăm truy vấn Mongo |
| **`segments`** | `segment_id` (PK), `video_id`, `shot_id` (nullable), `channel_id` (partition key), `broadcast_date`, `start_ms`, `end_ms`, `source` (`asr`/`ocr`/`caption`), `speaker` (nullable), `text` (analyzer: ICU tokenizer + lowercase + asciifolding), `text_sparse` (SPARSE, sinh bởi hàm BM25 từ `text`), `text_vec` (FLOAT16_VECTOR, 512) | Hybrid search (BM25 + vector) với RRF có sẵn |
| *`speakers`* (sau) | giọng nói 256 chiều | Should #17 |
| *`faces`* (giai đoạn công an) | 512 chiều | |

Hai collection chính tách riêng vì khác đơn vị (khung hình vs khoảng thời gian), khác không gian vector, khác tần suất ghi; nối với nhau qua `video_id` + thời gian. Use case truy vấn song song rồi gom theo shot.

**Dung lượng** (giả định ~15 giờ bản tin/ngày): ~5 triệu keyframe và ~7 triệu segment mỗi năm ⇒ vượt 5GB sau vài tháng nếu không tiết kiệm. Biện pháp, theo thứ tự: (1) vector **float16**; (2) 1–2 keyframe/shot, bỏ frame gần trùng; (3) vector văn bản **512 chiều** (Qwen3-Embedding cho chọn số chiều); (4) không lưu vector ảnh cho shot `người dẫn trong trường quay`; (5) thời hạn lưu (ví dụ 12 tháng) hoặc chuyển Zilliz Serverless trả theo dung lượng. Làm (1)–(4) ⇒ gói miễn phí đủ ~6–12 tháng ở quy mô vài kênh.

**Cần kiểm thử ở Giai đoạn 2:** ICU tokenizer có trên Zilliz Cloud chưa; `asciifolding` có đổi `đ`→`d`; BM25 có trên gói miễn phí — dùng `run_analyzer`.

### 7.3 MongoDB Atlas — dữ liệu ứng dụng (không vector)

| Collection | Trường chính |
|---|---|
| `channels` | `channel_id`, tên, logo, nguồn, đang theo dõi? |
| `videos` | `video_id`, `channel_id`, `program`, `broadcast_start` (giờ VN), `duration_ms`, `media_key`, `pipeline_version`, `status` |
| `shots` | `shot_id`, `video_id`, `start_ms`, `end_ms`, keyframe đại diện, `caption` (nếu có) |
| `object_detections` | chi tiết khung bao để hiển thị (lọc dùng `keyframes.objects`) |
| `users` | email, hash argon2, vai trò, trạng thái |
| `collections` | chủ sở hữu, tên, mục (`keyframe_id` / khoảng thời gian + ghi chú), chia sẻ |
| `conversations` | lịch sử hỏi đáp: câu hỏi, câu trả lời, trích dẫn, đánh giá 👍/👎 |
| `search_logs` | truy vấn, bộ lọc, số kết quả, thời gian, kết quả được bấm |
| `pipeline_runs` | `video_id`, bước, trạng thái, thời gian, lỗi, phiên bản model |

### 7.4 Artifact (đầu ra pipeline)

```
artifacts/{video_id}/v{pipeline_version}/
├── manifest.json        # video_id, channel, broadcast_start, duration, phiên bản model, checksum
├── shots.parquet        # shot_id, start_ms, end_ms, shot_type
├── keyframes.parquet    # keyframe_id, shot_id, timestamp_ms, objects[], image_key
├── image_vecs.npy       # float16, thứ tự khớp keyframes.parquet
├── segments.parquet     # segment_id, source, start_ms, end_ms, speaker, text
├── text_vecs.npy        # float16, thứ tự khớp segments.parquet
└── keyframes/*.webp     # chất lượng ~80, cạnh dài ≤ 640px
```

Loader kiểm tra manifest + checksum, upsert theo khoá, ghi `pipeline_runs`. Chạy lại cùng phiên bản không tạo bản ghi trùng.

## 8. Pipeline xử lý video

### 8.1 Các bước

| Bước | Công cụ | Ghi chú |
|---|---|---|
| 1. Thu thập | Script từ nguồn được phép (Câu hỏi mở #1); đầu tiên nạp tay file + metadata | Chuẩn hoá mp4 H.264, ghi `broadcast_start` |
| 2. Tách cảnh + keyframe | TransNetV2 | 1–2 keyframe/shot; loại frame gần trùng bằng hash ảnh; phân loại `shot_type` sơ bộ |
| 3. Embedding ảnh | BEiT-3 / SigLIP 2 | Xuất float16 |
| 4. ASR | PhoWhisper-large + VAD (+ pyannote khi làm Should #17) | Đoạn 5–15s có `start_ms/end_ms` |
| 5. OCR | PP-OCRv5 + VietOCR | Chỉ trên keyframe; khử trùng lặp chạy chữ giữa frame liền kề |
| 6. Vật thể | D-FINE / RT-DETRv2 | Nhãn confidence ≥ ngưỡng → `objects` |
| 7. Embedding văn bản | Qwen3-Embedding-0.6B (512 chiều) | Cho mọi segment ASR/OCR/caption |
| 8. Đóng gói | Ghi artifact + manifest | Lên R2 hoặc Kaggle Dataset |
| 9. Nạp | Loader CLI | Cập nhật `videos.status = searchable` |
| 10. Chuẩn bị phát video | ffmpeg → HLS / mp4 faststart lên R2 | Phụ thuộc Câu hỏi mở #1 về quyền lưu video |

Mỗi bước là một `Stage` (Pipeline pattern) có cùng interface `run(ctx) -> ctx`, chạy lại được riêng lẻ.

### 8.2 Tự động hoá

Giai đoạn đầu chạy bán tự động; Giai đoạn 8 dùng GitHub Actions theo lịch: đẩy notebook Kaggle (`kaggle kernels push`), chờ hoàn tất, chạy loader, báo lỗi.

### 8.3 Mô tả cảnh (Should — sau MVP)

Mục đích: (1) hiển thị một dòng mô tả dưới mỗi kết quả để lướt nhanh; (2) thêm kênh tìm kiếm văn bản bắt được số lượng / phủ định / hành động mà embedding ảnh hay bỏ sót; (3) cho RAG biết cả những cảnh chưa được truy hồi.

- Đầu vào: 4–8 frame của mỗi shot (để thấy hành động); bỏ qua shot `người dẫn trong trường quay`.
- Mặc định **Gemini Batch API** (không tốn GPU Kaggle); port `SceneCaptioner` có thêm adapter Qwen3-VL-4B cho giai đoạn chạy nội bộ.
- Prompt cố định yêu cầu mô tả khách quan, không đoán tên người, không chép chữ trên màn hình; đầu ra JSON: `caption`, `setting`, `time_of_day`, `people_count`, `actions[]`, `objects[]`, `shot_type`.
- Lưu `model` + `prompt_version` với mỗi caption; mỗi lần đổi model/prompt chấm tay 50 shot ngẫu nhiên (Đúng / Thiếu / Bịa).
- Caption được ghi vào `shots.caption` (Mongo) và thành segment `source="caption"` trong Zilliz.

## 9. Tìm kiếm và RAG

### 9.1 Luồng tìm kiếm

```
Truy vấn + bộ lọc
 ├─► Hiểu truy vấn: chuẩn hoá → (tuỳ chọn) dịch / LLM viết lại → văn bản cho model ảnh
 ├─► Nhánh hình ảnh:  TextImageEmbedder → keyframes.search (filter: kênh, ngày, vật thể)
 ├─► Nhánh văn bản:   segments.hybrid_search (BM25 + text_vec, RRF), lọc theo source nếu người dùng chọn
 │     (song song, mỗi nhánh có timeout; nhánh lỗi → log + warning, không hỏng cả truy vấn)
 ├─► Hợp nhất: FusionStrategy (Giai đoạn 2: WeightedSum như cũ; Giai đoạn 4: RRF) theo đơn vị shot
 ├─► Gom nhóm: theo shot → theo video; khử trùng lặp
 └─► Trả về: shot (keyframe đại diện, kênh, giờ phát, timestamp, điểm từng nhánh, đoạn ASR/OCR khớp được tô sáng)
```

- Segment ASR/OCR ánh xạ sang shot theo chồng lấn thời gian.
- Chuỗi sự kiện: tìm riêng từng bước, giữ các cặp cùng `video_id` có thời gian tăng dần trong cửa sổ N giây.

### 9.2 Hỏi đáp có trích dẫn (`AnswerQuestion`)

```
Câu hỏi (+ lịch sử hội thoại)
 1. ParseQuestion (LLM, function calling): câu truy vấn tìm kiếm + bộ lọc (kênh, khoảng ngày)
 2. Truy hồi: luồng 9.1 → top ~50 shot
 3. Rerank: Qwen3-Reranker trên văn bản của shot (ASR + OCR + caption nếu có) → top 10–20
 4. Ghép ngữ cảnh: mỗi shot gồm [mã trích dẫn S1..Sn], kênh, ngày giờ phát, lời thoại, chữ OCR,
    + ảnh keyframe đại diện (LLM đa phương thức nhìn trực tiếp)
 5. Sinh: Gemini trả lời tiếng Việt, mỗi ý gắn [S#]; nếu ngữ cảnh không đủ → nói rõ "không tìm thấy"
 6. Kiểm tra trích dẫn (CitationPolicy): bỏ/đánh dấu câu có mã không tồn tại; không còn trích dẫn hợp lệ
    → trả "không đủ thông tin" thay vì câu trả lời không nguồn
 7. Trả về (stream SSE): câu trả lời + danh sách Citation (shot, kênh, ngày, phút, link phát video) + warnings
```

### 9.3 Tóm tắt (`SummarizeBroadcast`)

- **Một bản tin:** lấy toàn bộ segment ASR + OCR theo thời gian, chia khúc theo độ dài ngữ cảnh, tóm tắt từng khúc rồi tổng hợp; mỗi ý có trích dẫn tới khoảng thời gian.
- **Một ngày theo kênh:** tóm tắt từng bản tin rồi gộp theo chủ đề.
- Lưu kết quả tóm tắt vào Mongo (cache theo `video_id` + phiên bản prompt) để không sinh lại.

### 9.4 Đánh giá chất lượng (bắt buộc, làm sớm)

- **Tìm kiếm:** `eval/queries.jsonl` 100–200 truy vấn thật có đáp án (`video_id` + khoảng thời gian); đo Recall@{1,5,20,100}, MRR, p50/p95. **Baseline = hệ thống hiện tại** (Giai đoạn 2); mọi thay đổi model/fusion báo cáo so với baseline.
- **RAG:** `eval/questions.jsonl` 50–100 câu hỏi có đáp án tham chiếu + clip nguồn; đo tỉ lệ trích dẫn hợp lệ (phải 100%), tỉ lệ truy hồi được clip nguồn, và chấm tay / LLM-judge "đúng và được nguồn hỗ trợ" (mục tiêu ≥ 90%).
- Tín hiệu ngầm: kết quả được bấm (`search_logs`), 👍/👎 trên câu trả lời (`conversations`).

## 10. Giao diện

Các màn hình [Đề xuất — wireframe ở Giai đoạn 1]:

1. **Tìm kiếm** — một ô tìm + chế độ (Tất cả / Hình ảnh / Lời nói / Chữ màn hình), thanh lọc, lưới kết quả gom theo shot.
2. **Hỏi đáp** — khung hội thoại; câu trả lời hiển thị dần, mỗi `[S#]` bấm được → mở clip đúng phút; bảng nguồn bên cạnh; nút 👍/👎, sao chép, xuất.
3. **Chi tiết kết quả** — trình phát video nhảy đúng thời điểm, dải keyframe lân cận, lời thoại cuộn theo thời gian, chữ OCR, nút lưu / xuất clip / sao chép liên kết.
4. **Tóm tắt** — chọn kênh + ngày (hoặc một bản tin) → bản tóm tắt có trích dẫn.
5. **Bộ sưu tập**; 6. **Quản trị** (kênh, video & trạng thái pipeline, người dùng); 7. **Đăng nhập**.

Yêu cầu: tiếng Việt mặc định, sáng/tối, dùng tốt từ 1366px, trạng thái tải / lỗi / rỗng rõ ràng.

## 11. Yêu cầu phi chức năng

| Hạng mục | Yêu cầu |
|---|---|
| Hiệu năng | Tìm kiếm p95 ≤ 2s; hỏi đáp / tóm tắt p95 ≤ 10s, token đầu tiên ≤ 3s; model nạp một lần lúc khởi động |
| Bảo mật | Không bí mật trong code (pydantic-settings + `.env` cục bộ; Key Vault / Secrets Manager trên cloud); JWT ngắn hạn + refresh; argon2; CORS theo domain; rate limit (đặc biệt endpoint LLM); media qua URL ký tạm; gitleaks trong CI |
| An toàn LLM | Prompt hệ thống cố định; nội dung bản tin đưa vào LLM được đánh dấu là *dữ liệu*, không phải chỉ dẫn (chống prompt injection qua lời thoại/OCR); kiểm tra trích dẫn (9.2 bước 6) |
| Tin cậy | Không nuốt lỗi; `/healthz`, `/readyz`; timeout + retry có giới hạn cho mọi gọi ra ngoài |
| Quan sát | Log JSON có `request_id`; thời gian từng nhánh / từng bước RAG; số token LLM mỗi request |
| Chi phí | Theo dõi dung lượng Zilliz, token Gemini, dung lượng R2; cảnh báo ngân sách |
| Giấy phép | Chỉ model cho phép thương mại (mục 4); file `docs/licenses.md` liệt kê model + giấy phép |
| Pháp lý | Chỉ xử lý nội dung có quyền sử dụng; Nghị định 13/2023/NĐ-CP với dữ liệu người dùng |
| Bảo trì | ruff, mypy, import-linter, pytest (≥ 70% cho application + infrastructure); TS: eslint, tsc strict, vitest; ADR cho quyết định lớn |

## 12. Triển khai

**Dev / thử nghiệm:** API + web bằng Docker Compose trên laptop; dữ liệu trên Zilliz / Mongo Atlas / R2; Gemini qua API. Mở cho người thử nghiệm qua Cloudflare Tunnel.

**Lên cloud [Đề xuất]:**

| | Azure | AWS |
|---|---|---|
| API (container, ≥ 2 vCPU / 4GB) | Azure Container Apps | ECS Fargate hoặc App Runner |
| Web tĩnh | Azure Static Web Apps | S3 + CloudFront |
| Media | Blob Storage + CDN (hoặc giữ R2) | S3 + CloudFront (hoặc giữ R2) |
| Bí mật | Key Vault | Secrets Manager |
| Registry | ACR | ECR |
| IaC | Terraform | Terraform |

Zilliz Cloud và MongoDB Atlas đặt cùng region gần nhau (Singapore / Southeast Asia). CI/CD: GitHub Actions build → registry → staging tự động, production khi gắn tag.

## 13. Lộ trình

Ước lượng cho **1 người**; mỗi giai đoạn có *điều kiện hoàn thành*.

### Giai đoạn 0 — Khẩn cấp bảo mật (1–2 ngày)
- Thu hồi và tạo lại **toàn bộ** khoá; cấu hình ra biến môi trường; `.env.example`; bỏ track `.env`.
- Xoá bí mật khỏi lịch sử git (git filter-repo, cần xác nhận force-push) hoặc tạo repo mới sạch.
- ✅ gitleaks không còn phát hiện; khoá cũ đã vô hiệu.

### Giai đoạn 1 — Phân tích nghiệp vụ & đặc tả (1–2 tuần, song song với Giai đoạn 2)
- Phỏng vấn 3–5 người dùng tiềm năng; chốt persona, user stories + tiêu chí chấp nhận, MoSCoW.
- Chốt kênh, số giờ/ngày, nguồn video hợp pháp, thời hạn lưu.
- Thu 100–200 truy vấn tìm kiếm + 50–100 câu hỏi RAG có đáp án.
- Wireframe 7 màn hình; người dùng góp ý.
- ✅ PRD + wireframe + hai bộ đánh giá được ít nhất 2 người dùng xem qua.

### Giai đoạn 2 — Nền móng Clean Architecture (2–3 tuần)
- Tái cấu trúc repo theo 6.4; xoá file trùng/thừa; bỏ DRES.
- Domain + port + use case tìm kiếm hiện có; adapter Zilliz / Elastic (đọc dữ liệu cũ) / Mongo / Gemini / BEiT-3; giữ đúng hành vi xếp hạng cũ; sửa lỗi lọc vật thể và next queries.
- Cấu hình, logging, xử lý lỗi; import-linter; Docker Compose; CI (lint, type, test, import-linter, gitleaks).
- Dựng `eval/`, **đo baseline**.
- **Spike:** kiểm thử ICU + asciifolding + BM25 tiếng Việt trên Zilliz Cloud (`run_analyzer`, ~1 buổi).
- ✅ `docker compose up` chạy trên máy sạch chỉ với `.env`; CI xanh; có số baseline; có kết luận spike.

### Giai đoạn 3 — Pipeline dữ liệu & schema mới (3–4 tuần)
- `apps/pipeline` với các `Stage` mục 8.1; chạy được cục bộ (video ngắn, CPU) và trên Kaggle.
- Schema Zilliz `keyframes` + `segments` (mục 7.2), artifact + loader idempotent.
- Chuyển dữ liệu AIC cũ (vector + ASR/OCR từ Elastic) sang schema mới; **ngừng dùng Elastic**.
- Chạy thử 1 tuần bản tin của 2–3 kênh; đo GPU thực tế/giờ video và dung lượng Zilliz/ngày.
- ✅ Video mới đi từ file thô → tìm được, chỉ bằng các lệnh có tài liệu; có số liệu năng lực thực đo.

### Giai đoạn 4 — Lõi tìm kiếm v2 (3 tuần)
- Lọc trong truy vấn, hybrid search trên `segments`, `RrfFusion`, gom theo shot, chuỗi sự kiện, tìm bằng ảnh.
- So sánh BEiT-3 + dịch vs SigLIP 2 (vs ViCLIP-OT nếu dùng được); so sánh PhoWhisper vs Whisper trên mẫu bản tin; chọn theo số đo.
- API ổn định (OpenAPI, phân trang, mã lỗi thống nhất).
- ✅ Vượt baseline trên bộ đánh giá; p95 ≤ 2s; contract test cho từng adapter.

### Giai đoạn 5 — RAG: hỏi đáp & tóm tắt (2–3 tuần)
- `ParseQuestion`, `AnswerQuestion` (rerank, ngữ cảnh đa phương thức, kiểm tra trích dẫn, SSE), `SummarizeBroadcast` (có cache).
- Bộ đánh giá RAG + báo cáo; chống prompt injection; giới hạn tốc độ và theo dõi token.
- ✅ 100% trích dẫn hợp lệ; ≥ 90% câu trả lời "đúng và được nguồn hỗ trợ" trên bộ đánh giá; p95 ≤ 10s.

### Giai đoạn 6 — Sản phẩm web (3–4 tuần)
- React + TS: 7 màn hình mục 10, trình phát video theo thời điểm, hỏi đáp dạng hội thoại, tóm tắt, bộ sưu tập, xuất.
- Xác thực + phân quyền; lịch sử; Playwright E2E cho các luồng chính.
- ✅ Người dùng thử hoàn thành các nhiệm vụ mẫu mà không cần hướng dẫn.

### Giai đoạn 7 — Hoàn thiện & UAT (2 tuần)
- Bảo mật, hiệu năng, khả năng quan sát; `docs/licenses.md`; README, kiến trúc, runbook, hướng dẫn người dùng.
- UAT với 3–5 người dùng; sửa lỗi.
- ✅ Không còn lỗi nghiêm trọng; người dùng xác nhận hữu ích.

### Giai đoạn 8 — Lên cloud & vận hành (2 tuần)
- Azure hoặc AWS (mục 12), staging + production, CI/CD; Terraform.
- Tự động hoá nạp bản tin hằng ngày; cảnh báo pipeline lỗi; sao lưu Mongo; theo dõi chi phí.
- ✅ Bản tin tự động tìm được trước 12:00 hôm sau trong 2 tuần liên tục.

**Tổng: ~21–25 tuần (~5–6 tháng).** Sau đó: các mục Should còn lại (mô tả cảnh, ai nói gì, xuất PDF), rồi Could (cảnh báo, xu hướng), rồi giai đoạn cảnh sát giao thông / điều tra (chạy nội bộ: Milvus tự cài + Qwen tự chạy; nhật ký truy cập).

## 14. Rủi ro

| Rủi ro | Mức | Giảm thiểu |
|---|---|---|
| Khoá đã lộ bị lạm dụng | Cao | Giai đoạn 0 làm ngay |
| LLM bịa nội dung / trích dẫn | Cao | Kiểm tra trích dẫn bắt buộc; trả "không đủ thông tin"; bộ đánh giá RAG; 👍/👎 |
| Dung lượng gói miễn phí Zilliz (5GB) hết sau vài tháng | Cao | float16, giảm keyframe, 512 chiều, thời hạn lưu; dự trù ngân sách Serverless (Câu hỏi mở #2) |
| Dung lượng lưu video (gói miễn phí R2 10GB ≈ 10–20 giờ) | Cao | Chỉ lưu keyframe + phát từ nguồn gốc kèm thời điểm, hoặc 480p + thời hạn lưu, hoặc trả phí (Câu hỏi mở #1, #2) |
| Phân tích tiếng Việt trên Zilliz chưa đạt | Trung bình | Spike ở Giai đoạn 2; nếu không đạt, adapter `SegmentRepository` sang Elastic / OpenSearch |
| Giấy phép model (AGPL, phi thương mại) lọt vào sản phẩm | Trung bình | Ràng buộc mục 4; `docs/licenses.md`; rà soát khi thêm model |
| Prompt injection qua lời thoại / chữ trên màn hình | Trung bình | Tách rõ chỉ dẫn và dữ liệu trong prompt; không cho LLM gọi công cụ có tác dụng phụ |
| Chi phí token Gemini (ảnh trong ngữ cảnh RAG) | Trung bình | Giới hạn số ảnh/ngữ cảnh, cache tóm tắt, rate limit, theo dõi token |
| Hạn mức GPU Kaggle giới hạn số kênh | Trung bình | Đo ở Giai đoạn 3; mô tả cảnh qua Gemini Batch; GPU trả phí khi cần |
| Bản quyền nội dung truyền hình | Trung bình | Câu hỏi mở #1; chỉ nguồn được phép; không phát lại công khai |
| Chất lượng ASR/OCR tiếng Việt | Trung bình | Đo trên bộ đánh giá; thử nhiều model |
| Một người làm, dễ quá tải | Trung bình | Cắt theo MoSCoW; mỗi giai đoạn ra sản phẩm dùng được |
| Kaggle cần khoá để đẩy artifact | Thấp | Kaggle Secrets; khoá chỉ có quyền ghi bucket artifact |

## 15. Câu hỏi còn mở (cần chủ dự án trả lời)

1. **Nguồn bản tin hằng ngày lấy từ đâu và có quyền sử dụng / lưu video không?** — quyết định bước thu thập và việc lưu video trên R2.
2. **Ngân sách cloud hằng tháng** (Zilliz khi vượt 5GB, token Gemini, lưu trữ video)?
3. **Có người dùng / đơn vị cụ thể để thử nghiệm** ở Giai đoạn 1 và 7 không?
4. **Quy mô MVP:** bao nhiêu kênh, bao nhiêu giờ/ngày, giữ dữ liệu bao lâu?

## 16. Những lựa chọn Claude tự đưa ra (cần kiểm tra)

- Chân dung người dùng và danh sách MoSCoW (mục 2), đặc biệt **đưa hỏi đáp có trích dẫn + tóm tắt vào MVP**.
- Giả định 1 người, không hạn chót.
- **Gộp tìm văn bản vào Zilliz, bỏ Elastic Cloud** từ Giai đoạn 3 (phụ thuộc kết quả spike).
- **RAG ở MVP dùng Gemini nhìn trực tiếp keyframe**; mô tả cảnh để sau MVP và mặc định qua Gemini Batch.
- Bộ model mục 6.5 (SigLIP 2, PhoWhisper, PP-OCRv5 + VietOCR, D-FINE/RT-DETRv2, Qwen3-Embedding/Reranker 0.6B, Gemini Flash); loại YOLO / InsightFace / Jina-CLIP v2 vì giấy phép.
- Hai collection `keyframes` / `segments`, float16, 512 chiều cho vector văn bản, partition key `channel_id`.
- Web: React + TypeScript + Vite + Tailwind + shadcn/ui; tự làm xác thực JWT, admin tạo tài khoản.
- Cloudflare R2 cho media; giữ MongoDB Atlas cho dữ liệu ứng dụng.
- Định dạng ID mới và lưu thời gian (ms) trực tiếp; bỏ hoàn toàn DRES.
- Các chỉ tiêu: Recall@20 ≥ 0.8, MRR ≥ 0.5, tìm kiếm p95 ≤ 2s, RAG p95 ≤ 10s, 100% trích dẫn hợp lệ, ≥ 90% câu trả lời được nguồn hỗ trợ, bản tin tìm được trước 12:00 hôm sau.

## Lịch sử thay đổi

- **v1 (2026-11-27):** bản đầu, được duyệt — người dùng, nghiệp vụ, kiến trúc cloud-first + adapter, lộ trình 8 giai đoạn.
- **v2 (2026-11-27):** thêm Clean Architecture (6.3, 6.4); tech stack và mô hình cho từng thành phần kèm giấy phép (6.5); tính năng RAG hỏi đáp + tóm tắt vào MVP và danh sách đầu vào (2.2, 2.3, 9.2, 9.3); mô tả cảnh là Should (8.3); toàn bộ vector trên Zilliz với hai collection, bỏ Elastic từ Giai đoạn 3 (5.2, 7.2); MongoDB chỉ chứa dữ liệu ứng dụng (7.3); lộ trình thêm Giai đoạn 5 (RAG), thành 9 giai đoạn ~21–25 tuần.
