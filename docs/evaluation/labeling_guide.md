# Hướng dẫn gán nhãn bộ vàng tìm kiếm v0 (P1.6)

Bộ vàng `eval/search_golden.jsonl` là thước đo cho baseline (P2a.11) và mọi thay đổi về sau (spec 4, 12). Nó chỉ
có giá trị nếu **đáp án do người viết khi xem video**, độc lập với hệ thống.

## Nguyên tắc

1. Đáp án = `video_id` + khoảng thời gian mà **bạn đã xem / nghe thấy** nội dung khớp truy vấn. Không bao giờ lấy
   kết quả của hệ thống (bản cũ hay mới) làm đáp án, kể cả để "gợi ý".
2. Viết truy vấn như người dùng thật sẽ gõ (persona spec 2.2): tiếng Việt tự nhiên, ngắn gọn, không chép nguyên văn
   một câu dài trong video.
3. Sau khi đã đo baseline, **không sửa kỳ vọng theo kết quả chạy**. Chỉ sửa khi phát hiện nhãn sai so với video,
   ghi lý do trong `notes`.
4. Không đưa dữ liệu cá nhân của bạn hay người khác vào truy vấn / ghi chú.
5. Không viết truy vấn đòi nhận diện một người qua khuôn mặt (ngoài phạm vi, spec 2.4). Tìm theo tên người chỉ hợp
   lệ khi tên đó **được nói ra** (loại `speech`) hoặc **hiện chữ trên màn hình** (loại `ocr`).

## Chuẩn bị

- **Video — đặt ở đâu:** **ngoài repo**, giữ nguyên cấu trúc thư mục của Kaggle để sau này pipeline và manifest
  khớp đường dẫn:

  ```
  D:\heliosearch-data\
  └── HTV-Dataset-p1\
      └── Videos_K01\
          └── video\
              ├── K01_V001.mp4
              ├── …
              └── K01_V031.mp4
  ```

  Chỉ cần lô K01: 31 video, 9,7 giờ, 10,08 GB (`docs/data/raw_manifest.md`). Trên Kaggle: mở dataset
  `HTV-Dataset-p1` → thư mục `Videos_K01` → tải về rồi giải nén vào chỗ trên. Không đặt video trong repo (`*.mp4` đã bị
  `.gitignore` chặn, nhưng 10 GB vẫn làm chậm mọi lệnh git). Công cụ đọc video bằng hộp chọn file nên ổ / thư mục nào
  cũng được; đường dẫn trên chỉ là quy ước chung.
- **Trình duyệt:** Chrome hoặc Edge bản mới. 19 / 31 video K01 là AV1 (Q5) — hai trình duyệt này phát được AV1.
- **Công cụ:** mở `eval/labeling/index.html` bằng trình duyệt (bấm đúp hoặc kéo file vào). Không cần server; video
  đọc từ đĩa, không tải lên đâu. Giao diện tiếng Anh; font Inter + JetBrains Mono tải từ Google Fonts khi có mạng (chỉ
  tải font, không gửi dữ liệu), mất mạng thì dùng Segoe UI Variable / Cascadia Mono có sẵn trên Windows.

## Dùng công cụ

Bố cục theo các công cụ gán nhãn video phổ biến (Label Studio timeline labels, VIA temporal segments, CVAT player):

| Vùng | Nội dung |
|---|---|
| Thanh trên | Tiến độ `n / 50 queries`, trạng thái lưu, **Open folder**, **Open files**, **Import**, **Export JSONL**, bảng phím tắt |
| Cột trái | Danh sách video (lọc theo mã), số đáp án mỗi video; file sai tên hiện màu đỏ, không mở được |
| Giữa | Trình phát, **dòng thời gian** (xám: đáp án đã lưu, xanh: đáp án đang soạn, sọc cam: vùng đang đánh dấu; bấm / kéo để tua, bấm một đoạn để nhảy tới), nút điều khiển, tốc độ phát, đặt đầu / cuối |
| Cột phải | Độ phủ theo loại; tab **Editor** (ID, Type kèm giải thích, Query, Notes, Answers sửa được thời gian từng ô) và tab **Queries** (tìm, lọc theo loại, sửa, xoá) |

Các bước:

1. **Open folder** → chọn thư mục `Videos_K01` (trình duyệt hỏi xác nhận "upload" — chỉ là đọc file cục bộ, không gửi
   đi đâu); hoặc **Open files** → chọn các file `K01_V*.mp4`. Bấm một video ở cột trái để phát.
2. Ở tab **Editor**: ID tự điền (`k01-001`, …), chọn Type, gõ Query (tiếng Việt như người dùng thật).
3. Tua tới lúc nội dung bắt đầu → `[`; tới lúc kết thúc → `]`; `Enter` thêm đáp án. Một truy vấn có thể có nhiều đáp án
   ở nhiều video. Mỗi đáp án sửa được: gõ thời gian (`mm:ss.mmm` hoặc số giây) hoặc bấm nút ngắm để lấy thời điểm
   đang phát; nút ▶ để xem lại.
4. **Save** (`Ctrl S`). Truy vấn trùng văn bản được cảnh báo; truy vấn sai quy tắc (thiếu đáp án, `no_answer` có đáp
   án, mã trùng, đầu > cuối) bị chặn kèm thông báo.
5. **Export JSONL** thường xuyên (ít nhất cuối mỗi buổi): tải về `search_golden.jsonl`. Công việc cũng được lưu trong
   trình duyệt, nhưng xoá dữ liệu trình duyệt là mất — file xuất mới là bản chính.
6. Làm tiếp lần sau: **Import** file đã xuất.

Phím (khi con trỏ không ở ô nhập chữ; bấm `?` để xem trong công cụ): `Space` phát / dừng · `←` `→` 1 s (`Shift` 5 s) ·
`,` `.` 40 ms · `[` đầu · `]` cuối · `Enter` thêm đáp án · `Esc` xoá vùng đánh dấu · `Ctrl S` lưu.

## Phân bổ 50 truy vấn

| Loại (`type`) | Số tối thiểu | Là gì | Ví dụ |
|---|---|---|---|
| `description` | 20 | Mô tả **cái nhìn thấy** trong cảnh; không dựa vào lời nói hay chữ trên màn hình | "xe cứu hoả phun nước vào toà nhà đang cháy" |
| `speech` | 8 | Nội dung **lời nói** (người dẫn, phóng viên, người được phỏng vấn) như người dùng nhớ lại | "phóng viên nói giá xăng tăng từ chiều nay" |
| `ocr` | 8 | **Chữ trên màn hình**: tiêu đề, băng chữ chạy, biển hiệu | "dòng chữ CẢNH BÁO LŨ QUÉT" |
| `filter` | 5 | Mô tả cảnh kèm **điều kiện vật thể** đếm được | "cảnh có ít nhất hai người và một chiếc ô tô" |
| `no_diacritics` | 5 | Truy vấn loại mô tả / lời nói / chữ nhưng **gõ không dấu** | "nong dan thu hoach lua" |
| `no_answer` | 4 | Nội dung **chắc chắn không có** trong K01 — để đo hệ thống có trả kết quả bừa không | "đua xe công thức 1 trên đường đua" |

Thêm truy vấn ngoài số tối thiểu thì tốt (spec 4: so hai phương án cần ≥ 100). Ghi chú cho từng loại:

- `filter`: ghi điều kiện trong `notes` theo dạng `objects: person>=2, car>=1` để sau này chấm phần lọc (G2c). Baseline
  chưa có lọc vật thể (ADR-005) nên loại này đo phần mô tả.
- `speech`, `ocr`: baseline v0 chỉ có nhánh ảnh, điểm sẽ thấp — vẫn gán đủ, đây là thước đo cho G2b.
- `no_answer`: chọn chủ đề mà bạn chắc không xuất hiện sau khi đã xem / tua qua cả lô; ghi lý do ngắn trong
  `notes`. Không được có đáp án.

## Quy tắc khoảng thời gian

- `start_ms` = lúc nội dung khớp truy vấn **bắt đầu** thấy / nghe được; `end_ms` = lúc nó **hết**.
- Khoảng ngắn, đúng khoảnh khắc khớp: thường 2–15 s, **tối đa 60 s** (bộ kiểm cảnh báo khi dài hơn).
- Bộ chấm chấp nhận lệch τ = 2 s mỗi đầu (spec 4) → không cần chính xác tới từng khung; chỉ cần đúng cảnh.
- Nếu biết nội dung xuất hiện ở chỗ khác (lặp lại trong bản tin, video khác) thì thêm đáp án đó. Ưu tiên viết truy
  vấn đủ cụ thể để gần như chỉ có một chỗ khớp — bạn không thể xem hết mọi lần lặp.
- Một điểm (`start_ms` = `end_ms`) là hợp lệ nhưng nên đánh cả khoảng.

## Độ phủ

- Trải trên **ít nhất 15 / 31 video** K01, **không quá 4 truy vấn / video**; cột Videos hiện số đáp án mỗi video.
- Trộn cảnh trường quay và cảnh hiện trường, đầu / giữa / cuối bản tin.
- Không trùng ý giữa hai truy vấn (bộ kiểm cảnh báo khi trùng văn bản).

## Kiểm và nộp

Lưu file export vào `eval/search_golden.jsonl`, rồi chạy:

```
uv run python -m heliosearch_eval.golden_check --golden eval/search_golden.jsonl --manifest docs/data/manifest/video_manifest.jsonl --group K01
```

- Mã thoát 0 và không còn dòng `WARN coverage` / `WARN total` là đủ bộ v0.
- `ERROR` (video không có trong manifest, đáp án vượt quá độ dài video) phải sửa.
- Các `WARN` khác (khoảng dài > 60 s, video ngoài K01, trùng văn bản) đọc lại và sửa nếu đúng là lỗi.

Sau đó commit file (hoặc gửi agent để đưa vào repo) — tên người gán nhãn và ngày ghi ở `docs/TASKS.md` (P1.6).
