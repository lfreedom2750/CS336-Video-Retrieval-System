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

- **Video:** thư mục `Videos_K01` của Kaggle `HTV-Dataset-p1` — 31 video, 9,7 giờ, 10,08 GB (`raw_manifest.md`).
  Tải về một thư mục **ngoài repo** (ví dụ `D:\heliosearch-data\K01\`); `*.mp4` bị `.gitignore` chặn nhưng đừng
  để video trong repo.
- **Trình duyệt:** Chrome hoặc Edge bản mới. 19 / 31 video K01 là AV1 (Q5) — hai trình duyệt này phát được AV1.
- **Công cụ:** mở `eval/labeling/index.html` bằng trình duyệt (bấm đúp hoặc kéo file vào). Không cần mạng, không
  cần server; video đọc từ đĩa, không tải lên đâu.

## Dùng công cụ

1. **Videos** → chọn cả 31 file `K01_V*.mp4`. File sai tên (không phải `Kxx_Vyyy`) hiện màu đỏ, không mở được.
2. Bấm một video ở cột trái để phát.
3. Ở cột phải: Id tự điền (`k01-001`, …), gõ truy vấn, chọn loại.
4. Tua tới lúc nội dung bắt đầu → `[`; tới lúc kết thúc → `]`; `Enter` thêm đáp án. Một truy vấn có thể có nhiều
   đáp án ở nhiều video (nút **Go** để xem lại từng đáp án).
5. **Save query**. Danh sách **Queries** cho sửa (**Edit**) hoặc xoá.
6. **Export JSONL** thường xuyên (ít nhất cuối mỗi buổi): tải về `search_golden.jsonl`. Công việc cũng được lưu trong
   trình duyệt, nhưng xoá dữ liệu trình duyệt là mất — file export mới là bản chính.
7. Làm tiếp lần sau: **Import** file đã export.

Phím (khi con trỏ không ở ô nhập chữ): `Space` phát / dừng · `←` `→` lùi / tới 1 s (`Shift` 5 s) · `,` `.` lùi /
tới 40 ms · `[` bắt đầu · `]` kết thúc · `Enter` thêm đáp án.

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
