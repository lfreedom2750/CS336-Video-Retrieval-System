# ADR-004: Định nghĩa chỉ số đánh giá tìm kiếm

## Status
Proposed — chờ chủ dự án duyệt ở P1.8 (cổng G1). Hướng đã chốt 2026-11-30 (D14); ngưỡng hiệu chỉnh sau baseline.

## Date
2026-12-01

## Context
- Spec 4 định nghĩa Hit, Recall@K, MRR, độ trễ; spec 2.5 đặt M1 (Recall@20 ≥ 0,8, MRR ≥ 0,5) và M2 (p95 ≤ 2 s).
- Bộ chấm P1.7 (`eval/heliosearch_eval/search.py`) đã cài theo spec 4, viết độc lập với code hệ thống, 31 test trên
  fixture tính tay; còn 3 điểm chờ chốt: cách chấm truy vấn `no_answer`, cách tính phân vị, cách so kết quả dạng shot.
- Bộ vàng do người gán khi xem video (spec 12); v0 trên lô K01 (ADR-005), chủ dự án gán sau.
- Baseline G2a trả keyframe (một thời điểm); từ G2c trả shot (một khoảng).

## Decision

1. **Hit:** kết quả đúng khi cùng `video_id` với một đáp án và `time_ms` của kết quả nằm trong
   `[start_ms − τ, end_ms + τ]`, **τ = 2 000 ms**.
2. **Thời điểm của kết quả (`time_ms`):** keyframe → `timestamp_ms`; shot → `timestamp_ms` của keyframe đại diện
   có điểm cao nhất trong shot (hệ thống ghi nó vào kết quả). Không so theo chồng lấn khoảng shot – đáp án.
3. **Recall@K**, K ∈ {1, 5, 20, 100}: tỉ lệ truy vấn có đáp án có ít nhất một hit trong top K; nhiều đáp án → trúng
   một là đủ. **MRR:** trung bình 1 / hạng hit đầu tiên, 0 nếu không có trong top 100.
4. **Truy vấn `no_answer`:** không tính vào Recall / MRR; báo số lượng riêng. Khi hệ thống có điểm tin cậy (G2c), thêm
   chỉ số **từ chối đúng** = tỉ lệ `no_answer` mà điểm top 1 dưới ngưỡng; ngưỡng chọn trên tập phát triển, không trên
   bộ vàng. Cho tới lúc đó chỉ đếm.
5. **Độ trễ:** thời gian server (nhận request → byte cuối), bỏ 3 lần chạy đầu (nóng máy), p50 / p95 / max theo **nội
   suy tuyến tính** giữa hai hạng gần nhất (như `statistics.quantiles(method="inclusive")`); báo kèm số lần chạy.
6. **So hai phương án:** cùng bộ vàng, cùng dữ liệu, cùng máy; cần ≥ 100 truy vấn có đáp án; chênh Recall@20 < 0,03
   coi là ngang nhau. Phần không tất định chạy lại ≥ 3 lần.
7. **Ngưỡng M1 / M2** giữ như spec 2.5 làm mục tiêu; hiệu chỉnh **một lần** sau baseline (P2a.11) bằng ADR mới, không
   sửa theo từng lần chạy.
8. Báo cáo ghi: sha256 bộ vàng + file kết quả, commit, phiên bản model / dữ liệu, τ, K, số truy vấn theo loại.

## Alternatives considered
- **Hit theo chồng lấn khoảng shot – đáp án:** công bằng hơn với shot dài nhưng thưởng shot càng dài càng dễ trúng;
  khác cách đo keyframe ở baseline → hai giai đoạn không so được; loại.
- **τ = 0 hoặc 5 s:** 0 phạt sai lệch vài trăm ms do chọn keyframe; 5 s chấp nhận cảnh kề không liên quan (shot tin
  tức thường 2–6 s); 2 s là mức giữa.
- **nDCG:** cần mức liên quan nhiều bậc; bộ vàng chỉ có đúng / sai; loại.
- **Phân vị nearest-rank:** nhảy bậc với mẫu nhỏ (50–100 truy vấn); nội suy ổn định hơn.
- **Chấm `no_answer` ngay bằng "top 1 rỗng":** hệ thống tìm vector luôn trả kết quả → luôn sai, vô nghĩa khi chưa có
  điểm tin cậy; hoãn tới G2c.

## Consequences
- Bộ chấm P1.7 khớp các mục 1, 3, 5, 8; mục 2 là việc của hệ thống (ghi `time_ms` của keyframe tốt nhất). Mục 4
  (từ chối đúng) thêm vào bộ chấm ở G2c.
- Baseline và mọi so sánh về sau dùng cùng định nghĩa; đổi định nghĩa → ADR mới và chấm lại cả baseline.
- Với bộ v0 (~50 truy vấn), chỉ báo số; kết luận "tốt hơn / kém hơn" chỉ khi bộ đạt ≥ 100 truy vấn (P2c.4).
