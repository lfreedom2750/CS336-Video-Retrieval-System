# Kết quả chạy pipeline

Mỗi lần chạy một thư mục: `summary.json` / `summary.md` (lệnh `summarize`), `env.json` (commit, GPU, phiên bản gói),
`report.json` (video xong / lỗi / bỏ qua). Log JSON và artifact **không** đưa vào git — để ở
`D:/heliosearch-data/runs/<lần chạy>/` và `D:/heliosearch-data/artifacts/`.

| Thư mục | Ngày | Phạm vi | Máy | Ghi chú |
|---|---|---|---|---|
| `k01-smoke/` | 2026-12-01 | K01_V001, K01_V002 (35,5 phút, cả hai H.264) | Kaggle, Tesla T4, Python 3.13, torch 2.11 cu130 | Chạy thử `LIMIT = 2`, commit `6eff653`; 0 lỗi |
