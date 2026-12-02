# scripts/

Script chạy tay, không thuộc ứng dụng nào (không import `heliosearch_*`, test ở `tests/scripts/`).

| Script | Việc | Ví dụ |
|---|---|---|
| `data/video_manifest.py` | Lập manifest video gốc bằng ffprobe (P1.1b) | Notebook `notebooks/kaggle/p1_1b_video_manifest.ipynb` |
| `data/profile_manifest.py` | Profiling manifest + bảng FPS cũ (P1.2) | `uv run python scripts/data/profile_manifest.py --help` |
| `checks/db_permissions.py` | Kiểm user CSDL phục vụ chỉ đọc (P0.10); CI chạy, bỏ qua khi thiếu bí mật | `uv run --env-file .env python scripts/checks/db_permissions.py` |
