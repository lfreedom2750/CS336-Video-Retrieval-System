---
name: heliosearch-data
description: Use when writing or reviewing HELIOSEARCH code, tests or docs that touch the video data - video_id, collection_group, shot_id, keyframe_id or segment_id formats; timestamps, milliseconds, FPS or frame-to-time conversion; the source manifests of HTV-Dataset-p1 / p2; duplicate, broken or AV1 videos; Zilliz keyframes / segments or Mongo detections fields; merging segment scores per shot (fan-out); or any data quality code Q1-Q12.
---

# HELIOSEARCH data rules

Project skill (P1.9). **Draft:** identifiers and schema follow the direction set on 2026-11-30 (D9, D10) and are
confirmed at P1.8 (ADR-002 Accepted, ADR-003, ADR-004); update this file in the same PR when they change.
`PROJECT_SPEC.md` (3.1–3.5, 4), the ADRs and `docs/data/` win over this skill.

## Where the facts live

| Question | Source |
|---|---|
| What videos exist, their size, duration, FPS, codec | `docs/data/manifest/video_manifest.jsonl` (p1), `docs/data/manifest/p2/video_manifest.jsonl` (p2) |
| Totals per batch, flags, storage estimate | `docs/data/profiling.json` / `.md` (`infra/data/profile_manifest.py`) |
| Meaning of every manifest field | `docs/data/data_dictionary.md` |
| Known data problems and how code must handle them | `docs/data/data_quality.md` (Q1-Q12) |
| Target schema (Zilliz, Mongo, R2, artifacts) | Spec 3.4, 3.5; ADR-002 |
| Why the legacy AIC data is gone | ADR-005 |

Never hard-code a number from these files in code (video count, durations): read the manifest.

## Corpus (fixed, D17)

- 1 478 videos, 324.82 h, 245.15 GB: **p1** = K01-K20 (605 videos, 1080p, 478 AV1 + 127 H.264), **p2** = L21-L30
  (873 videos, 720p, H.264, plus 88 duplicate files). L01-L20 do not exist (Q4).
- No metadata: no channel, air date or programme (Q10). Do not add fields, filters or UI for them.
- Baseline batch: **K01** (31 videos, 9.70 h, 19 AV1 + 12 H.264; ADR-005).

## Identifiers (spec 3.2, D10)

| Name | Format | Example | Rule |
|---|---|---|---|
| `video_id` | `^[KL]\d{2}_V\d{3}$`, the file name without `.mp4` | `K01_V001` | Primary key of a video; unique after de-duplication |
| `collection_group` | text before `_` | `K01` | Zilliz partition key (D9) |
| `shot_id` | `{video_id}_s{n:04d}` | `K01_V001_s0007` | `n` from 1 in time order |
| `keyframe_id` | `{video_id}_{timestamp_ms:09d}` | `K01_V001_000412800` | Built from the frame's own timestamp |
| `segment_id` | `{video_id}_{source}_{start_ms:09d}` | `K01_V001_asr_000012000` | `source` in `asr`, `ocr`, `caption` |

- Folder suffixes in p2 (`Videos_L26_c`, `Videos_L25_a1`) are upload chunks, never part of an id.
- `Vyyy` numbers have gaps (Q3): count videos from the manifest, never from the highest number.

## Time

- Store and pass every time as **integer milliseconds** (`timestamp_ms`, `start_ms`, `end_ms`, `duration_ms`).
- Take a frame's time from its decoded timestamp. When a frame index must become time, use the **exact rational
  `r_frame_rate`** of that video, never the rounded `fps` field and never a batch-wide 25 / 30.
- Keep each video's FPS as measured (owner, 2026-11-30): do not normalise 30000/1001 or 13219/500 (Q6).
- `avg_frame_rate` differs on 138 p1 videos only because of duration rounding; ignore it (Q11).

```python
from fractions import Fraction


def frame_to_ms(frame_index: int, r_frame_rate: str) -> int:
    """Start time of a frame in ms, exact for rational rates such as 30000/1001 (Q6)."""
    rate = Fraction(r_frame_rate)  # "30000/1001" -> Fraction(30000, 1001)
    return round(Fraction(frame_index * 1000) / rate)


# One hour of a 30000/1001 video: exact 3_599_996 ms; rounded 29.97 gives 3_600_000 (4 ms off);
# a wrong batch-wide 30 gives 3_596_400 (3.6 s off), enough to land outside the 2 s scoring window.
assert frame_to_ms(107_892, "30000/1001") == 3_599_996
assert frame_to_ms(250, "25/1") == 10_000
```

## Choosing which videos to process

1. Read the manifests, keep rows with a `video_id`.
2. **Copies (Q2):** same `video_id` and same `sha256` -> keep the first `relative_path` in sorted order, drop the rest
   (`profile_manifest.dedupe`). Same `video_id` with a **different** checksum -> stop and report; never pick one.
3. **Broken videos (Q12):** a manifest row with `error`, or a decode failure during the pipeline -> skip that video,
   log `video_id` + error type, list it in the run report; the rest of the batch continues; load nothing partial.
4. **AV1 (Q5):** check that the decoder reads AV1 on the target machine before a batch run; if not, normalise to
   H.264 in pipeline step 1 (spec 8.8). Portrait clips (Q7) are processed like the others, keeping aspect ratio.

## Grain and fan-out (spec 3.3)

- video 1-n shot; shot 1..2 keyframes; a keyframe belongs to exactly one shot; a segment maps to **0..n** shots by
  time overlap.
- When merging scores per shot, each (shot, branch) takes the **maximum** score of its matching segments. Never sum
  or count them. Required test: returned shots are distinct and no more than the distinct shots matched.

## Where data is stored (ADR-002, spec 3.4)

| Data | Store |
|---|---|
| Image vectors + `objects` / `object_counts` | Zilliz `keyframes` (FLOAT16_VECTOR, partition `collection_group`) |
| ASR / OCR text (BM25 + 512-dim vector) | Zilliz `segments` |
| Bounding boxes | Mongo `detections`, one document per `keyframe_id`; source of truth `detections.parquet` |
| App data (`videos`, `shots`, `pipeline_runs`, ...) | MongoDB Atlas |
| Keyframe images, 480p video, artifacts | R2 (local folder in G2a, ADR-005) |
| Source video | Kaggle datasets, read only |

Loaders are idempotent by key (S14): loading the same artifact twice adds no records.

## Red flags

| You see | Do instead |
|---|---|
| `fps = 25` or `30`, or `row["fps"]` used to convert frames | `Fraction(r_frame_rate)` per video |
| Seconds as float stored or passed between layers | Integer ms |
| Listing files with a glob and using every `.mp4` | Manifest + de-duplication by `video_id` (Q2) |
| `try: ... except: continue` around a video | Skip with a logged error type and a report entry (Q12) |
| Summing branch or segment scores for a shot | Max per (shot, branch) |
| Channel, date or programme fields / filters | Out of scope (D17, Q10) |
| A golden answer copied from system output | Answers are written by a person watching the video (spec 12) |
| An id built from a folder name (`L25_a1`) | `video_id` from the file name only |

## Tools

- `infra/data/video_manifest.py` - ffprobe + sha256 manifest of a dataset (P1.1b; Kaggle notebook
  `notebooks/kaggle/p1_1b_video_manifest.ipynb`).
- `infra/data/profile_manifest.py` - profiling, de-duplication, FPS checks, storage estimate (P1.2).
- `python -m heliosearch_eval.golden_check` - checks `eval/search_golden.jsonl` against the manifests (P1.6).
