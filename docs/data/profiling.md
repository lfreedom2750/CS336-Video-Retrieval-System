# Video manifest profiling (P1.2)

## Inputs

| Name | File | sha256 | Rows |
|---|---|---|---|
| p1 | `docs/data/manifest/video_manifest.jsonl` | `a08b7d7f9116db2c5da79cc60997aa5f497f47979444ff6f4e16594f640fc639` | 605 |
| p2 | `docs/data/manifest/p2/video_manifest.jsonl` | `abffd43b11f8743a1cdf45b9fbaeb3ac02d8183f3e0eb8989211954dd5f500ab` | 961 |
| videos_fps_1.csv | `docs/data/legacy/videos_fps_1.csv` | `e3fe1dae9a49032a76af859f6f448b76c34a7842fd6cabc4f4fcf93d6ed0ba1a` | 1478 |
| videos_fps.csv | `docs/data/legacy/videos_fps.csv` | `85bdf21e0fb71a2dddafed8b00ba2eae720061f8231555d22411b3980166366f` | 726 |

## Datasets (after removing copies)

| Dataset | Files | Videos | Copies | Errors | Hours | GB |
|---|---|---|---|---|---|---|
| p1 | 605 | 605 | 0 | 0 | 194.143 | 162.164 |
| p2 | 961 | 873 | 88 | 0 | 130.675 | 82.984 |

Total: 1478 videos, 324.818 hours, 245.148 GB.

### p1

| Batch | Videos | Hours | GB |
|---|---|---|---|
| K01 | 31 | 9.701 | 10.081 |
| K02 | 31 | 9.025 | 8.874 |
| K03 | 29 | 8.559 | 6.203 |
| K04 | 30 | 9.226 | 6.915 |
| K05 | 31 | 9.124 | 8.236 |
| K06 | 31 | 9.352 | 8.394 |
| K07 | 31 | 9.578 | 9.6 |
| K08 | 30 | 9.854 | 10.119 |
| K09 | 28 | 9.207 | 9.245 |
| K10 | 28 | 9.948 | 9.781 |
| K11 | 31 | 9.975 | 7.321 |
| K12 | 31 | 10.104 | 8.567 |
| K13 | 30 | 9.732 | 7.519 |
| K14 | 30 | 9.918 | 7.833 |
| K15 | 31 | 9.63 | 6.697 |
| K16 | 32 | 10.534 | 7.842 |
| K17 | 30 | 9.739 | 6.522 |
| K18 | 28 | 9.391 | 6.51 |
| K19 | 31 | 11.134 | 8.353 |
| K20 | 31 | 10.411 | 7.553 |

- Duration (min): min 12.8, p5 15.402, median 19.415, p95 22.633, max 24.984
- Codecs: {'av1': 478, 'h264': 127}
- r_frame_rate: {'25/1': 212, '30/1': 393}
- Resolutions: {'1920x1080': 605}
- Numbering gaps: (none)

### p2

| Batch | Videos | Hours | GB |
|---|---|---|---|
| L21 | 29 | 8.87 | 3.379 |
| L22 | 31 | 10.197 | 4.155 |
| L23 | 25 | 2.701 | 2.043 |
| L24 | 43 | 6.15 | 5.796 |
| L25 | 88 | 36.233 | 12.849 |
| L26 | 498 | 43.794 | 34.043 |
| L27 | 16 | 2.62 | 2.54 |
| L28 | 24 | 7.581 | 7.274 |
| L29 | 23 | 6.842 | 6.767 |
| L30 | 96 | 5.688 | 4.137 |

- Duration (min): min 0.543, p5 3.109, median 5.392, p95 23.875, max 45.579
- Codecs: {'h264': 873}
- r_frame_rate: {'13219/500': 1, '25/1': 781, '30/1': 61, '30000/1001': 30}
- Resolutions: {'1280x720': 869, '720x1280': 4}
- Numbering gaps: {'L21': [4, 20], 'L24': [1, 34], 'L26': [417]}

## Flags

- Probe errors: (none)
- Names outside the convention: (none)
- Copies (same video_id and checksum): 88 files of 88 videos
- Same video_id, different checksum: (none)
- No audio: (none)
- Portrait: `L24_V040`, `L24_V041`, `L24_V044`, `L24_V045`
- Shorter than 60 s: `L24_V040`, `L24_V041`, `L24_V044`, `L24_V045`
- Non-standard frame rate: `L24_V044`
- Frames / duration off by more than 1.0 %: (none)

## Legacy FPS files

| File | Rows | In manifest | Missing by batch | FPS mismatches |
|---|---|---|---|---|
| `videos_fps_1.csv` | 1478 | 1478 | (none) | 0 |
| `videos_fps.csv` | 726 | 128 | {'L01': 31, 'L02': 31, 'L03': 30, 'L04': 30, 'L05': 31, 'L06': 31, 'L07': 31, 'L08': 30, 'L09': 29, 'L10': 29, 'L11': 30, 'L12': 30, 'L13': 30, 'L14': 27, 'L15': 31, 'L16': 31, 'L17': 28, 'L18': 29, 'L19': 30, 'L20': 29} | 0 |

- Overlap: {'videos_fps_1.csv & videos_fps.csv': 128}
- Videos in no FPS file: 0

## Storage estimate (raw size, no index overhead)

| Scenario | Keyframes | ASR segments | OCR segments | Keyframes GB | Segments GB | Total GB |
|---|---|---|---|---|---|---|
| low | 194891 | 77956 | 58467 | 0.358 | 0.273 | 0.631 |
| high | 584672 | 233869 | 584672 | 1.522 | 1.637 | 3.159 |

Assumptions: `{"keyframes_per_min": {"low": 10, "high": 30}, "image_vec_bytes": {"low": 1536, "high": 2304}, "keyframe_scalar_bytes": 300, "asr_segment_seconds": {"low": 15, "high": 5}, "ocr_segments_per_keyframe": {"low": 0.3, "high": 1.0}, "segment_bytes": 2000}`
