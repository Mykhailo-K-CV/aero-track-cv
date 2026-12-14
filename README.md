# aero-track-cv

Low-latency aerial (UAV/UGV) perception, multi-object tracking, and angular targeting pipeline in pure Python (`>= 3.12`).

Built for small, long-range targets under camera ego-motion, `aero-track-cv` separates zero-I/O domain math from runtime infrastructure and runs natively in a local Python `.venv` without Docker.

### Key Capabilities & Verified Highlights

- **Adaptive Small-Target Detection:** Combines Full-Frame, Static Overlapping Grid, and Adaptive Keyframe + Kalman ROI Tiling with vectorized NMS / Weighted Boxes Fusion (WBF). On UAVDT validation (`1,299` images, `20,813` GT), adaptive tiling lifts `mAP@50` by **+0.0365** (`0.3834 -> 0.4199`), `AP_medium` by **+0.1333** (`0.2100 -> 0.3433`), and `AR_300` by **+27% relative** (`0.3637 -> 0.4628`) while averaging only **1.1 tiles/frame** at runtime (`27.4 FPS` CPU ONNX FP32 vs. `11.7 FPS` static tiling).
- **Ego-Motion Compensated Tracking & Exact Camera Geometry:** Pairs sparse Lucas-Kanade + RANSAC partial-affine Global Motion Compensation (GMC, with track-box and OSD masking) with an 8-state Constant Velocity Kalman Filter (dynamic `dt`, Joseph-form covariance update, `N`-step trajectory rollout) and 2-stage ByteTrack association. Target centers and 10-step forecasts are undistorted through full camera intrinsics `K` and distortion `D` (Brown-Conrady pinhole or equidistant fisheye) into boresight `(yaw_deg, pitch_deg)` angles.
- **Leakage-Free Aerial Fine-Tuning & Visual Diagnostics:** Sequence-grouped dataset preparation (`0` cross-split sequence leakage, neutral grey `114` ignored-region masking), custom aerial Albumentations training (`uavdt_tuned` improves unseen `test` split `F1` from `0.814` to `0.833` and boosts small-target wins `F1` from `0.587` to `0.800`), offline error-mode inspection (`aero-track inspect`), and a real-time multi-model comparison player (`aero-track live-compare`, reaching **106.1 FPS** on RTX 5070).
- **Low-Overhead Edge Runtime:** Threaded drop-oldest `LatestFrameBuffer` (non-blocking producer), per-stage `mean / p50 / p95 / p99` latency profiling, and streaming JSONL telemetry. Non-detection pipeline stages (`gmc`, `roi_predict`, `plan`, `fuse`, `track`, `geometry`, `viz`) total **~9.2 ms/frame** on CPU.

---

## System Architecture

```mermaid
flowchart LR
    A["Video / Stream / Sequence<br/>LatestFrameBuffer (drop-oldest)"] --> B["Global Motion Compensation<br/>Sparse LK + RANSAC Partial-Affine<br/>(track-box & OSD masking)"]
    B --> C["Adaptive Tile Planner<br/>Full / Static Grid / Keyframe + Kalman ROI"]
    C --> D["Batched Detector<br/>ONNX Runtime (FP32/FP16/INT8)<br/>or PyTorch (Ultralytics)"]
    D --> E["Tile Back-Projection & Fusion<br/>Edge Filter + Vectorized NMS / WBF"]
    E --> F["8D CV Kalman + 2-Stage ByteTrack<br/>GMC Prior Warp + Dynamic dt"]
    F -. "Predicted ROIs" .-> C
    F -. "Active Boxes Mask" .-> B
    F --> G["Camera Geometry (K, D)<br/>Undistort -> (yaw_deg, pitch_deg)<br/>+ N-Step Trajectory Forecast"]
    G --> H["Outputs<br/>JSONL Telemetry & HUD Overlay"]
```

### Repository Structure

```text
aero-track-cv/
├── configs/
│   ├── camera_intrinsics.yaml   # Calibrated K, D (pinhole or fisheye)
│   ├── default.yaml             # Standard FP32 full-frame pipeline config
│   ├── adaptive_edge.yaml       # Edge adaptive keyframe/ROI + drop-oldest realtime profile
│   └── train.yaml               # Reproducible baseline vs. tuned YOLO training config
├── data/
│   ├── README.md                # Expected raw folder trees for UAVDT & VisDrone
│   ├── raw/                     # Gitignored raw archives (uavdt/, visdrone_det/, visdrone_mot/)
│   └── processed/               # Gitignored sequence-grouped YOLO splits + ignore sidecars
├── src/aero_track/
│   ├── domain/                  # Pure domain & math (zero I/O)
│   │   ├── types.py             # @dataclass(slots=True) DTOs: FramePacket, Detections, TrackState, TelemetryRecord
│   │   ├── boxes.py             # Vectorized IoU, box transforms, buffered expansion, ignore filtering
│   │   ├── config.py            # Strict Pydantic v2 YAML schemas & config inheritance loader
│   │   ├── interfaces.py        # typing.Protocol contracts: Detector, TilePlanner, FusionStrategy, MotionEstimator, Tracker
│   │   └── geometry.py          # Exact K/D undistortPoints -> (yaw_deg, pitch_deg) & inverse projection
│   ├── detection/
│   │   ├── onnx_detector.py     # Dynamic/static-batch ONNX Runtime wrapper + letterbox + warmup
│   │   ├── torch_detector.py    # Ultralytics PyTorch detector implementing Detector
│   │   ├── tiler.py             # FullFramePlanner, StaticTilePlanner, AdaptiveTilePlanner
│   │   ├── fusion.py            # Vectorized class-aware NMS & Weighted Boxes Fusion (WBF)
│   │   ├── engine.py            # Plan -> crop -> batch detect -> back-project -> fuse
│   │   └── export.py            # PyTorch -> ONNX FP32 -> FP16 / static INT8 QDQ
│   ├── tracking/
│   │   ├── kalman.py            # 8D Constant Velocity KF with dynamic dt, GMC warp & N-step rollout
│   │   ├── gmc.py               # Sparse LK (with FB check) + RANSAC estimateAffinePartial2D
│   │   └── bytetrack.py         # 2-stage high/low-conf association + GMC prior state warp
│   ├── runtime/
│   │   ├── capture.py           # Threaded LatestFrameBuffer (drop-oldest) & deterministic offline reader
│   │   ├── profiler.py          # Rolling context-manager stage timers -> mean, p50, p95, p99, FPS
│   │   ├── telemetry.py         # Streaming JSONL writer
│   │   └── pipeline.py          # End-to-end stream orchestrator
│   ├── viz/
│   │   ├── overlay.py           # HUD: bboxes, track_id, tail, forecast vector, yaw/pitch, latency panel
│   │   ├── inspector.py         # Offline GT error-mode inspector (TP/FP/FN/CLS_ERR, ClassRemapDetector)
│   │   └── live_compare.py      # Real-time 1–3 model comparison player (side-by-side & diff) with ring buffer
│   └── cli.py                   # Typer CLI: run, train, benchmark, export, prepare-data, eval, inspect, live-compare
├── training/
│   ├── prepare_dataset.py       # VisDrone (DET/VID/MOT) & UAVDT -> YOLO (sequence split, stride, ignore masking)
│   ├── augmentations.py         # Aerial Albumentations (blur, photometric, noise, JPEG; BboxParams 0.3 / 16)
│   ├── train.py                 # Pre-flight validator, baseline vs. tuned trainer, weights & run_summary.json
│   └── evaluate.py              # COCO mAP@50, mAP@50:95, AP_small + PR-curve optimal F1/F2 thresholds
├── benchmarks/
│   └── run_matrix.py            # Matrix runner: {full, static, adaptive} x {PyTorch, ONNX FP32/FP16/INT8}
├── weights/                     # Gitignored trained .pt and exported .onnx artifacts
├── runs/                        # Gitignored training logs, inspection exports, HUD videos, telemetry
├── tests/                       # Unit + headless E2E pytest suite
└── pyproject.toml
```

---

## Installation & Environment Setup

`aero-track-cv` is designed for native local Python execution (no Docker containers required). Requires **Python 3.12+**.

### Windows PowerShell (`.venv`)

```powershell
# 1. Create and activate local virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install core package + dev & ONNX export tools
python -m pip install --upgrade pip
pip install -e ".[dev,onnx-tools]"

# 3. For GPU training & PyTorch inference (NVIDIA RTX 50-series / CUDA 12.8):
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[train]"

# Optional: GPU execution provider for ONNX Runtime
# pip install -e ".[gpu]"
```

All dataset raw/processed files (`data/raw/**`, `data/processed/**`), weights (`weights/*.pt`, `weights/*.onnx`), and run outputs (`runs/**`) are excluded in `.gitignore`. See [`data/README.md`](data/README.md) for the exact folder layout expected for UAVDT and VisDrone archives.

---

## End-to-End CLI Workflows

Every path, camera matrix, model weight, and threshold is injected via validated Pydantic v2 YAML configs (`configs/`) and Typer CLI options. Run `aero-track --help` to inspect all 8 subcommands.

### 1. Prepare Dataset (`prepare-data`)

Splits strictly by video sequence ID (`assert_no_leakage`), subsamples frames within each sequence via `--stride`, masks ignored regions with neutral grey (`114`), and writes ignore sidecars for evaluation.

```powershell
# UAVDT (outputs data/processed/uavdt/dataset.yaml + splits.json)
aero-track prepare-data `
  --dataset uavdt `
  --root data/raw/uavdt `
  --out data/processed/uavdt `
  --stride 5 --val-frac 0.15 --test-frac 0.15

# VisDrone (DET or VID/MOT)
aero-track prepare-data `
  --dataset visdrone `
  --root data/raw/visdrone_mot `
  --out data/processed/visdrone_mot `
  --stride 5 --val-frac 0.15 --test-frac 0.15
```

### 2. Train Baseline vs. Tuned Models (`train`)

Includes pre-flight dataset and CUDA validation (`--check-only`), injects `training/augmentations.py` directly into Ultralytics's train dataset in `tuned` mode via a Windows-picklable transform hook, copies `best.pt` to `weights/<name>_best.pt`, and writes `run_summary.json`.

```powershell
# Pre-flight validation (verifies dataset.yaml, labels, class IDs, GPU & CUDA)
aero-track train --config configs/train.yaml --data data/processed/uavdt/dataset.yaml --check-only

# Baseline run (standard Ultralytics defaults)
aero-track train `
  --config configs/train.yaml `
  --mode baseline `
  --data data/processed/uavdt/dataset.yaml `
  --model yolo11s.pt `
  --epochs 30 --imgsz 640 --batch 16 --workers 4 --device 0 `
  --name uavdt_baseline

# Tuned run (injects custom aerial Albumentations on train split only)
aero-track train `
  --config configs/train.yaml `
  --mode tuned `
  --data data/processed/uavdt/dataset.yaml `
  --model yolo11s.pt `
  --epochs 40 --imgsz 640 --batch 16 --workers 4 --device 0 `
  --name uavdt_tuned
```

### 3. Export ONNX & Evaluate COCO Metrics (`export`, `eval`)

Exports dynamic-batch ONNX FP32 and optional FP16 / static INT8 QDQ graphs, then evaluates COCO `mAP@50`, `mAP@50:95` (`maxDets=300`), `AP_small`, `AP_medium`, `AR_300`, and PR-curve optimal `F1`/`F2` confidence thresholds (honoring ignored regions).

```powershell
# Export FP32, FP16, and static INT8 QDQ
aero-track export `
  --weights weights/uavdt_tuned_best.pt `
  --out-dir weights `
  --precisions fp32 --precisions fp16 --precisions int8 `
  --imgsz 640 `
  --calib-dir data/processed/uavdt/images/train `
  --calib-crop 640

# Evaluate ONNX FP32 in full vs. adaptive tiling mode on validation split
aero-track eval `
  --dataset-dir data/processed/uavdt `
  --config configs/default.yaml `
  --model weights/uavdt_tuned_best_fp32.onnx `
  --mode adaptive --split val `
  --out runs/eval_tuned_fp32_adaptive.json
```

### 4. Run Detection, Tracking, Geometry & Telemetry (`run`)

Use `--offline` for lossless deterministic video processing or `--realtime` to enable the threaded drop-oldest `LatestFrameBuffer` simulating a live sensor stream.

```powershell
# Offline lossless run with HUD overlay video + JSONL telemetry
aero-track run `
  --config configs/default.yaml `
  --source runs/uavdt_m0101.mp4 `
  --model weights/uavdt_tuned_best_fp32.onnx `
  --mode adaptive `
  --video-out runs/uavdt_m0101_hud.mp4 `
  --telemetry-out runs/uavdt_m0101_telemetry.jsonl `
  --offline

# Live drop-oldest edge profile (camera index, RTSP URL, or paced file)
aero-track run `
  --config configs/adaptive_edge.yaml `
  --source 0 `
  --model weights/uavdt_tuned_best_fp32.onnx `
  --realtime --display
```

### 5. Offline Visual Error-Mode Inspection (`inspect`)

Matches predictions against Ground Truth per image into `TP` (green), `CLS_ERR` (cyan), `FP` (orange), and `FN` (red dashed), supports COCO size filtering (`--size small|medium|large`), frame-level failure mining (`--filter-case`), UAVDT scene attributes (`--scene-attr night|fog|low-alt`), automatic class remapping for raw COCO weights (`yolo11s.pt`), and split-screen or diff video export.

```powershell
# Mine top-25 small-target wins of tuned vs. baseline on unseen test split + export MP4
aero-track inspect `
  --model weights/uavdt_tuned_best.pt `
  --baseline-model weights/uavdt_baseline_best.pt `
  --dataset-dir data/processed/uavdt `
  --split test --mode adaptive --conf 0.40 --iou 0.50 `
  --size small --filter-case tuned_wins --sort-by tuned_gain --limit 25 `
  --layout side-by-side `
  --out-dir runs/inspect_small_wins `
  --video-out runs/inspect_small_wins/small_wins.mp4 `
  --device 0

# Inspect class confusions (e.g., truck vs. bus) in diff layout
aero-track inspect `
  --model weights/uavdt_tuned_best.pt `
  --baseline-model weights/uavdt_baseline_best.pt `
  --dataset-dir data/processed/uavdt `
  --split test --filter-case class_confusion --layout diff `
  --out-dir runs/inspect_cls_err --interactive --device 0
```

### 6. Real-Time Multi-Model Comparison Player (`live-compare`)

Plays video files, live streams, or dataset image sequences directly (with optional live GT `TP/FP/FN/CLS_ERR` sync and `--with-tracking` per panel) comparing up to 3 models (`pretrained`, `baseline`, `tuned`) in `side-by-side` or `diff` view.

```powershell
# 1. Side-by-side (baseline vs. tuned) directly on test sequence M1301 with live GT overlay
aero-track live-compare `
  --model weights/uavdt_tuned_best.pt `
  --baseline-model weights/uavdt_baseline_best.pt `
  --dataset-dir data/processed/uavdt --seq M1301 `
  --mode adaptive --view side-by-side --conf 0.40 --loop --device 0

# 2. Live diff mode on MP4 (Tuned Gained = bright green, Shared = white/blue, Lost = magenta)
aero-track live-compare `
  --source runs/test_m1301.mp4 `
  --model weights/uavdt_tuned_best.pt `
  --baseline-model weights/uavdt_baseline_best.pt `
  --mode adaptive --view diff --conf 0.40 --loop --device 0

# 3. 3-way 2x2 comparison (pretrained yolo11s.pt vs. baseline vs. tuned) on M0401
aero-track live-compare `
  --pretrained-model yolo11s.pt `
  --baseline-model weights/uavdt_baseline_best.pt `
  --model weights/uavdt_tuned_best.pt `
  --dataset-dir data/processed/uavdt --seq M0401 `
  --mode adaptive --view side-by-side --conf 0.40 --max-width 1600 --loop --device 0
```

#### Interactive `live-compare` Keyboard Controls

| Key | Action |
|---|---|
| `Space` | Pause / Resume playback |
| `d` / `Right Arrow` | Step forward 1 frame (when paused; fetches next frame at buffer end) |
| `a` / `Left Arrow` | Step backward 1 frame through the 150-frame rolling ring buffer (when paused) |
| `m` | Cycle view mode (`side-by-side` <-> `diff`) in real time |
| `c` / `v` | Increase / decrease confidence threshold by `±0.05` on the fly (`[0.05, 0.95]`) |
| `t` | Cycle tiling mode (`full` -> `static` -> `adaptive`) live |
| `g` | Toggle Ground Truth & `FN` boxes (when `--dataset-dir` + `--seq` is loaded) |
| `s` | Save current comparison canvas PNG + JSON snapshot to `--out-dir/snapshots/` |
| `r` | Toggle MP4 recording of the live HUD stream to `--video-out` |
| `q` / `Esc` | Quit cleanly and print session summary (`avg FPS`, `p95 ms`, `dets`, `TP/FP/FN/P/R/F1`) |

### 7. Benchmark Matrix (`benchmark` / `benchmarks/run_matrix.py`)

Benchmarks `{full, static, adaptive}` across PyTorch and ONNX `FP32 / FP16 / INT8` backends over identical frames, outputting both JSON and Markdown tables.

```powershell
aero-track benchmark `
  --config configs/default.yaml `
  --source runs/uavdt_m0101.mp4 `
  --model fp32=weights/uavdt_tuned_best_fp32.onnx `
  --model fp16=weights/uavdt_tuned_best_fp16.onnx `
  --model int8=weights/uavdt_tuned_best_int8.onnx `
  --frames 120 --warmup 5 `
  --out runs/matrix_uavdt.json
```

---

## Experimental Results & Engineering Trade-offs

All measurements below were collected on the prepared **UAVDT** benchmark (`3` classes: `car`, `truck`, `bus`; `1024x540` video resolution).

### 1. Dataset Preparation (`UAVDT`, `stride=5`, Sequence-Grouped)

| Split | Sequences | Images | Labeled Boxes | Cross-Split Leakage |
|---|---:|---:|---:|---:|
| `train` | 34 | 5,591 | 116,650 | 0 |
| `val` | 9 | 1,299 | 20,813 | 0 |
| `test` | 7 | 1,275 | 15,871 | 0 |
| **Total** | **50** | **8,165** | **153,334** | **0** |

- **6,032** images contained UAVDT ignored regions and were masked with neutral grey (`114`) prior to training and evaluation.

### 2. Model Training (`YOLO11s`, `imgsz=640`, NVIDIA RTX 5070, CUDA 12.8)

| Run | Epochs | Augmentations | Box P | Box R | mAP@50 | mAP@50:95 | `car` mAP@50 | `bus` mAP@50 | `truck` mAP@50 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `uavdt_baseline` | 30 | Ultralytics defaults | 0.451 | 0.470 | 0.432 | 0.273 | 0.754 | 0.456 | 0.086 |
| `uavdt_tuned` | 40 | Custom aerial Albumentations | **0.492** | **0.479** | **0.442** | **0.296** | — | **0.520** | — |

- Aerial Albumentations (motion blur, brightness/contrast/gamma shifts, Gaussian noise, JPEG compression, `BboxParams(min_visibility=0.3, min_area=16)`) improved overall `mAP@50:95` by **+0.023** and lifted `bus` `mAP@50` from `0.456` to `0.520`.

### 3. ONNX FP32 COCO Evaluation (`uavdt_tuned_best_fp32.onnx`, 1,299 Val Images, 20,813 GT)

| Tiling Mode | mAP@50 | mAP@50:95 | AP_small | AP_medium | AR_300 | Opt. F1 (`conf` / `P` / `R`) | Opt. F2 (`conf` / `P` / `R`) |
|---|---:|---:|---:|---:|---:|---|---|
| `full` | 0.3834 | 0.2546 | 0.1383 | 0.2100 | 0.3637 | `0.225` / `0.757` / `0.767` | `0.065` / `0.689` / `0.807` |
| `adaptive` | **0.4199** (`+0.0365`) | **0.2816** (`+0.0270`) | **0.1443** | **0.3433** (`+0.1333`) | **0.4628** (`+27% rel`) | `0.418` / `0.757` / `0.801` | `0.174` / `0.683` / `0.845` |

### 4. Unseen `test` Split Visual Inspection & Real-Time GPU Playback (`adaptive`, `conf=0.40`, `IoU=0.50`)

| Benchmark Subset | Model | TP | FP | FN | CLS_ERR | Precision | Recall | F1 | Runtime (RTX 5070) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Full `test` split (`1,275` imgs, `15,871` GT) | `baseline` | 12,935 | 2,807 | 2,772 | 164 | 0.813 | 0.815 | 0.814 | — |
| Full `test` split (`1,275` imgs, `15,871` GT) | `tuned` | **13,746** | 3,230 | **1,986** | **139** | 0.803 | **0.866** | **0.833** | — |
| Top-25 Small-Target Wins (`--size small`) | `baseline` | 267 | 13 | 363 | — | — | 0.424 | 0.587 | — |
| Top-25 Small-Target Wins (`--size small`) | `tuned` | **456** (`+194/-5`, net `+189`) | 52 | **172** | — | — | **0.724** | **0.800** | — |
| Live Playback `M1301` (`live-compare`, `--device 0`) | `baseline` | 6,659 | — | — | 155 | — | — | 0.826 | `94.4 FPS` (`10.6 ms` mean / `16.6 ms` p95) |
| Live Playback `M1301` (`live-compare`, `--device 0`) | `tuned` | **7,048** | — | — | **127** | — | — | **0.850** | **`106.1 FPS`** (`9.4 ms` mean / `14.6 ms` p95) |

### 5. Runtime Latency & Quantization Matrix (`1024x540`, ONNX Runtime CPU)

| Backend | Strategy | Avg Tiles | Avg Dets | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | `full` | 1.0 | 25.1 | 32.3 | 33.0 | 36.2 | 36.9 | 31.0 |
| `fp32` | `static` | 3.0 | 30.5 | 85.4 | 85.6 | 95.4 | 96.4 | 11.7 |
| `fp32` | `adaptive` | 1.1 | 25.5 | 36.5 | 34.1 | 81.1 | 87.3 | 27.4 |
| `fp16` | `full` | 1.0 | 25.1 | 31.7 | 32.5 | 35.6 | 37.2 | 31.5 |
| `fp16` | `static` | 3.0 | 30.5 | 82.2 | 81.6 | 92.8 | 94.2 | 12.2 |
| `fp16` | `adaptive` | 1.1 | 25.5 | 36.4 | 33.9 | 76.9 | 93.7 | 27.5 |
| `int8` (QDQ) | `full` | 1.0 | **0.0** | 19.4 | 19.1 | 21.8 | 24.0 | 51.5 |
| `int8` (QDQ) | `static` | 3.0 | **0.0** | 47.0 | 46.4 | 52.7 | 54.1 | 21.3 |
| `int8` (QDQ) | `adaptive` | 1.1 | **0.0** | 21.9 | 19.9 | 43.9 | 49.3 | 45.6 |

### 6. End-to-End Pipeline Stage Profiling (`150` Frames, `M0101`, `adaptive`, ONNX Runtime CPU)

- **Throughput:** `0` dropped frames | **23.0 effective FPS** (`25.9` processing FPS)
- **End-to-End Frame Latency:** `38.62 ms` mean | `35.85 ms` p50 | `80.69 ms` p95 | `96.72 ms` p99

| Stage | Mean (ms) | Role |
|---|---:|---|
| `detect` | ~29.40 | Batched ONNX Runtime inference (`fp32`, adaptive tiles) |
| `gmc` | 2.89 | Sparse Lucas-Kanade + RANSAC partial-affine ego-motion |
| `track` | 2.41 | 8D CV Kalman predict/update + 2-stage ByteTrack association |
| `viz` | 1.86 | HUD boxes, tails, forecast vectors, crosshair, latency panel |
| `roi_predict` | 1.11 | Non-mutating Kalman ROI projection for adaptive tiling |
| `fuse` | 0.51 | Tile-to-frame back-projection + vectorized NMS/WBF |
| `geometry` | 0.29 | Exact `K`/`D` undistortion to `(yaw_deg, pitch_deg)` + forecast angles |
| `plan` | 0.15 | Adaptive keyframe / ROI window layout & zero-copy cropping |
| **Non-detection overhead** | **~9.22** | Total tracking + GMC + geometry + fusion + HUD overhead |

### Engineering Takeaways

1. **Adaptive Tiling `mean` vs. `p95` Trade-off:** `adaptive` achieves near-`full` average latency (`36.5 ms` vs. `32.3 ms`, `1.1` avg tiles) while recovering small/medium targets (`+0.0365` `mAP@50`, `+27%` relative `AR_300`). Its higher `p95` (`81.1 ms`) is structural and expected: periodic full-grid keyframes (`keyframe_interval`) execute a 3-tile discovery pass while inter-frames run cheap ROI crops. On real-time streams, the drop-oldest `LatestFrameBuffer` absorbs keyframe spikes without accumulating frame lag.
2. **Class Imbalance (`car` vs. `truck` / `bus`):** UAVDT is heavily skewed toward `car` (`mAP@50 = 0.754`) while `truck` (`0.086`) suffers from extreme scarcity and visual overlap with `bus` / large SUVs from high-altitude nadir views. Aerial augmentations reduced cross-class confusions on `test` (`CLS_ERR: 164 -> 139`, and `155 -> 127` on `M1301`) and lifted `bus` `mAP@50` (`0.456 -> 0.520`), while `aero-track inspect --filter-case class_confusion` pinpoints remaining `truck <-> bus` failure modes for targeted data curation.
3. **INT8 Post-Training Quantization (QDQ) Finding:** Static MinMax INT8 quantization of the entire YOLO11s graph delivers a ~1.7x CPU speedup (`32.3 ms -> 19.4 ms`), but collapses output accuracy (`0.0` detections) because the Distribution Focal Loss (DFL) / bounding-box regression head is highly sensitive to 8-bit activation clipping. Keeping `fp32` (or FP16 on CUDA/TensorRT GPUs, since x86 CPUs lack native FP16 throughput gains) is selected for production inference; recovering INT8 accuracy requires excluding the detection head nodes (`nodes_to_exclude`) or Quantization-Aware Training (QAT).

---

## JSONL Telemetry Schema

`JsonlTelemetryWriter` streams one compact JSON object per line (`runs/*_telemetry.jsonl`) with strict RFC-8259 numbers (`NaN` serialized as `null`). Example record from `runs/uavdt_m0101_telemetry.jsonl` (single confirmed track shown):

```json
{
  "frame_id": 10,
  "capture_ts_ns": 333333333,
  "process_ts_ns": 329014734000000,
  "process_ms": 34.803,
  "e2e_latency_ms": null,
  "dropped_frames": 0,
  "n_tiles": 1,
  "n_detections": 25,
  "stage_ms": {
    "gmc": 2.765,
    "roi_predict": 0.862,
    "plan": 0.125,
    "detect": 26.511,
    "fuse": 0.429,
    "track": 2.094,
    "geometry": 0.276,
    "viz": 1.694,
    "total": 34.803
  },
  "motion": {
    "valid": true,
    "dx": -0.1172,
    "dy": 0.2647,
    "rot_deg": 0.0018,
    "scale": 1.0007,
    "n_inliers": 291
  },
  "tracks": [
    {
      "track_id": 1,
      "class_id": 0,
      "score": 0.8815,
      "status": "confirmed",
      "box_xyxy": [545.88, 281.14, 577.32, 315.07],
      "velocity_px_s": [-2.32, 2.76],
      "yaw_deg": -20.8992,
      "pitch_deg": 12.2265,
      "time_since_update": 0,
      "forecast": {
        "centers_px": [
          [561.52, 298.19], [561.44, 298.29], [561.37, 298.38], [561.29, 298.47],
          [561.21, 298.56], [561.14, 298.65], [561.06, 298.75], [560.98, 298.84],
          [560.90, 298.93], [560.83, 299.02]
        ],
        "yaw_deg": [
          -20.903, -20.9067, -20.9104, -20.9142, -20.9179,
          -20.9217, -20.9254, -20.9291, -20.9329, -20.9366
        ],
        "pitch_deg": [
          12.2218, 12.217, 12.2122, 12.2074, 12.2026,
          12.1978, 12.1931, 12.1883, 12.1835, 12.1787
        ]
      }
    }
  ]
}
```

- `e2e_latency_ms`: populated in `--realtime` live mode (`process_ts_ns - capture_ts_ns`), `null` in deterministic `--offline` mode.
- `motion`: 2D similarity estimate (`dx`, `dy`, `rot_deg`, `scale`, RANSAC `n_inliers`) mapping previous-frame pixels to current-frame pixels.
- `tracks[].yaw_deg`, `pitch_deg`: exact boresight angular offsets (`yaw > 0` right, `pitch > 0` up) computed via `CameraModel.pixels_to_angles`, plus a 10-step constant-velocity `forecast` in both pixel and angular coordinates.

---

## Testing & Code Quality

All core domain math, tiling, fusion, Kalman/ByteTrack tracking, GMC masking, drop-oldest capture, dataset preparation/evaluation, offline inspection, and real-time comparison paths are covered by automated tests.

```powershell
# Run full unit & headless integration test suite
pytest tests

# Static type checking (strict mode)
mypy src training benchmarks

# Lint & formatting checks
ruff check src tests training benchmarks
ruff format --check src tests training benchmarks
```
