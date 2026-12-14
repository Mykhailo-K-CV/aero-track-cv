"""Real-time multi-model video comparison engine with interactive OpenCV HUD controls.

Supports up to 3 detectors (``pretrained``, ``baseline``, ``tuned``) across ``.pt`` and ``.onnx``
weights, running on video files, live cameras/streams, or directly over prepared dataset sequences.

Visual modes:
* ``side-by-side`` - ``[Raw/GT | Baseline | Tuned]`` (or 2x2 grid for 3 models) with per-panel
  live FPS, latency, detection count, and (when GT is present) TP/FP/FN/CLS_ERR + cumulative P/R/F1.
* ``diff`` - single-frame overlay comparing ``tuned`` vs ``baseline`` matched by IoU >= ``iou``:
  **Tuned Gained** (bright green), **Shared** (white/light blue), **Tuned Lost** (magenta).
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from aero_track.detection.engine import DetectionEngine
from aero_track.detection.fusion import make_fusion
from aero_track.detection.tiler import make_planner
from aero_track.domain.boxes import filter_ignored, iou_matrix
from aero_track.domain.config import AppConfig
from aero_track.domain.interfaces import Detector
from aero_track.domain.types import U8, Detections, FramePacket, TrackState
from aero_track.runtime.capture import (
    CaptureThread,
    LatestFrameBuffer,
    is_file_source,
    open_capture,
    parse_source,
)
from aero_track.tracking.bytetrack import ByteTracker
from aero_track.tracking.gmc import GlobalMotionCompensator
from aero_track.viz.inspector import (
    BASELINE,
    COLORS,
    GAINED_COLOR,
    GT_COLOR,
    HEADER_H,
    LOST_COLOR,
    PRIMARY,
    BoxKind,
    ClassRemapDetector,
    Color,
    FrameMatch,
    GroundTruthEntry,
    Layout,
    MatchCounts,
    draw_gt,
    draw_ignore_regions,
    draw_match,
    load_detector,
    make_header,
    match_frame,
)
from aero_track.viz.overlay import draw_dashed_rect, draw_tracks, put_text

log = logging.getLogger(__name__)

# BGR palette for no-GT / diff rendering
SHARED_COLOR: Color = (255, 225, 170)  # white / light blue
DET_COLORS: tuple[Color, ...] = (
    (0, 220, 0),
    (255, 200, 40),
    (60, 170, 255),
    (220, 100, 255),
    (80, 240, 240),
)
FOOTER_H = 34
TILING_MODES: tuple[str, ...] = ("full", "static", "adaptive")

# Keyboard codes (cv2.waitKeyEx across Windows / GTK / macOS)
_KEYS_QUIT = {ord("q"), ord("Q"), 27}
_KEYS_NEXT = {ord("d"), ord("D"), 2555904, 65363, 63235}
_KEYS_PREV = {ord("a"), ord("A"), 2424832, 65361, 63234}

DETECTOR_CONF_FLOOR = 0.05


# --------------------------------------------------------------------------- data structures
@dataclass(slots=True)
class FrameGT:
    """Optional Ground Truth and ignored regions aligned to a frame."""

    boxes: npt.NDArray[np.float64]
    cls: npt.NDArray[np.int64]
    ignore: npt.NDArray[np.float64]
    stem: str = ""


@dataclass(slots=True)
class SourceFrame:
    """Single incoming video/sequence frame plus optional GT alignment."""

    frame_id: int
    image: U8
    ts_ns: int
    stem: str = ""
    dropped_before: int = 0
    gt: FrameGT | None = None


@dataclass(slots=True)
class ModelStepOutput:
    """Raw (low-floor) detections and runtime metadata for one model on one frame."""

    raw_dets: Detections
    ms: float
    n_tiles: int
    tiling_mode: str
    tracks: list[TrackState] = field(default_factory=list)


@dataclass(slots=True)
class LiveFrameRecord:
    """Cached frame + per-model outputs stored in the rolling ring buffer."""

    source: SourceFrame
    outputs: dict[str, ModelStepOutput] = field(default_factory=dict)


@dataclass(slots=True)
class DiffResult:
    """IoU-based comparison of ``tuned`` detections vs ``baseline`` detections."""

    gained_idx: list[int]  # indices into tuned detections
    shared_pairs: list[tuple[int, int]]  # (tuned_idx, baseline_idx)
    lost_idx: list[int]  # indices into baseline detections


@dataclass(slots=True)
class ModelStats:
    """Rolling and cumulative telemetry for one detector panel."""

    window: int = 60
    recent_ms: deque[float] = field(default_factory=lambda: deque(maxlen=60))
    all_ms: list[float] = field(default_factory=list)
    total_dets: int = 0
    cumulative_counts: MatchCounts = field(default_factory=MatchCounts)
    frames: int = 0

    def record(self, ms: float, n_dets: int, counts: MatchCounts | None = None) -> None:
        self.recent_ms.append(ms)
        self.all_ms.append(ms)
        self.total_dets += n_dets
        self.frames += 1
        if counts is not None:
            self.cumulative_counts = self.cumulative_counts + counts

    @property
    def rolling_ms(self) -> float:
        return float(np.mean(self.recent_ms)) if self.recent_ms else 0.0

    @property
    def rolling_fps(self) -> float:
        m = self.rolling_ms
        return 1000.0 / m if m > 0 else 0.0

    def to_summary(self, has_gt: bool) -> dict[str, Any]:
        arr = np.asarray(self.all_ms, dtype=np.float64)
        mean_ms = float(arr.mean()) if arr.size else 0.0
        p95_ms = float(np.percentile(arr, 95)) if arr.size else 0.0
        out: dict[str, Any] = {
            "frames": self.frames,
            "mean_ms": round(mean_ms, 2),
            "p95_ms": round(p95_ms, 2),
            "avg_fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
            "total_detections": self.total_dets,
        }
        if has_gt:
            out["gt_metrics"] = self.cumulative_counts.to_dict()
        return out


@dataclass(slots=True)
class LiveCompareOptions:
    view: Layout = Layout.side_by_side
    tiling_mode: str = "adaptive"
    conf: float = 0.40
    iou: float = 0.50
    fps: float = 0.0  # <= 0: auto-detect from source
    loop: bool = True
    realtime: bool = False
    with_tracking: bool = False
    max_width: int = 1600
    history_size: int = 150
    out_dir: Path = Path("runs/live_compare")
    video_out: Path | None = None
    headless_frames: int | None = None
    codec: str = "mp4v"
    window_name: str = "aero-track live-compare"


@dataclass(slots=True)
class LiveSessionState:
    view: Layout
    tiling_mode: str
    conf: float
    paused: bool = False
    show_gt: bool = True
    recording: bool = False
    cursor: int = -1  # index into history deque when paused / inspecting
    snapshots_saved: int = 0
    notice: str = ""
    notice_until: float = 0.0

    def set_notice(self, msg: str, duration_s: float = 2.0) -> None:
        self.notice = msg
        self.notice_until = time.monotonic() + duration_s

    def active_notice(self) -> str:
        return self.notice if time.monotonic() < self.notice_until else ""


# --------------------------------------------------------------------------- pure comparison logic
def filter_detections_by_conf(
    dets: Detections, conf: float, ignore_xyxy: npt.ArrayLike | None = None
) -> Detections:
    if len(dets) == 0:
        return dets
    keep = dets.scores >= conf
    if ignore_xyxy is not None:
        ign = np.asarray(ignore_xyxy, dtype=np.float64).reshape(-1, 4)
        if len(ign):
            keep = keep & filter_ignored(dets.boxes, ign)
    return dets.select(keep)


def diff_detections(tuned: Detections, baseline: Detections, iou_thr: float = 0.5) -> DiffResult:
    """Greedy IoU matching between ``tuned`` and ``baseline`` detections (descending tuned score).

    Returns indices of detections gained by ``tuned``, shared pairs, and detections lost vs
    ``baseline``.
    """
    n_t, n_b = len(tuned), len(baseline)
    if n_t == 0 and n_b == 0:
        return DiffResult([], [], [])
    if n_t == 0:
        return DiffResult([], [], list(range(n_b)))
    if n_b == 0:
        return DiffResult(list(range(n_t)), [], [])

    ious = iou_matrix(tuned.boxes, baseline.boxes)
    order = np.argsort(-tuned.scores, kind="stable")
    matched_b: set[int] = set()
    gained: list[int] = []
    shared: list[tuple[int, int]] = []
    for ti_np in order:
        ti = int(ti_np)
        row = ious[ti].copy()
        for bi in matched_b:
            row[bi] = -1.0
        best_b = int(np.argmax(row))
        if row[best_b] >= iou_thr and row[best_b] > 0.0:
            matched_b.add(best_b)
            shared.append((ti, best_b))
        else:
            gained.append(ti)
    lost = [bi for bi in range(n_b) if bi not in matched_b]
    return DiffResult(gained, shared, lost)


# --------------------------------------------------------------------------- per-model runner
class ModelRunner:
    """Holds one detector, dynamic tiling engines, optional GMC+ByteTrack, and rolling stats."""

    def __init__(
        self,
        label: str,
        title: str,
        detector: Detector,
        cfg: AppConfig,
        *,
        with_tracking: bool = False,
    ) -> None:
        self.label = label
        self.title = title
        self.detector = detector
        self.cfg = cfg
        self.with_tracking = with_tracking
        self.stats = ModelStats()
        self._engines: dict[str, DetectionEngine] = {}
        self._frame_idx = 0
        self._prev_boxes: npt.NDArray[np.float32] | None = None
        self._gmc: GlobalMotionCompensator | None = (
            GlobalMotionCompensator(cfg.gmc) if with_tracking else None
        )
        self._tracker: ByteTracker | None = (
            ByteTracker(cfg.tracker, cfg.forecast) if with_tracking else None
        )

    def _engine_for(self, tiling_mode: str) -> DetectionEngine:
        eng = self._engines.get(tiling_mode)
        if eng is None:
            t_cfg = self.cfg.tiling.model_copy(update={"mode": tiling_mode})
            eng = DetectionEngine(
                self.detector,
                make_planner(t_cfg),
                make_fusion(t_cfg, self.cfg.model.max_det),
                edge_filter_px=t_cfg.edge_filter_px,
            )
            self._engines[tiling_mode] = eng
        return eng

    def reset_state(self) -> None:
        self._frame_idx = 0
        self._prev_boxes = None
        if self._gmc is not None:
            self._gmc.reset()
        if self._tracker is not None:
            self._tracker.reset()

    def run_frame(
        self,
        image: U8,
        ts_ns: int,
        tiling_mode: str,
        *,
        advance: bool = True,
    ) -> ModelStepOutput:
        eng = self._engine_for(tiling_mode)
        t0 = time.perf_counter()
        motion = None
        predicted: npt.NDArray[np.float32] | None = None
        if self._gmc is not None and self._tracker is not None:
            motion = self._gmc.estimate(image, self._tracker.active_boxes())
            if tiling_mode == "adaptive":
                predicted = self._tracker.predicted_boxes(motion)
        elif tiling_mode == "adaptive":
            predicted = self._prev_boxes

        res = eng.detect(image, self._frame_idx, predicted)
        tracks: list[TrackState] = []
        if self._tracker is not None and advance:
            tracks = self._tracker.update(res.detections, ts_ns, motion)
        ms = (time.perf_counter() - t0) * 1000.0
        if advance:
            self._frame_idx += 1
            self._prev_boxes = res.detections.boxes if len(res.detections) else None
        return ModelStepOutput(
            raw_dets=res.detections,
            ms=ms,
            n_tiles=len(res.tiles),
            tiling_mode=tiling_mode,
            tracks=tracks,
        )


def load_comparison_runners(
    cfg: AppConfig,
    model_specs: Sequence[tuple[str, Path]],
    dataset_names: Sequence[str] | None = None,
    *,
    device: str | None = None,
    with_tracking: bool = False,
    conf_floor: float = DETECTOR_CONF_FLOOR,
) -> tuple[list[ModelRunner], list[str]]:
    """Load up to 3 detectors (``.pt`` or ``.onnx``) with a shared low confidence floor so live
    ``c``/``v`` threshold changes work instantaneously without reloading models."""
    if not model_specs:
        raise ValueError("at least one model must be provided")
    base_model_cfg = cfg.model.model_copy(
        update={"conf_threshold": min(conf_floor, cfg.model.conf_threshold)}
    )
    resolved_names: list[str] = list(dataset_names) if dataset_names else []

    # If no dataset_names given, inspect the primary (tuned) model first to anchor class remapping.
    loaded_map: dict[str, tuple[Detector, Path]] = {}
    ordered_specs = list(model_specs)
    if not resolved_names:
        primary_spec = next(
            ((lb, p) for lb, p in ordered_specs if lb == PRIMARY), ordered_specs[-1]
        )
        p_label, p_path = primary_spec
        det_p, src_names = load_detector(base_model_cfg, p_path, cfg.model.class_names, device)
        if src_names:
            resolved_names = list(src_names)
            if isinstance(det_p, ClassRemapDetector):
                det_p = det_p.inner
        else:
            resolved_names = list(cfg.model.class_names) or ["object"]
        loaded_map[p_label] = (det_p, p_path)

    runners: list[ModelRunner] = []
    for label, path in ordered_specs:
        if label in loaded_map:
            det = loaded_map[label][0]
        else:
            det, _ = load_detector(base_model_cfg, path, resolved_names, device)
        title = f"{label.upper()}  {path.name}"
        runners.append(ModelRunner(label, title, det, cfg, with_tracking=with_tracking))
    return runners, resolved_names


# --------------------------------------------------------------------------- frame sources
def resolve_sequence_split(dataset_dir: Path, seq: str, split: str = "auto") -> str:
    """Find which split under ``dataset_dir/images/`` contains ``seq`` (auto: test/val/train)."""
    candidates = ("test", "val", "train") if split == "auto" else (split,)
    prefixes = tuple(p.strip().lower() for p in seq.split(",") if p.strip())
    for sp in candidates:
        img_dir = dataset_dir / "images" / sp
        if not img_dir.is_dir():
            continue
        if any(p.stem.lower().startswith(prefixes) for p in img_dir.iterdir() if p.is_file()):
            return sp
    raise FileNotFoundError(
        f"sequence {seq!r} not found under {dataset_dir}/images/{{{','.join(candidates)}}}"
    )


def infer_sequence_fps(dataset_dir: Path, nominal_fps: float = 30.0) -> float:
    """Infer natural playback FPS from ``splits.json`` stride (e.g., stride=5 -> 6.0 FPS)."""
    splits_file = dataset_dir / "splits.json"
    if splits_file.is_file():
        try:
            data = json.loads(splits_file.read_text(encoding="utf-8"))
            stride = int(data.get("stride", 1))
            if stride >= 1:
                return nominal_fps / stride
        except (ValueError, OSError, TypeError):
            pass
    return 6.0


def entries_to_gt(entries: Sequence[GroundTruthEntry]) -> list[FrameGT]:
    return [
        FrameGT(
            boxes=np.asarray(e.gt_xyxy, dtype=np.float64).reshape(-1, 4),
            cls=np.asarray(e.gt_cls, dtype=np.int64).reshape(-1),
            ignore=np.asarray(e.ignore_xyxy, dtype=np.float64).reshape(-1, 4),
            stem=Path(e.image_path).stem,
        )
        for e in entries
    ]


class FrameSource:
    """Unified source for video files, live cameras/streams, or dataset image sequences.

    Supports both deterministic ``paced`` iteration and drop-oldest ``realtime`` capture via
    :class:`LatestFrameBuffer` + :class:`CaptureThread`.
    """

    def __init__(
        self,
        *,
        source: str | int | None = None,
        entries: Sequence[GroundTruthEntry] | None = None,
        target_fps: float = 0.0,
        loop: bool = True,
        realtime: bool = False,
        sequence_default_fps: float = 6.0,
    ) -> None:
        if source is None and not entries:
            raise ValueError("either --source or --dataset-dir + --seq must be provided")
        self.source = source
        self.entries = list(entries) if entries else []
        self.gt_list = entries_to_gt(self.entries) if self.entries else []
        self.loop = loop
        self.realtime = realtime
        self._is_sequence = source is None
        self._cap: cv2.VideoCapture | None = None
        self._buffer: LatestFrameBuffer | None = None
        self._thread: CaptureThread | None = None
        self._idx_map: dict[int, int] = {}
        self._seq_idx = 0
        self._frame_counter = 0
        self._is_file = False
        self.total_frames: int | None = None

        if self._is_sequence:
            self.total_frames = len(self.entries)
            self.fps = target_fps if target_fps > 0 else sequence_default_fps
            self.source_label = self.gt_list[0].stem.split("_", 1)[0] if self.gt_list else "seq"
            self._is_file = True
        else:
            assert source is not None
            parsed = parse_source(source)
            self._is_file = is_file_source(parsed)
            self.source_label = Path(str(source)).name if self._is_file else str(source)
            cap = open_capture(parsed)
            native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self.total_frames = count if self._is_file and count > 0 else None
            self.fps = target_fps if target_fps > 0 else (native_fps if native_fps > 1e-3 else 30.0)
            self._cap = cap

        if self.realtime or (not self._is_sequence and not self._is_file):
            self._start_realtime_thread()

    def _read_next_raw(self) -> tuple[U8 | None, int]:
        """Read next raw BGR image and its logical 0-based index in the clip/sequence."""
        if self._is_sequence:
            if not self.entries:
                return None, -1
            if self._seq_idx >= len(self.entries):
                if not self.loop:
                    return None, -1
                self._seq_idx = 0
            idx = self._seq_idx
            self._seq_idx += 1
            img = cv2.imread(str(self.entries[idx].image_path), cv2.IMREAD_COLOR)
            if img is None:
                return None, -1
            return np.asarray(img, dtype=np.uint8), idx

        assert self._cap is not None
        ok, frame = self._cap.read()
        if not ok:
            if self.loop and self._is_file:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._seq_idx = 0
                ok, frame = self._cap.read()
                if not ok:
                    return None, -1
            else:
                return None, -1
        idx = self._seq_idx
        self._seq_idx += 1
        return np.asarray(frame, dtype=np.uint8), idx

    def _start_realtime_thread(self) -> None:
        buf = LatestFrameBuffer()
        pace = self.fps if self._is_file else None
        idx_map: dict[int, int] = {}
        self._idx_map = idx_map

        def _read() -> U8 | None:
            img, logical_idx = self._read_next_raw()
            if img is not None:
                idx_map[thread.frames_captured] = logical_idx
            return img

        thread = CaptureThread(_read, buf, pace_fps=pace)
        self._buffer = buf
        self._thread = thread
        thread.start()

    def _gt_for(self, logical_idx: int) -> FrameGT | None:
        if 0 <= logical_idx < len(self.gt_list):
            return self.gt_list[logical_idx]
        return None

    def next_frame(self, timeout: float = 2.0) -> SourceFrame | None:
        if self._buffer is not None:
            while True:
                pkt: FramePacket | None = self._buffer.get(timeout=timeout)
                if pkt is not None:
                    break
                if self._buffer.closed:
                    return None
            logical_idx = self._idx_map.pop(pkt.frame_id, pkt.frame_id)
            gt = self._gt_for(logical_idx)
            stem = gt.stem if gt is not None else f"{self.source_label}#{logical_idx:05d}"
            return SourceFrame(
                frame_id=logical_idx,
                image=pkt.image,
                ts_ns=pkt.capture_ts_ns,
                stem=stem,
                dropped_before=pkt.dropped_before,
                gt=gt,
            )

        img, logical_idx = self._read_next_raw()
        if img is None:
            return None
        ts_ns = int(self._frame_counter / max(self.fps, 1e-3) * 1e9)
        self._frame_counter += 1
        gt = self._gt_for(logical_idx)
        stem = gt.stem if gt is not None else f"{self.source_label}#{logical_idx:05d}"
        return SourceFrame(
            frame_id=logical_idx,
            image=img,
            ts_ns=ts_ns,
            stem=stem,
            dropped_before=0,
            gt=gt,
        )

    def close(self) -> None:
        if self._thread is not None:
            self._thread.stop()
        if self._buffer is not None:
            self._buffer.close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def total_dropped(self) -> int:
        return self._buffer.drop_count if self._buffer is not None else 0


# --------------------------------------------------------------------------- rendering
def _name(names: Sequence[str], cid: int) -> str:
    return names[cid] if 0 <= cid < len(names) else str(cid)


def _ibox(box: npt.ArrayLike) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (round(float(v)) for v in np.asarray(box).reshape(4))
    return x1, y1, x2, y2


def _draw_plain_detections(
    img: U8, dets: Detections, names: Sequence[str], labels: bool = True
) -> None:
    for box, score, cid in zip(dets.boxes, dets.scores, dets.class_ids, strict=True):
        b = _ibox(box)
        col = DET_COLORS[int(cid) % len(DET_COLORS)]
        cv2.rectangle(img, b[:2], b[2:], col, 2, cv2.LINE_AA)
        if labels:
            y = b[1] - 4 if b[1] >= 14 else min(b[3] + 12, img.shape[0] - 2)
            put_text(
                img, f"{_name(names, int(cid))} {float(score):.2f}", (max(b[0], 0), y), col, 0.42
            )


def _stack_panels(panels: Sequence[U8]) -> U8:
    h = max(p.shape[0] for p in panels)
    w = max(p.shape[1] for p in panels)
    norm = [
        p
        if p.shape[:2] == (h, w)
        else np.asarray(cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA), dtype=np.uint8)
        for p in panels
    ]
    if len(norm) == 4:
        return np.vstack([np.hstack(norm[:2]), np.hstack(norm[2:])])
    return np.hstack(norm)


def _make_footer(width: int, text: str) -> U8:
    bar = np.full((FOOTER_H, width, 3), 24, dtype=np.uint8)
    put_text(bar, text, (8, 22), (220, 220, 220), 0.46)
    return bar


def _fit_width(canvas: U8, max_width: int) -> U8:
    if max_width > 0 and canvas.shape[1] > max_width:
        scale = max_width / canvas.shape[1]
        nh = max(2, round(canvas.shape[0] * scale))
        nw = max(2, round(canvas.shape[1] * scale))
        resized = cv2.resize(canvas, (nw, nh), interpolation=cv2.INTER_AREA)
        return np.asarray(resized, dtype=np.uint8)
    return canvas


def render_live_side_by_side(
    rec: LiveFrameRecord,
    runners: Sequence[ModelRunner],
    names: Sequence[str],
    state: LiveSessionState,
    *,
    iou_thr: float = 0.5,
    total_frames: int | None = None,
    labels: bool = True,
) -> tuple[U8, dict[str, MatchCounts | None], dict[str, int]]:
    """Render ``[Raw/GT | model_1 | ...]`` (2x2 for 3 models + Raw/GT)."""
    src = rec.source
    img_raw = src.image
    h, w = img_raw.shape[:2]
    gt = src.gt

    # Reference panel (GT when available, else Raw)
    ref_img = img_raw.copy()
    if gt is not None:
        draw_ignore_regions(ref_img, gt.ignore)
        if state.show_gt:
            draw_gt(ref_img, gt.boxes, gt.cls, names, labels)
        ref_l1 = f"GT  {src.stem}"
        ref_l2 = f"objects {len(gt.boxes)}  ignore {len(gt.ignore)}  conf {state.conf:.2f}"
    else:
        frame_tag = f"{src.frame_id + 1}/{total_frames}" if total_frames else f"#{src.frame_id}"
        ref_l1 = f"RAW  {src.stem} ({frame_tag})"
        ref_l2 = f"mode {state.tiling_mode}  conf {state.conf:.2f}  drop {src.dropped_before}"
    ref_panel = np.vstack(
        [make_header(w, [(ref_l1, GT_COLOR), (ref_l2, (200, 200, 200))]), ref_img]
    )

    panels: list[U8] = [ref_panel]
    frame_counts: dict[str, MatchCounts | None] = {}
    det_counts: dict[str, int] = {}

    for runner in runners:
        out = rec.outputs[runner.label]
        panel_img = img_raw.copy()
        ign = gt.ignore if gt is not None else None
        dets = filter_detections_by_conf(out.raw_dets, state.conf, ign)
        det_counts[runner.label] = len(dets)

        if gt is not None:
            draw_ignore_regions(panel_img, gt.ignore)
            fm: FrameMatch = match_frame(gt.boxes, gt.cls, dets, gt.ignore, iou_thr, 0.0)
            draw_match(panel_img, fm, names, show_fp=True, show_fn=state.show_gt, labels=labels)
            c = fm.counts
            frame_counts[runner.label] = c
            cum = runner.stats.cumulative_counts
            line2 = (
                f"TP {c.tp} FP {c.fp} FN {c.fn} CLS {c.cls_err} | "
                f"Cum P {cum.precision:.2f} R {cum.recall:.2f} F1 {cum.f1:.2f}"
            )
        else:
            _draw_plain_detections(panel_img, dets, names, labels=labels)
            frame_counts[runner.label] = None
            line2 = f"dets {len(dets)}  tiles {out.n_tiles} ({out.tiling_mode})"

        if runner.with_tracking and out.tracks:
            draw_tracks(panel_img, out.tracks, draw_tail=True, draw_forecast=False)
            if gt is None:
                line2 += f"  tracks {len(out.tracks)}"

        fps_val = (
            runner.stats.rolling_fps
            if runner.stats.frames
            else (1000.0 / out.ms if out.ms > 0 else 0.0)
        )
        line1 = f"{runner.title} | {fps_val:4.1f} FPS | {out.ms:4.1f} ms | dets {len(dets)}"
        head = make_header(w, [(line1, (0, 255, 255)), (line2, (230, 230, 230))], height=HEADER_H)
        panels.append(np.vstack([head, panel_img]))

    assert all(p.shape[:2] == (h + HEADER_H, w) for p in panels)
    return _stack_panels(panels), frame_counts, det_counts


def render_live_diff(
    rec: LiveFrameRecord,
    runners: Mapping[str, ModelRunner],
    names: Sequence[str],
    state: LiveSessionState,
    *,
    primary: str = PRIMARY,
    baseline: str = BASELINE,
    iou_thr: float = 0.5,
    labels: bool = True,
) -> tuple[U8, DiffResult, dict[str, MatchCounts | None], dict[str, int]]:
    """Single-frame diff overlay: Gained (bright green), Shared (white/blue), Lost (magenta)."""
    if primary not in rec.outputs or baseline not in rec.outputs:
        raise ValueError("diff view requires both primary (tuned) and baseline models")
    src = rec.source
    gt = src.gt
    ign = gt.ignore if gt is not None else None
    out_p, out_b = rec.outputs[primary], rec.outputs[baseline]
    dets_p = filter_detections_by_conf(out_p.raw_dets, state.conf, ign)
    dets_b = filter_detections_by_conf(out_b.raw_dets, state.conf, ign)
    diff = diff_detections(dets_p, dets_b, iou_thr=iou_thr)

    img = src.image.copy()
    if gt is not None:
        draw_ignore_regions(img, gt.ignore)

    # 1. Shared detections (white / light blue, thin)
    for ti, _bi in diff.shared_pairs:
        b = _ibox(dets_p.boxes[ti])
        cv2.rectangle(img, b[:2], b[2:], SHARED_COLOR, 1, cv2.LINE_AA)
        if labels:
            y = b[1] - 3 if b[1] >= 12 else min(b[3] + 12, img.shape[0] - 2)
            put_text(
                img,
                f"{_name(names, int(dets_p.class_ids[ti]))} {float(dets_p.scores[ti]):.2f}",
                (max(b[0], 0), y),
                SHARED_COLOR,
                0.38,
            )

    # 2. Tuned Lost (in baseline, missed by tuned -> Magenta)
    for bi in diff.lost_idx:
        b = _ibox(dets_b.boxes[bi])
        cv2.rectangle(img, b[:2], b[2:], LOST_COLOR, 2, cv2.LINE_AA)
        if labels:
            y = b[1] - 3 if b[1] >= 12 else min(b[3] + 12, img.shape[0] - 2)
            put_text(
                img,
                f"- {_name(names, int(dets_b.class_ids[bi]))} {float(dets_b.scores[bi]):.2f}",
                (max(b[0], 0), y),
                LOST_COLOR,
                0.42,
            )

    # 3. Tuned Gained (in tuned, missed by baseline -> Bright Green)
    for ti in diff.gained_idx:
        b = _ibox(dets_p.boxes[ti])
        cv2.rectangle(img, b[:2], b[2:], GAINED_COLOR, 3, cv2.LINE_AA)
        if labels:
            y = b[1] - 3 if b[1] >= 12 else min(b[3] + 12, img.shape[0] - 2)
            put_text(
                img,
                f"+ {_name(names, int(dets_p.class_ids[ti]))} {float(dets_p.scores[ti]):.2f}",
                (max(b[0], 0), y),
                GAINED_COLOR,
                0.44,
            )

    # Optional GT missed overlay & TP/FP/FN counters
    frame_counts: dict[str, MatchCounts | None] = {}
    if gt is not None:
        mp = match_frame(gt.boxes, gt.cls, dets_p, gt.ignore, iou_thr, 0.0)
        mb = match_frame(gt.boxes, gt.cls, dets_b, gt.ignore, iou_thr, 0.0)
        frame_counts[primary] = mp.counts
        frame_counts[baseline] = mb.counts
        if state.show_gt:
            for box, _c, k in zip(mp.gt_boxes, mp.gt_cls, mp.gt_kind, strict=True):
                if k == BoxKind.FN:
                    b = _ibox(box)
                    draw_dashed_rect(img, b[:2], b[2:], COLORS[BoxKind.FN], 1, dash=5)
        cp, cb = mp.counts, mb.counts
        line2 = (
            f"TP {cb.tp}->{cp.tp}  FP {cb.fp}->{cp.fp}  FN {cb.fn}->{cp.fn}  "
            f"F1 {cb.f1:.2f}->{cp.f1:.2f}  |  conf {state.conf:.2f}  mode {state.tiling_mode}"
        )
    else:
        frame_counts[primary] = None
        frame_counts[baseline] = None
        rp, rb = runners[primary], runners[baseline]
        line2 = (
            f"tuned {out_p.ms:.1f}ms ({rp.stats.rolling_fps:.1f} FPS)  vs  "
            f"base {out_b.ms:.1f}ms ({rb.stats.rolling_fps:.1f} FPS)  |  "
            f"conf {state.conf:.2f}  mode {state.tiling_mode}"
        )

    line1 = (
        f"DIFF {primary} vs {baseline}  {src.stem}  |  "
        f"+Gained {len(diff.gained_idx)}  Shared {len(diff.shared_pairs)}  "
        f"-Lost {len(diff.lost_idx)}"
    )
    head = make_header(img.shape[1], [(line1, (0, 255, 255)), (line2, (230, 230, 230))])
    det_counts = {primary: len(dets_p), baseline: len(dets_b)}
    return np.vstack([head, img]), diff, frame_counts, det_counts


def compose_live_canvas(
    rec: LiveFrameRecord,
    runners: Sequence[ModelRunner],
    names: Sequence[str],
    state: LiveSessionState,
    *,
    iou_thr: float = 0.5,
    max_width: int = 1600,
    total_frames: int | None = None,
    history_pos: tuple[int, int] | None = None,
) -> tuple[U8, dict[str, MatchCounts | None], dict[str, int]]:
    runner_map = {r.label: r for r in runners}
    has_baseline = BASELINE in runner_map and PRIMARY in runner_map
    if state.view == Layout.diff and has_baseline:
        body, _, frame_counts, det_counts = render_live_diff(
            rec, runner_map, names, state, iou_thr=iou_thr
        )
    else:
        body, frame_counts, det_counts = render_live_side_by_side(
            rec, runners, names, state, iou_thr=iou_thr, total_frames=total_frames
        )

    status = "PAUSED" if state.paused else "PLAY"
    rec_tag = "REC:ON" if state.recording else "REC:off"
    gt_tag = ("GT:on" if state.show_gt else "GT:off") if rec.source.gt is not None else "GT:n/a"
    hist_tag = f" buf {history_pos[0] + 1}/{history_pos[1]}" if history_pos else ""
    notice = f"  [{state.active_notice()}]" if state.active_notice() else ""
    legend = (
        f"[{status}]{hist_tag} {state.view.value} | tile:{state.tiling_mode} | "
        f"conf:{state.conf:.2f} | {gt_tag} | {rec_tag} || "
        f"Spc:Pause a/d:Step m:View c/v:Conf t:Tile g:GT s:Snap r:Rec q:Quit{notice}"
    )
    canvas = _fit_width(body, max_width)
    footer = _make_footer(canvas.shape[1], legend)
    return np.vstack([canvas, footer]), frame_counts, det_counts


# --------------------------------------------------------------------------- keyboard handling
def apply_live_key(
    state: LiveSessionState,
    key: int,
    *,
    has_baseline: bool,
    history_len: int,
) -> str:
    """Apply a ``cv2.waitKeyEx`` code to ``state``.

    Returns one of: ``quit``, ``step_fwd``, ``step_back``, ``rerun``, ``redraw``, ``snapshot``,
    ``toggle_rec``, ``none``.
    """
    if key < 0:
        return "none"
    if key in _KEYS_QUIT:
        return "quit"
    if key in _KEYS_NEXT:
        if state.paused:
            return "step_fwd"
        return "none"
    if key in _KEYS_PREV:
        if state.paused and history_len > 0:
            state.cursor = max(0, state.cursor - 1)
            return "step_back"
        return "none"

    ch = key & 0xFF
    if ch == ord(" "):
        state.paused = not state.paused
        if not state.paused and history_len > 0:
            state.cursor = history_len - 1
        state.set_notice("PAUSED" if state.paused else "RESUMED", 1.2)
        return "redraw"
    if ch in (ord("m"), ord("M")):
        if state.view == Layout.side_by_side:
            if not has_baseline:
                state.set_notice("diff requires --baseline-model", 2.0)
                return "redraw"
            state.view = Layout.diff
        else:
            state.view = Layout.side_by_side
        state.set_notice(f"view -> {state.view.value}", 1.5)
        return "redraw"
    if ch in (ord("c"), ord("C")):
        state.conf = round(min(0.95, state.conf + 0.05), 2)
        state.set_notice(f"conf -> {state.conf:.2f}", 1.5)
        return "redraw"
    if ch in (ord("v"), ord("V")):
        state.conf = round(max(DETECTOR_CONF_FLOOR, state.conf - 0.05), 2)
        state.set_notice(f"conf -> {state.conf:.2f}", 1.5)
        return "redraw"
    if ch in (ord("t"), ord("T")):
        idx = TILING_MODES.index(state.tiling_mode) if state.tiling_mode in TILING_MODES else 0
        state.tiling_mode = TILING_MODES[(idx + 1) % len(TILING_MODES)]
        state.set_notice(f"tiling -> {state.tiling_mode}", 1.5)
        return "rerun"
    if ch in (ord("g"), ord("G")):
        state.show_gt = not state.show_gt
        state.set_notice(f"GT/FN -> {'on' if state.show_gt else 'off'}", 1.5)
        return "redraw"
    if ch in (ord("s"), ord("S")):
        return "snapshot"
    if ch in (ord("r"), ord("R")):
        state.recording = not state.recording
        state.set_notice("recording ON" if state.recording else "recording OFF", 1.5)
        return "toggle_rec"
    return "none"


# --------------------------------------------------------------------------- snapshots & recording
def save_snapshot(
    canvas: U8,
    rec: LiveFrameRecord,
    runners: Sequence[ModelRunner],
    state: LiveSessionState,
    out_dir: Path,
    *,
    iou_thr: float = 0.5,
) -> tuple[Path, Path]:
    """Save current comparison canvas PNG + JSON snapshot to ``out_dir/snapshots/``."""
    snap_dir = out_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:19]
    base = f"snap_f{rec.source.frame_id:05d}_{stamp}"
    png_path = snap_dir / f"{base}.png"
    json_path = snap_dir / f"{base}.json"
    cv2.imwrite(str(png_path), canvas)

    gt = rec.source.gt
    ign = gt.ignore if gt is not None else None
    models_payload: dict[str, Any] = {}
    for r in runners:
        out = rec.outputs[r.label]
        dets = filter_detections_by_conf(out.raw_dets, state.conf, ign)
        entry: dict[str, Any] = {
            "ms": round(out.ms, 2),
            "n_tiles": out.n_tiles,
            "tiling_mode": out.tiling_mode,
            "n_detections": len(dets),
            "boxes_xyxy": [[round(float(v), 2) for v in b] for b in dets.boxes],
            "scores": [round(float(s), 4) for s in dets.scores],
            "class_ids": [int(c) for c in dets.class_ids],
        }
        if gt is not None:
            fm = match_frame(gt.boxes, gt.cls, dets, gt.ignore, iou_thr, 0.0)
            entry["gt_counts"] = fm.counts.to_dict()
        models_payload[r.label] = entry

    payload: dict[str, Any] = {
        "frame_id": rec.source.frame_id,
        "stem": rec.source.stem,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "view": state.view.value,
        "tiling_mode": state.tiling_mode,
        "conf": state.conf,
        "image_png": str(png_path),
        "models": models_payload,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return png_path, json_path


# --------------------------------------------------------------------------- session loop
class _VideoRecorder:
    def __init__(self, path: Path, fps: float, codec: str = "mp4v") -> None:
        self.path = path
        self.fps = max(fps, 1.0)
        self.codec = codec
        self._writer: cv2.VideoWriter | None = None
        self._size: tuple[int, int] | None = None
        self.frames_written = 0

    def write(self, frame: U8) -> None:
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            h, w = frame.shape[:2]
            self._size = (w + w % 2, h + h % 2)
            self._writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter.fourcc(*self.codec), self.fps, self._size
            )
            if not self._writer.isOpened():
                raise RuntimeError(f"cannot open video writer for {self.path}")
        if self._size is not None and (frame.shape[1], frame.shape[0]) != self._size:
            frame = np.asarray(cv2.resize(frame, self._size), dtype=np.uint8)
        self._writer.write(frame)
        self.frames_written += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None


def _process_source_frame(
    src: SourceFrame,
    runners: Sequence[ModelRunner],
    tiling_mode: str,
    conf: float,
    iou_thr: float,
    *,
    advance: bool = True,
    record_stats: bool = True,
) -> LiveFrameRecord:
    rec = LiveFrameRecord(source=src)
    gt = src.gt
    ign = gt.ignore if gt is not None else None
    for runner in runners:
        out = runner.run_frame(src.image, src.ts_ns, tiling_mode, advance=advance)
        rec.outputs[runner.label] = out
        if record_stats:
            dets = filter_detections_by_conf(out.raw_dets, conf, ign)
            counts: MatchCounts | None = None
            if gt is not None:
                counts = match_frame(gt.boxes, gt.cls, dets, gt.ignore, iou_thr, 0.0).counts
            runner.stats.record(out.ms, len(dets), counts)
    return rec


def run_live_compare(
    source: FrameSource,
    runners: Sequence[ModelRunner],
    names: Sequence[str],
    opts: LiveCompareOptions,
    *,
    key_source: Callable[[int], int] | None = None,
) -> dict[str, Any]:
    """Run the interactive (or headless) real-time multi-model comparison loop."""
    has_baseline = any(r.label == BASELINE for r in runners) and any(
        r.label == PRIMARY for r in runners
    )
    if opts.view == Layout.diff and not has_baseline:
        raise ValueError("--view diff requires both --model (tuned) and --baseline-model")

    state = LiveSessionState(
        view=opts.view,
        tiling_mode=opts.tiling_mode,
        conf=opts.conf,
        recording=opts.video_out is not None,
    )
    history: deque[LiveFrameRecord] = deque(maxlen=max(1, opts.history_size))
    headless = opts.headless_frames is not None
    show_window = (not headless) and (key_source is None)
    recorder: _VideoRecorder | None = None
    rec_path = opts.video_out
    frames_processed = 0
    wall_t0 = time.monotonic()
    frame_period = 1.0 / max(source.fps, 1e-3)
    has_gt = bool(source.gt_list)

    def _ensure_recorder() -> _VideoRecorder:
        nonlocal recorder, rec_path
        if recorder is None:
            if rec_path is None:
                stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
                rec_path = opts.out_dir / f"live_compare_{stamp}.mp4"
            recorder = _VideoRecorder(rec_path, source.fps, opts.codec)
        return recorder

    if show_window:
        cv2.namedWindow(opts.window_name, cv2.WINDOW_NORMAL)

    window_sized = False
    last_canvas: U8 | None = None
    need_redraw = True

    try:
        while True:
            if opts.headless_frames is not None and frames_processed >= opts.headless_frames:
                break

            step_start = time.monotonic()
            fetched_new = False

            if not state.paused:
                src = source.next_frame(timeout=1.0)
                if src is None:
                    break
                rec = _process_source_frame(src, runners, state.tiling_mode, state.conf, opts.iou)
                history.append(rec)
                state.cursor = len(history) - 1
                frames_processed += 1
                fetched_new = True
                need_redraw = True
            elif not history:
                src = source.next_frame(timeout=1.0)
                if src is None:
                    break
                rec = _process_source_frame(src, runners, state.tiling_mode, state.conf, opts.iou)
                history.append(rec)
                state.cursor = 0
                frames_processed += 1
                need_redraw = True

            if need_redraw and history:
                cur_idx = min(max(state.cursor, 0), len(history) - 1)
                state.cursor = cur_idx
                cur_rec = history[cur_idx]
                last_canvas, _, _ = compose_live_canvas(
                    cur_rec,
                    runners,
                    names,
                    state,
                    iou_thr=opts.iou,
                    max_width=opts.max_width,
                    total_frames=source.total_frames,
                    history_pos=(cur_idx, len(history)) if state.paused else None,
                )
                if state.recording and (fetched_new or headless):
                    _ensure_recorder().write(last_canvas)
                if show_window:
                    if not window_sized:
                        cv2.resizeWindow(
                            opts.window_name, last_canvas.shape[1], last_canvas.shape[0]
                        )
                        window_sized = True
                    cv2.imshow(opts.window_name, last_canvas)
                need_redraw = False

            if headless:
                continue

            # Frame pacing (for --paced mode) while keeping keyboard polling snappy
            if not state.paused and not opts.realtime:
                remaining_ms = round((frame_period - (time.monotonic() - step_start)) * 1000.0)
                wait_ms = max(1, remaining_ms)
            elif state.paused:
                wait_ms = 30
            else:
                wait_ms = 1

            poll = key_source if key_source is not None else cv2.waitKeyEx
            key = poll(wait_ms)
            if show_window:
                with contextlib.suppress(cv2.error):
                    if cv2.getWindowProperty(opts.window_name, cv2.WND_PROP_VISIBLE) < 1:
                        break

            action = apply_live_key(state, key, has_baseline=has_baseline, history_len=len(history))
            if action == "quit":
                break
            if action in ("redraw", "step_back"):
                need_redraw = True
            elif action == "step_fwd":
                if state.cursor < len(history) - 1:
                    state.cursor += 1
                    need_redraw = True
                else:
                    src = source.next_frame(timeout=1.0)
                    if src is not None:
                        rec = _process_source_frame(
                            src, runners, state.tiling_mode, state.conf, opts.iou
                        )
                        history.append(rec)
                        state.cursor = len(history) - 1
                        frames_processed += 1
                        need_redraw = True
            elif action == "rerun":
                if history:
                    cur_rec = history[state.cursor]
                    refreshed = _process_source_frame(
                        cur_rec.source,
                        runners,
                        state.tiling_mode,
                        state.conf,
                        opts.iou,
                        advance=False,
                        record_stats=False,
                    )
                    history[state.cursor] = refreshed
                    need_redraw = True
            elif action == "snapshot" and last_canvas is not None and history:
                png_p, _ = save_snapshot(
                    last_canvas,
                    history[state.cursor],
                    runners,
                    state,
                    opts.out_dir,
                    iou_thr=opts.iou,
                )
                state.snapshots_saved += 1
                state.set_notice(f"saved {png_p.name}", 2.0)
                need_redraw = True
            elif action == "toggle_rec":
                if not state.recording and recorder is not None:
                    recorder.close()
                    recorder = None
                need_redraw = True
    finally:
        source.close()
        if recorder is not None:
            recorder.close()
        if show_window:
            with contextlib.suppress(cv2.error):
                cv2.destroyWindow(opts.window_name)
                cv2.waitKey(1)

    wall_s = max(time.monotonic() - wall_t0, 1e-6)
    summary: dict[str, Any] = {
        "frames_processed": frames_processed,
        "dropped_frames": source.total_dropped,
        "wall_seconds": round(wall_s, 2),
        "session_fps": round(frames_processed / wall_s, 2),
        "target_fps": round(source.fps, 2),
        "view": state.view.value,
        "tiling_mode": state.tiling_mode,
        "conf": state.conf,
        "snapshots_saved": state.snapshots_saved,
        "video_out": str(rec_path) if (rec_path is not None and rec_path.is_file()) else None,
        "models": {r.label: r.stats.to_summary(has_gt=has_gt) for r in runners},
    }
    return summary


def iter_live_compare_frames(
    source: FrameSource,
    runners: Sequence[ModelRunner],
    names: Sequence[str],
    opts: LiveCompareOptions,
) -> Iterator[tuple[LiveFrameRecord, U8]]:
    """Generator helper for programmatic/headless consumers."""
    state = LiveSessionState(view=opts.view, tiling_mode=opts.tiling_mode, conf=opts.conf)
    count = 0
    try:
        while opts.headless_frames is None or count < opts.headless_frames:
            src = source.next_frame(timeout=1.0)
            if src is None:
                break
            rec = _process_source_frame(src, runners, state.tiling_mode, state.conf, opts.iou)
            canvas, _, _ = compose_live_canvas(
                rec,
                runners,
                names,
                state,
                iou_thr=opts.iou,
                max_width=opts.max_width,
                total_frames=source.total_frames,
            )
            count += 1
            yield rec, canvas
    finally:
        source.close()
