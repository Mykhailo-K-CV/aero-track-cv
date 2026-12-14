"""Hot-path data transfer objects (slotted dataclasses, zero I/O)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
I32 = npt.NDArray[np.int32]
U8 = npt.NDArray[np.uint8]


def _empty_f32(*shape: int) -> F32:
    return np.zeros(shape, dtype=np.float32)


@dataclass(slots=True)
class FramePacket:
    """A captured frame plus the timing metadata required for dynamic-dt tracking."""

    frame_id: int
    image: U8  # BGR, HxWx3
    capture_ts_ns: int  # monotonic clock (live) or stream time (offline)
    is_live: bool = False  # True -> capture_ts_ns is comparable with time.monotonic_ns()
    dropped_before: int = 0  # frames overwritten in the buffer since the previous consumed frame


@dataclass(slots=True)
class Detection:
    """Single detection, xyxy in image pixels."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int


@dataclass(slots=True)
class Detections:
    """Vectorised detection batch (struct-of-arrays) used on the hot path."""

    boxes: F32 = field(default_factory=lambda: _empty_f32(0, 4))  # (N,4) xyxy
    scores: F32 = field(default_factory=lambda: _empty_f32(0))  # (N,)
    class_ids: I32 = field(default_factory=lambda: np.zeros(0, dtype=np.int32))  # (N,)

    def __post_init__(self) -> None:
        self.boxes = np.asarray(self.boxes, dtype=np.float32).reshape(-1, 4)
        self.scores = np.asarray(self.scores, dtype=np.float32).reshape(-1)
        self.class_ids = np.asarray(self.class_ids, dtype=np.int32).reshape(-1)
        if not (len(self.boxes) == len(self.scores) == len(self.class_ids)):
            raise ValueError("boxes/scores/class_ids length mismatch")

    def __len__(self) -> int:
        return int(self.boxes.shape[0])

    @classmethod
    def empty(cls) -> Detections:
        return cls()

    @classmethod
    def concat(cls, parts: Sequence[Detections]) -> Detections:
        parts = [p for p in parts if len(p)]
        if not parts:
            return cls()
        return cls(
            np.concatenate([p.boxes for p in parts]),
            np.concatenate([p.scores for p in parts]),
            np.concatenate([p.class_ids for p in parts]),
        )

    @classmethod
    def from_list(cls, items: Sequence[Detection]) -> Detections:
        if not items:
            return cls()
        return cls(
            np.array([[d.x1, d.y1, d.x2, d.y2] for d in items], dtype=np.float32),
            np.array([d.score for d in items], dtype=np.float32),
            np.array([d.class_id for d in items], dtype=np.int32),
        )

    def to_list(self) -> list[Detection]:
        return [
            Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s), int(c))
            for b, s, c in zip(self.boxes, self.scores, self.class_ids, strict=True)
        ]

    def select(self, index: npt.NDArray[np.integer[Any]] | npt.NDArray[np.bool_]) -> Detections:
        return Detections(self.boxes[index], self.scores[index], self.class_ids[index])

    def shifted(self, dx: float, dy: float) -> Detections:
        off = np.array([dx, dy, dx, dy], dtype=np.float32)
        return Detections(self.boxes + off, self.scores, self.class_ids)


class TrackStatus(IntEnum):
    TENTATIVE = 1
    CONFIRMED = 2
    LOST = 3


@dataclass(slots=True)
class MotionEstimate:
    """Frame-to-frame global motion: ``affine`` maps prev-frame pixels to curr-frame pixels."""

    affine: F64 = field(default_factory=lambda: np.eye(2, 3, dtype=np.float64))
    valid: bool = False
    n_tracked: int = 0
    n_inliers: int = 0

    @classmethod
    def identity(cls) -> MotionEstimate:
        return cls()

    def to_dict(self) -> dict[str, Any]:
        a = self.affine
        return {
            "valid": self.valid,
            "dx": float(a[0, 2]),
            "dy": float(a[1, 2]),
            "rot_deg": float(np.degrees(np.arctan2(a[1, 0], a[0, 0]))),
            "scale": float(np.hypot(a[0, 0], a[1, 0])),
            "n_inliers": self.n_inliers,
        }


@dataclass(slots=True)
class TrackState:
    """Public snapshot of one track (geometry fields are filled by the pipeline)."""

    track_id: int
    box: F32  # (4,) xyxy
    score: float
    class_id: int
    status: TrackStatus
    age: int
    hits: int
    time_since_update: int
    velocity: F32 = field(default_factory=lambda: _empty_f32(2))  # px/s, image axes
    tail: F32 = field(default_factory=lambda: _empty_f32(0, 2))  # past centres, oldest first
    forecast_centers: F32 = field(default_factory=lambda: _empty_f32(0, 2))  # (N,2) px
    yaw_deg: float = float("nan")
    pitch_deg: float = float("nan")
    forecast_yaw_deg: F32 = field(default_factory=lambda: _empty_f32(0))
    forecast_pitch_deg: F32 = field(default_factory=lambda: _empty_f32(0))

    @property
    def center(self) -> tuple[float, float]:
        return (float(self.box[0] + self.box[2]) / 2.0, float(self.box[1] + self.box[3]) / 2.0)

    def to_dict(self) -> dict[str, Any]:
        def num(v: float) -> float | None:
            return None if not np.isfinite(v) else round(float(v), 4)

        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "score": round(float(self.score), 4),
            "status": self.status.name.lower(),
            "box_xyxy": [round(float(v), 2) for v in self.box],
            "velocity_px_s": [round(float(v), 2) for v in self.velocity],
            "yaw_deg": num(self.yaw_deg),
            "pitch_deg": num(self.pitch_deg),
            "time_since_update": self.time_since_update,
            "forecast": {
                "centers_px": [[round(float(v), 2) for v in p] for p in self.forecast_centers],
                "yaw_deg": [num(float(v)) for v in self.forecast_yaw_deg],
                "pitch_deg": [num(float(v)) for v in self.forecast_pitch_deg],
            },
        }


@dataclass(slots=True)
class TelemetryRecord:
    frame_id: int
    capture_ts_ns: int
    process_ts_ns: int
    process_ms: float
    e2e_latency_ms: float | None
    dropped_frames: int
    n_tiles: int
    n_detections: int
    stage_ms: dict[str, float] = field(default_factory=dict)
    motion: MotionEstimate | None = None
    tracks: list[TrackState] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "capture_ts_ns": self.capture_ts_ns,
            "process_ts_ns": self.process_ts_ns,
            "process_ms": round(self.process_ms, 3),
            "e2e_latency_ms": None
            if self.e2e_latency_ms is None
            else round(self.e2e_latency_ms, 3),
            "dropped_frames": self.dropped_frames,
            "n_tiles": self.n_tiles,
            "n_detections": self.n_detections,
            "stage_ms": {k: round(v, 3) for k, v in self.stage_ms.items()},
            "motion": None if self.motion is None else self.motion.to_dict(),
            "tracks": [t.to_dict() for t in self.tracks],
        }


@dataclass(slots=True, frozen=True)
class Tile:
    """Axis-aligned crop window in full-frame pixels (x1/y1 exclusive)."""

    x0: int
    y0: int
    x1: int
    y1: int
    # (left, top, right, bottom): True where the border is *internal* (not the frame boundary),
    # i.e. objects touching it are probably truncated and are better seen by a neighbouring tile.
    internal_edges: tuple[bool, bool, bool, bool] = (False, False, False, False)
    kind: str = "full"

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0
