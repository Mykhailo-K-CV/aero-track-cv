"""Structural interfaces (``typing.Protocol``) between pipeline stages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from aero_track.domain.types import (
    U8,
    Detections,
    MotionEstimate,
    Tile,
    TrackState,
)


@runtime_checkable
class Detector(Protocol):
    """Runs a model on a batch of BGR crops; boxes are returned in each crop's pixel frame."""

    def detect_batch(self, images: Sequence[U8]) -> list[Detections]: ...


@runtime_checkable
class TilePlanner(Protocol):
    def plan(
        self,
        width: int,
        height: int,
        frame_idx: int,
        predicted_boxes: np.ndarray | None = None,
    ) -> list[Tile]: ...


@runtime_checkable
class FusionStrategy(Protocol):
    def fuse(self, dets: Detections) -> Detections: ...


@runtime_checkable
class MotionEstimator(Protocol):
    def estimate(self, frame: U8, exclude_boxes: np.ndarray | None = None) -> MotionEstimate: ...

    def reset(self) -> None: ...


@runtime_checkable
class Tracker(Protocol):
    def update(
        self, dets: Detections, ts_ns: int, motion: MotionEstimate | None = None
    ) -> list[TrackState]: ...

    def predicted_boxes(self, motion: MotionEstimate | None = None) -> np.ndarray: ...

    def active_boxes(self) -> np.ndarray: ...

    def reset(self) -> None: ...
