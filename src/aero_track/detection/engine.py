"""Detection engine: planner -> crop -> batched detector -> tile-to-frame mapping -> fusion."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np

from aero_track.detection.fusion import make_fusion
from aero_track.detection.tiler import crop_tiles, make_planner, tile_detections_to_frame
from aero_track.domain.config import AppConfig
from aero_track.domain.interfaces import Detector, FusionStrategy, TilePlanner
from aero_track.domain.types import U8, Detections, Tile

StageTimer = Callable[[str], AbstractContextManager[Any]]


def _no_timer(_name: str) -> AbstractContextManager[Any]:
    return nullcontext()


@dataclass(slots=True)
class EngineResult:
    detections: Detections
    tiles: list[Tile]
    n_raw: int


class DetectionEngine:
    def __init__(
        self,
        detector: Detector,
        planner: TilePlanner,
        fusion: FusionStrategy,
        edge_filter_px: float = 0.0,
        timer: StageTimer = _no_timer,
    ) -> None:
        self.detector = detector
        self.planner = planner
        self.fusion = fusion
        self.edge_filter_px = edge_filter_px
        self.timer = timer

    def detect(
        self,
        image: U8,
        frame_idx: int = 0,
        predicted_boxes: np.ndarray | None = None,
    ) -> EngineResult:
        h, w = image.shape[:2]
        with self.timer("plan"):
            tiles = self.planner.plan(w, h, frame_idx, predicted_boxes)
            crops = crop_tiles(image, tiles)
        with self.timer("detect"):
            per_tile = self.detector.detect_batch(crops) if crops else []
        with self.timer("fuse"):
            parts = [
                tile_detections_to_frame(d, t, self.edge_filter_px)
                for d, t in zip(per_tile, tiles, strict=True)
            ]
            raw = Detections.concat(parts)
            fused = self.fusion.fuse(raw)
        return EngineResult(fused, tiles, len(raw))


def build_engine(
    cfg: AppConfig, detector: Detector, timer: StageTimer = _no_timer
) -> DetectionEngine:
    """Planner + fusion selected from ``cfg.tiling`` around an existing detector."""
    return DetectionEngine(
        detector,
        make_planner(cfg.tiling),
        make_fusion(cfg.tiling, cfg.model.max_det),
        edge_filter_px=cfg.tiling.edge_filter_px,
        timer=timer,
    )


def make_predictor(engine: DetectionEngine) -> Callable[[U8], Detections]:
    """Stateless single-image predictor (frame_idx=0 -> adaptive runs its full keyframe grid)."""
    return lambda image: engine.detect(image, 0, None).detections
