"""Tile planners: full-frame, static overlapping grid, adaptive keyframe + Kalman-ROI tiling."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from aero_track.domain.config import TilingConfig
from aero_track.domain.types import U8, Detections, Tile


def _axis_starts(length: int, tile: int, overlap: float) -> list[int]:
    if length <= tile:
        return [0]
    stride = max(1, round(tile * (1.0 - overlap)))
    n = math.ceil((length - tile) / stride) + 1
    starts = sorted({min(i * stride, length - tile) for i in range(n)})
    return starts


def static_grid_tiles(width: int, height: int, tile_size: int, overlap: float) -> list[Tile]:
    """Overlapping grid that always covers the frame; the last row/col is snapped to the border."""
    tw, th = min(tile_size, width), min(tile_size, height)
    tiles: list[Tile] = []
    for y0 in _axis_starts(height, th, overlap):
        for x0 in _axis_starts(width, tw, overlap):
            x1, y1 = x0 + tw, y0 + th
            tiles.append(
                Tile(x0, y0, x1, y1, (x0 > 0, y0 > 0, x1 < width, y1 < height), kind="grid")
            )
    return tiles


def full_frame_tile(width: int, height: int) -> Tile:
    return Tile(0, 0, width, height, kind="full")


def roi_tiles_from_boxes(
    boxes: npt.ArrayLike,
    width: int,
    height: int,
    margin: float,
    min_size: int,
    max_size: int,
    max_count: int,
) -> list[Tile]:
    """Square crops around (predicted) boxes, clamped into the frame, then greedily merged.

    A crop's side is ``max(min_size, longest_box_side * (1 + 2 * margin))`` so a small target is
    magnified when the crop is later letterboxed up to the network input size.
    """
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    rects: list[list[float]] = []
    for x1, y1, x2, y2 in b:
        if not np.all(np.isfinite([x1, y1, x2, y2])):
            continue
        side = max(float(min_size), max(x2 - x1, y2 - y1) * (1.0 + 2.0 * margin))
        side = min(side, float(max_size), float(min(width, height)))
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        rx0 = min(max(cx - side / 2, 0.0), width - side)
        ry0 = min(max(cy - side / 2, 0.0), height - side)
        rects.append([rx0, ry0, rx0 + side, ry0 + side])

    merged = True
    while merged and len(rects) > 1:
        merged = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                a, c = rects[i], rects[j]
                iw = min(a[2], c[2]) - max(a[0], c[0])
                ih = min(a[3], c[3]) - max(a[1], c[1])
                if iw <= 0 or ih <= 0:
                    continue
                u = [min(a[0], c[0]), min(a[1], c[1]), max(a[2], c[2]), max(a[3], c[3])]
                if max(u[2] - u[0], u[3] - u[1]) > max_size:
                    continue
                rects[i] = u
                del rects[j]
                merged = True
                break
            if merged:
                break

    tiles: list[Tile] = []
    for r in rects[:max_count]:
        x0, y0 = math.floor(r[0]), math.floor(r[1])
        x1, y1 = min(width, math.ceil(r[2])), min(height, math.ceil(r[3]))
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            tiles.append(Tile(x0, y0, x1, y1, kind="roi"))
    return tiles


class FullFramePlanner:
    def plan(
        self,
        width: int,
        height: int,
        frame_idx: int,
        predicted_boxes: npt.NDArray[np.floating] | None = None,
    ) -> list[Tile]:
        return [full_frame_tile(width, height)]


class StaticTilePlanner:
    def __init__(self, cfg: TilingConfig) -> None:
        self.cfg = cfg

    def plan(
        self,
        width: int,
        height: int,
        frame_idx: int,
        predicted_boxes: npt.NDArray[np.floating] | None = None,
    ) -> list[Tile]:
        tiles = static_grid_tiles(width, height, self.cfg.tile_size, self.cfg.overlap)
        if self.cfg.include_global and len(tiles) > 1:
            tiles.append(full_frame_tile(width, height))
        return tiles


class AdaptiveTilePlanner:
    """Keyframes run the full static grid (discovery); in-between frames only crop ROIs around
    the Kalman-predicted track boxes (tracking), which is where the latency saving comes from."""

    def __init__(self, cfg: TilingConfig) -> None:
        self.cfg = cfg
        self._static = StaticTilePlanner(cfg)

    def is_keyframe(self, frame_idx: int) -> bool:
        return frame_idx % self.cfg.keyframe_interval == 0

    def plan(
        self,
        width: int,
        height: int,
        frame_idx: int,
        predicted_boxes: npt.NDArray[np.floating] | None = None,
    ) -> list[Tile]:
        if self.is_keyframe(frame_idx):
            return self._static.plan(width, height, frame_idx)
        if predicted_boxes is not None and len(predicted_boxes):
            rois = roi_tiles_from_boxes(
                predicted_boxes,
                width,
                height,
                self.cfg.roi_margin,
                self.cfg.roi_min_size,
                self.cfg.roi_max_size,
                self.cfg.roi_max_count,
            )
            if rois:
                return rois
        if self.cfg.idle_full_frame:
            return [full_frame_tile(width, height)]
        return []


def make_planner(cfg: TilingConfig) -> FullFramePlanner | StaticTilePlanner | AdaptiveTilePlanner:
    if cfg.mode == "static":
        return StaticTilePlanner(cfg)
    if cfg.mode == "adaptive":
        return AdaptiveTilePlanner(cfg)
    return FullFramePlanner()


def crop_tiles(image: U8, tiles: Sequence[Tile]) -> list[U8]:
    """Zero-copy views into ``image``."""
    return [image[t.y0 : t.y1, t.x0 : t.x1] for t in tiles]


def tile_detections_to_frame(
    dets: Detections, tile: Tile, edge_filter_px: float = 0.0
) -> Detections:
    """Translate crop-space detections to frame space; optionally drop boxes truncated by
    internal tile borders (a neighbouring overlapping tile / the global pass sees them whole)."""
    if len(dets) == 0:
        return dets
    if edge_filter_px > 0 and any(tile.internal_edges):
        left, top, right, bottom = tile.internal_edges
        b = dets.boxes
        cut = np.zeros(len(b), dtype=bool)
        if left:
            cut |= b[:, 0] <= edge_filter_px
        if top:
            cut |= b[:, 1] <= edge_filter_px
        if right:
            cut |= b[:, 2] >= tile.width - edge_filter_px
        if bottom:
            cut |= b[:, 3] >= tile.height - edge_filter_px
        dets = dets.select(~cut)
    return dets.shifted(tile.x0, tile.y0)
