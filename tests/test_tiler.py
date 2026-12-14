import itertools

import numpy as np
import pytest

from aero_track.detection.tiler import (
    AdaptiveTilePlanner,
    FullFramePlanner,
    StaticTilePlanner,
    crop_tiles,
    make_planner,
    roi_tiles_from_boxes,
    static_grid_tiles,
    tile_detections_to_frame,
)
from aero_track.domain.config import TilingConfig
from aero_track.domain.types import Detections, Tile


def covered(tiles: list[Tile], w: int, h: int) -> bool:
    m = np.zeros((h, w), bool)
    for t in tiles:
        m[t.y0 : t.y1, t.x0 : t.x1] = True
    return bool(m.all())


@pytest.mark.parametrize(
    ("w", "h", "ts", "ov"),
    [(1920, 1080, 640, 0.2), (3840, 2160, 640, 0.25), (700, 500, 640, 0.2), (500, 500, 640, 0.2)],
)
def test_static_grid_covers_frame_within_bounds(w: int, h: int, ts: int, ov: float) -> None:
    tiles = static_grid_tiles(w, h, ts, ov)
    assert covered(tiles, w, h)
    assert all(0 <= t.x0 < t.x1 <= w and 0 <= t.y0 < t.y1 <= h for t in tiles)
    assert all(t.width <= ts and t.height <= ts for t in tiles)


def test_static_grid_overlap_and_internal_edges() -> None:
    tiles = static_grid_tiles(1920, 1080, 640, 0.25)
    xs = sorted({t.x0 for t in tiles})
    assert all(
        b - a <= 640 * 0.75 + 1 for a, b in itertools.pairwise(xs)
    )  # stride <= tile*(1-overlap)
    first = min(tiles, key=lambda t: (t.x0, t.y0))
    assert first.internal_edges == (False, False, True, True)
    last = max(tiles, key=lambda t: (t.x1, t.y1))
    assert last.internal_edges == (True, True, False, False)
    assert static_grid_tiles(500, 400, 640, 0.2)[0].internal_edges == (False,) * 4


def test_planners() -> None:
    cfg = TilingConfig(mode="static", tile_size=640, overlap=0.2, include_global=True)
    assert len(FullFramePlanner().plan(1920, 1080, 0)) == 1
    tiles = StaticTilePlanner(cfg).plan(1920, 1080, 0)
    assert tiles[-1].kind == "full" and len(tiles) > 2
    no_global = StaticTilePlanner(cfg.model_copy(update={"include_global": False})).plan(
        1920, 1080, 0
    )
    assert len(no_global) == len(tiles) - 1
    assert isinstance(
        make_planner(cfg.model_copy(update={"mode": "adaptive"})), AdaptiveTilePlanner
    )
    assert isinstance(make_planner(cfg.model_copy(update={"mode": "full"})), FullFramePlanner)


def test_adaptive_keyframes_vs_roi_frames() -> None:
    cfg = TilingConfig(
        mode="adaptive", tile_size=640, keyframe_interval=10, roi_min_size=320, roi_margin=1.0
    )
    p = AdaptiveTilePlanner(cfg)
    key = p.plan(1920, 1080, 0)
    assert len(key) > 4 and p.is_keyframe(10) and not p.is_keyframe(3)
    boxes = np.array([[1000, 500, 1030, 520], [200, 100, 240, 140]], np.float32)
    roi = p.plan(1920, 1080, 3, boxes)
    assert len(roi) == 2 and all(t.kind == "roi" for t in roi)
    assert all(t.width >= 320 for t in roi)
    cx, cy = 1015, 510
    assert any(t.x0 <= cx < t.x1 and t.y0 <= cy < t.y1 for t in roi)
    # no tracks on a non-keyframe: cheap full-frame fallback (or nothing if disabled)
    assert [t.kind for t in p.plan(1920, 1080, 3, np.zeros((0, 4)))] == ["full"]
    p2 = AdaptiveTilePlanner(cfg.model_copy(update={"idle_full_frame": False}))
    assert p2.plan(1920, 1080, 3, None) == []


def test_roi_clamped_inside_frame_and_merged() -> None:
    tiles = roi_tiles_from_boxes([[0, 0, 10, 10]], 1000, 800, 1.0, 200, 800, 5)
    assert tiles[0].x0 == 0 and tiles[0].y0 == 0 and tiles[0].width == 200
    tiles = roi_tiles_from_boxes([[990, 790, 1000, 800]], 1000, 800, 1.0, 200, 800, 5)
    assert tiles[0].x1 == 1000 and tiles[0].y1 == 800
    close = [[500, 400, 520, 420], [540, 400, 560, 420]]
    merged = roi_tiles_from_boxes(close, 2000, 2000, 1.0, 200, 800, 5)
    assert len(merged) == 1  # overlapping crops share one inference
    far = [[100, 100, 120, 120], [1500, 1500, 1520, 1520]]
    assert len(roi_tiles_from_boxes(far, 2000, 2000, 1.0, 200, 800, 5)) == 2
    many = [[i * 300, 0, i * 300 + 20, 20] for i in range(8)]
    assert len(roi_tiles_from_boxes(many, 3000, 2000, 0.5, 100, 400, 3)) == 3
    assert roi_tiles_from_boxes([[np.nan, 0, 1, 1]], 100, 100, 1, 20, 50, 3) == []


def test_crop_views_and_back_projection() -> None:
    img = np.arange(100 * 200 * 3, dtype=np.uint32).astype(np.uint8).reshape(100, 200, 3)
    tile = Tile(50, 20, 150, 80, kind="roi")
    (crop,) = crop_tiles(img, [tile])
    assert crop.shape == (60, 100, 3) and np.shares_memory(crop, img)
    d = Detections(
        np.array([[10, 5, 20, 15]], np.float32),
        np.array([0.9], np.float32),
        np.array([0], np.int32),
    )
    out = tile_detections_to_frame(d, tile)
    np.testing.assert_allclose(out.boxes, [[60, 25, 70, 35]])


def test_internal_edge_truncated_boxes_are_dropped() -> None:
    tile = Tile(0, 0, 100, 100, (False, False, True, True), kind="grid")
    d = Detections(
        np.array(
            [[10, 10, 50, 50], [80, 10, 100, 50], [10, 90, 40, 100], [0, 0, 20, 20]], np.float32
        ),
        np.array([0.9] * 4, np.float32),
        np.zeros(4, np.int32),
    )
    out = tile_detections_to_frame(d, tile, edge_filter_px=2.0)
    assert len(out) == 2  # right-edge and bottom-edge touching boxes dropped; frame-border box kept
    assert len(tile_detections_to_frame(d, tile, edge_filter_px=0.0)) == 4
