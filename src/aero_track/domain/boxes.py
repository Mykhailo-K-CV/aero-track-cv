"""Pure vectorised box utilities shared by fusion, tiling and tracking."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.floating]


def xyxy_to_cxcywh(boxes: FloatArray) -> npt.NDArray[np.float64]:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.stack(
        [(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]],
        axis=1,
    )


def cxcywh_to_xyxy(boxes: FloatArray) -> npt.NDArray[np.float64]:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    hw = b[:, 2] / 2
    hh = b[:, 3] / 2
    return np.stack([b[:, 0] - hw, b[:, 1] - hh, b[:, 0] + hw, b[:, 1] + hh], axis=1)


def box_area(boxes: FloatArray) -> npt.NDArray[np.float64]:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def iou_matrix(a: FloatArray, b: FloatArray) -> npt.NDArray[np.float64]:
    """Pairwise IoU between ``a`` (N,4) and ``b`` (M,4), xyxy. Returns (N,M)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def filter_ignored(
    boxes_xyxy: npt.ArrayLike, ignore_xyxy: npt.ArrayLike, min_inside: float = 0.5
) -> npt.NDArray[np.bool_]:
    """Boolean keep-mask: False for boxes with >= ``min_inside`` of their area inside any single
    ignored rectangle (VisDrone / UAVDT ignored regions)."""
    b = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    g = np.asarray(ignore_xyxy, dtype=np.float64).reshape(-1, 4)
    keep = np.ones(len(b), dtype=bool)
    if len(b) == 0 or len(g) == 0:
        return keep
    lt = np.maximum(b[:, None, :2], g[None, :, :2])
    rb = np.minimum(b[:, None, 2:], g[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area = np.clip((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-9, None)
    frac = (inter / area[:, None]).max(axis=1)
    keep &= frac < min_inside
    return keep


def expand_boxes(boxes: FloatArray, ratio: float) -> npt.NDArray[np.float64]:
    """Grow every side by ``ratio`` * (w|h) (buffered IoU for tiny, fast targets)."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    w = b[:, 2] - b[:, 0]
    h = b[:, 3] - b[:, 1]
    return np.stack(
        [b[:, 0] - ratio * w, b[:, 1] - ratio * h, b[:, 2] + ratio * w, b[:, 3] + ratio * h],
        axis=1,
    )


def clip_boxes(boxes: FloatArray, width: float, height: float) -> npt.NDArray[np.float64]:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, width)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, height)
    return b
