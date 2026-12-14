"""Vectorised NMS and Weighted Boxes Fusion (WBF) for merging overlapping-tile detections."""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt

from aero_track.domain.boxes import box_area
from aero_track.domain.config import TilingConfig
from aero_track.domain.types import Detections

ConfType = Literal["avg", "max", "box_and_model_avg"]


def _iou_one_to_many(
    box: npt.NDArray[np.float64], others: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    lt = np.maximum(box[:2], others[:, :2])
    rb = np.minimum(box[2:], others[:, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[:, 0] * wh[:, 1]
    area = max(float((box[2] - box[0]) * (box[3] - box[1])), 0.0)
    union = area + box_area(others) - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def nms(
    boxes: npt.ArrayLike,
    scores: npt.ArrayLike,
    iou_thr: float,
    class_ids: npt.ArrayLike | None = None,
    max_keep: int | None = None,
) -> npt.NDArray[np.intp]:
    """Greedy (class-aware if ``class_ids`` given) NMS. Returns kept indices sorted by score.

    O(N) memory: each iteration computes one vectorised IoU row against the remaining boxes.
    """
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(b) == 0:
        return np.zeros(0, dtype=np.intp)
    if class_ids is not None:
        # Offset boxes per class so different classes never overlap -> one pass, class-aware.
        c = np.asarray(class_ids, dtype=np.float64).reshape(-1)
        span = float(b.max() - min(float(b.min()), 0.0)) + 1.0
        b = b + (c * span)[:, None]
    order = np.argsort(-s, kind="stable")
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if max_keep is not None and len(keep) >= max_keep:
            break
        rest = order[1:]
        if rest.size == 0:
            break
        order = rest[_iou_one_to_many(b[i], b[rest]) <= iou_thr]
    return np.asarray(keep, dtype=np.intp)


def weighted_boxes_fusion(
    dets: Detections,
    iou_thr: float = 0.55,
    skip_thr: float = 0.0,
    conf_type: ConfType = "avg",
    n_sources: int = 1,
) -> Detections:
    """Weighted Boxes Fusion (Solovyev et al.) for detections pooled from several sources/tiles.

    Boxes are clustered greedily in descending score order (per class); each cluster's box is the
    score-weighted mean of its members. ``conf_type``:

    * ``avg``  - mean member score (no penalty for single-view objects; right for tile overlaps)
    * ``max``  - max member score
    * ``box_and_model_avg`` - ``avg * min(count, n_sources) / n_sources`` (classic WBF rescale)
    """
    if len(dets) == 0:
        return Detections.empty()
    keep_mask = dets.scores >= skip_thr
    boxes = dets.boxes[keep_mask].astype(np.float64)
    scores = dets.scores[keep_mask].astype(np.float64)
    classes = dets.class_ids[keep_mask]
    out_boxes: list[npt.NDArray[np.float64]] = []
    out_scores: list[float] = []
    out_classes: list[int] = []

    for cls in np.unique(classes):
        idx = np.flatnonzero(classes == cls)
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        n = len(idx)
        fused = np.zeros((n, 4))  # current fused box per cluster
        sum_sb = np.zeros((n, 4))  # sum(score * box)
        sum_s = np.zeros(n)
        max_s = np.zeros(n)
        count = np.zeros(n, dtype=np.int64)
        n_clusters = 0
        for j in idx:
            b, s = boxes[j], scores[j]
            best = -1
            if n_clusters:
                ious = _iou_one_to_many(b, fused[:n_clusters])
                k = int(np.argmax(ious))
                if ious[k] > iou_thr:
                    best = k
            if best < 0:
                best = n_clusters
                n_clusters += 1
            sum_sb[best] += s * b
            sum_s[best] += s
            max_s[best] = max(max_s[best], s)
            count[best] += 1
            fused[best] = sum_sb[best] / max(sum_s[best], 1e-12)
        for k in range(n_clusters):
            avg = sum_s[k] / count[k]
            if conf_type == "max":
                conf = max_s[k]
            elif conf_type == "box_and_model_avg":
                conf = avg * min(int(count[k]), n_sources) / max(n_sources, 1)
            else:
                conf = avg
            out_boxes.append(fused[k])
            out_scores.append(float(conf))
            out_classes.append(int(cls))

    if not out_boxes:
        return Detections.empty()
    order = np.argsort(-np.asarray(out_scores), kind="stable")
    return Detections(
        np.asarray(out_boxes, dtype=np.float32)[order],
        np.asarray(out_scores, dtype=np.float32)[order],
        np.asarray(out_classes, dtype=np.int32)[order],
    )


class NMSFusion:
    def __init__(self, iou_thr: float = 0.55, max_det: int | None = None) -> None:
        self.iou_thr = iou_thr
        self.max_det = max_det

    def fuse(self, dets: Detections) -> Detections:
        if len(dets) <= 1:
            return dets
        keep = nms(dets.boxes, dets.scores, self.iou_thr, dets.class_ids, self.max_det)
        return dets.select(keep)


class WBFFusion:
    def __init__(
        self,
        iou_thr: float = 0.55,
        skip_thr: float = 0.0,
        conf_type: ConfType = "avg",
        n_sources: int = 1,
    ) -> None:
        self.iou_thr = iou_thr
        self.skip_thr = skip_thr
        self.conf_type: ConfType = conf_type
        self.n_sources = n_sources

    def fuse(self, dets: Detections) -> Detections:
        return weighted_boxes_fusion(
            dets, self.iou_thr, self.skip_thr, self.conf_type, self.n_sources
        )


def make_fusion(cfg: TilingConfig, max_det: int | None = None) -> NMSFusion | WBFFusion:
    if cfg.fusion == "wbf":
        return WBFFusion(cfg.fusion_iou, cfg.wbf_skip_threshold, cfg.wbf_conf_type)
    return NMSFusion(cfg.fusion_iou, max_det)
