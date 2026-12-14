"""COCO-style evaluation (mAP@50, mAP@50:95, AP_small) and PR-curve optimal F1/F2 threshold.

Operates on the YOLO dataset written by ``prepare_dataset.py``. VisDrone-style *ignored regions*
(``ignore/<split>/<name>.txt``) are honoured: detections whose area lies mostly (>= 50 %) inside
an ignored region are discarded before scoring, so they are neither TPs nor FPs.
"""

from __future__ import annotations

import contextlib
import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from aero_track.domain.boxes import filter_ignored
from aero_track.domain.types import Detections

__all__ = ["filter_ignored"]  # re-exported: historically defined here

Predictor = Callable[[npt.NDArray[np.uint8]], Detections]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(slots=True)
class EvalEntry:
    image_path: Path
    width: int
    height: int
    gt_xyxy: npt.NDArray[np.float64]  # (N,4) pixels
    gt_cls: npt.NDArray[np.int64]
    ignore_xyxy: npt.NDArray[np.float64]  # (M,4) pixels


@dataclass(slots=True)
class EvalResult:
    metrics: dict[str, float]
    thresholds: dict[str, dict[str, float]] = field(default_factory=dict)
    n_images: int = 0
    n_gt: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics,
            "optimal_thresholds": self.thresholds,
            "n_images": self.n_images,
            "n_gt": self.n_gt,
        }


# --------------------------------------------------------------------------- loading
def load_yolo_split(
    dataset_dir: Path,
    split: str,
    limit: int | None = None,
    path_filter: Callable[[Path], bool] | None = None,
) -> list[EvalEntry]:
    """Load GT (+ ignored regions) for a split; ``path_filter`` pre-selects images (e.g. by
    sequence) before ``limit`` is applied and before any file is read."""
    img_dir = dataset_dir / "images" / split
    paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if path_filter is not None:
        paths = [p for p in paths if path_filter(p)]
    if limit is not None:
        paths = paths[:limit]
    entries: list[EvalEntry] = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl = dataset_dir / "labels" / split / f"{p.stem}.txt"
        rows = (
            np.loadtxt(lbl, ndmin=2) if lbl.is_file() and lbl.stat().st_size else np.zeros((0, 5))
        )
        cx, cy, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
        gt = (
            np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
            if len(rows)
            else np.zeros((0, 4))
        )
        ign_path = dataset_dir / "ignore" / split / f"{p.stem}.txt"
        ign = (
            np.loadtxt(ign_path, ndmin=2)
            if ign_path.is_file() and ign_path.stat().st_size
            else np.zeros((0, 4))
        )
        entries.append(EvalEntry(p, w, h, gt, rows[:, 0].astype(np.int64), ign.reshape(-1, 4)))
    return entries


# --------------------------------------------------------------------------- threshold selection
def best_fbeta_threshold(
    scores: npt.ArrayLike, is_tp: npt.ArrayLike, n_gt: int, beta: float = 1.0
) -> dict[str, float]:
    """Optimal confidence threshold on the PR curve for F-beta (beta=1: F1, beta=2: F2).

    Candidate thresholds are the distinct detection scores; a detection is kept if
    ``score >= threshold`` (ties are handled by evaluating only at the end of each tie block).
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    tp = np.asarray(is_tp, dtype=bool).reshape(-1)
    if len(s) == 0 or n_gt <= 0:
        return {"threshold": 1.0, "precision": 0.0, "recall": 0.0, "fbeta": 0.0}
    order = np.argsort(-s, kind="stable")
    s, tp = s[order], tp[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    precision = ctp / np.maximum(ctp + cfp, 1)
    recall = ctp / n_gt
    b2 = beta * beta
    denom = b2 * precision + recall
    f = np.where(denom > 0, (1 + b2) * precision * recall / np.maximum(denom, 1e-12), 0.0)
    last_in_tie = np.append(s[1:] != s[:-1], True)
    f = np.where(last_in_tie, f, -1.0)
    i = int(np.argmax(f))
    return {
        "threshold": float(s[i]),
        "precision": float(precision[i]),
        "recall": float(recall[i]),
        "fbeta": float(f[i]),
    }


def collect_tp_flags(
    ev: COCOeval, iou_idx: int = 0, area_idx: int = 0
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_], int]:
    """Per-detection (score, is_tp) at one IoU threshold (default 0.5) over *all* areas/classes,
    plus the number of non-ignored GT boxes. Uses COCOeval's own matching so crowd/ignore
    semantics are identical to the reported AP."""
    scores: list[float] = []
    flags: list[bool] = []
    n_gt = 0
    for e in ev.evalImgs:
        if e is None or e["aRng"] != ev.params.areaRng[area_idx]:
            continue
        n_gt += int(np.sum(np.asarray(e["gtIgnore"]) == 0))
        dt_scores = np.asarray(e["dtScores"])
        if dt_scores.size == 0:
            continue
        matched = np.asarray(e["dtMatches"])[iou_idx] > 0
        ignored = np.asarray(e["dtIgnore"])[iou_idx].astype(bool)
        keep = ~ignored
        scores.extend(dt_scores[keep].tolist())
        flags.extend(matched[keep].tolist())
    return np.asarray(scores), np.asarray(flags, dtype=bool), n_gt


# --------------------------------------------------------------------------- COCO evaluation
def build_coco_gt(entries: Sequence[EvalEntry], class_names: Sequence[str]) -> dict[str, Any]:
    images, anns = [], []
    ann_id = 1
    for i, e in enumerate(entries, start=1):
        images.append(
            {"id": i, "file_name": e.image_path.name, "width": e.width, "height": e.height}
        )
        for box, c in zip(e.gt_xyxy, e.gt_cls, strict=True):
            w, h = float(box[2] - box[0]), float(box[3] - box[1])
            anns.append(
                {
                    "id": ann_id,
                    "image_id": i,
                    "category_id": int(c),
                    "bbox": [float(box[0]), float(box[1]), w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    cats = [{"id": i, "name": n} for i, n in enumerate(class_names)]
    return {"images": images, "annotations": anns, "categories": cats}


def evaluate_predictions(
    entries: Sequence[EvalEntry],
    detections: Sequence[Detections],
    class_names: Sequence[str],
) -> EvalResult:
    """Score per-image detections (already in the same order as ``entries``)."""
    gt_dict = build_coco_gt(entries, class_names)
    n_gt = len(gt_dict["annotations"])
    dt_list: list[dict[str, Any]] = []
    for i, (e, d) in enumerate(zip(entries, detections, strict=True), start=1):
        keep = filter_ignored(d.boxes, e.ignore_xyxy)
        for box, s, c in zip(d.boxes[keep], d.scores[keep], d.class_ids[keep], strict=True):
            dt_list.append(
                {
                    "image_id": i,
                    "category_id": int(c),
                    "score": float(s),
                    "bbox": [
                        float(box[0]),
                        float(box[1]),
                        float(box[2] - box[0]),
                        float(box[3] - box[1]),
                    ],
                }
            )
    if n_gt == 0 or not dt_list:
        zero = {"mAP50": 0.0, "mAP50_95": 0.0, "AP_small": 0.0}
        return EvalResult(zero, {}, len(entries), n_gt)

    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools is chatty
        coco_gt = COCO()
        coco_gt.dataset = gt_dict
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(dt_list)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.maxDets = [1, 10, 300]  # dense aerial scenes
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    stats = ev.stats  # [AP@100, AP50, AP75, APs, APm, APl, AR1, AR10, AR300, ARs, ARm, ARl]
    # pycocotools hardcodes maxDets=100 in stats[0], so compute mAP@50:95 at maxDets=300 directly.
    prec_all = ev.eval["precision"][:, :, :, 0, 2]
    valid_prec = prec_all[prec_all > -1]
    map50_95 = float(np.mean(valid_prec)) if valid_prec.size else 0.0
    metrics = {
        "mAP50_95": max(map50_95, 0.0),
        "mAP50": float(max(stats[1], 0.0)),
        "AP_small": float(max(stats[3], 0.0)),
        "AP_medium": float(max(stats[4], 0.0)),
        "AR_300": float(max(stats[8], 0.0)),
    }
    scores, tp, n_valid_gt = collect_tp_flags(ev, iou_idx=0, area_idx=0)
    thresholds = {
        "f1": best_fbeta_threshold(scores, tp, n_valid_gt, 1.0),
        "f2": best_fbeta_threshold(scores, tp, n_valid_gt, 2.0),
    }
    return EvalResult(metrics, thresholds, len(entries), n_gt)


def evaluate_split(
    predictor: Predictor,
    dataset_dir: Path,
    split: str,
    class_names: Sequence[str],
    limit: int | None = None,
) -> EvalResult:
    entries = load_yolo_split(dataset_dir, split, limit)
    dets: list[Detections] = []
    for e in entries:
        img = cv2.imread(str(e.image_path), cv2.IMREAD_COLOR)
        dets.append(
            predictor(np.asarray(img, dtype=np.uint8)) if img is not None else Detections.empty()
        )
    return evaluate_predictions(entries, dets, class_names)


def class_names_from_dataset(dataset_dir: Path) -> list[str]:
    """Read ``names`` from the ``dataset.yaml`` written by ``prepare_dataset.py``."""
    import yaml

    data = yaml.safe_load((dataset_dir / "dataset.yaml").read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names)]
    return [str(n) for n in names]
