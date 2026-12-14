"""Visual fine-tuning inspector: GT-vs-prediction error modes, model-vs-model comparison panels.

Per image, every model's detections are matched against Ground Truth (greedy by score, IoU >=
``iou``), after dropping detections that fall inside ignored regions (same rule as
``training/evaluate.py``). Matching is two-pass: same-class pairs first (-> ``TP``), then the
leftovers are paired across classes (-> ``CLS_ERR``, e.g. truck predicted as bus). Unmatched
predictions are ``FP``, unmatched GT objects ``FN``.

Object filters (size / class) are applied *after* matching, COCO style: a matched pair is kept or
dropped as a unit based on its GT box, so a 31 px GT matched by a 33 px prediction never turns
into a spurious FP + FN at the ``small``/``medium`` boundary.

Metric conventions (per frame and aggregated): ``precision = TP / (TP + FP + CLS_ERR)`` and
``recall = TP / (TP + FN + CLS_ERR)`` - a class confusion is both a false and a missed detection.
"""

from __future__ import annotations

import ast
import json
import logging
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import numpy.typing as npt

from aero_track.domain.boxes import box_area, filter_ignored, iou_matrix
from aero_track.domain.config import ModelConfig
from aero_track.domain.interfaces import Detector
from aero_track.domain.types import U8, Detections
from aero_track.viz.overlay import draw_dashed_rect, put_text

log = logging.getLogger(__name__)

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
B = npt.NDArray[np.bool_]
Predictor = Callable[[U8], Detections]
Color = tuple[int, int, int]

SMALL_MAX_AREA = 32.0**2  # COCO area ranges (px^2)
MEDIUM_MAX_AREA = 96.0**2

PRIMARY = "tuned"
BASELINE = "baseline"
PRETRAINED = "pretrained"


# --------------------------------------------------------------------------- enums
class BoxKind(IntEnum):
    TP = 0
    CLS_ERR = 1
    FP = 2
    FN = 3


class SizeRange(StrEnum):
    all = "all"
    small = "small"
    medium = "medium"
    large = "large"


class FilterCase(StrEnum):
    all = "all"
    tuned_wins = "tuned_wins"
    errors_only = "errors_only"
    class_confusion = "class_confusion"
    high_fn = "high_fn"


class SortBy(StrEnum):
    none = "none"
    tuned_gain = "tuned_gain"
    fn_desc = "fn_desc"
    fp_desc = "fp_desc"


class Layout(StrEnum):
    side_by_side = "side-by-side"
    diff = "diff"


# BGR
COLORS: dict[BoxKind, Color] = {
    BoxKind.TP: (0, 200, 0),  # green
    BoxKind.CLS_ERR: (255, 255, 0),  # cyan
    BoxKind.FP: (0, 140, 255),  # orange
    BoxKind.FN: (0, 0, 255),  # red (dashed)
}
GAINED_COLOR: Color = (0, 255, 0)  # bright green
LOST_COLOR: Color = (255, 0, 255)  # magenta
GT_COLOR: Color = (255, 255, 255)
IGNORE_COLOR: Color = (140, 140, 140)
HEADER_H = 54


# --------------------------------------------------------------------------- matching
@dataclass(slots=True, frozen=True)
class MatchCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    cls_err: int = 0

    @property
    def n_gt(self) -> int:
        return self.tp + self.fn + self.cls_err

    @property
    def n_pred(self) -> int:
        return self.tp + self.fp + self.cls_err

    @property
    def precision(self) -> float:
        return self.tp / self.n_pred if self.n_pred else 0.0

    @property
    def recall(self) -> float:
        return self.tp / self.n_gt if self.n_gt else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r > 0 else 0.0

    @property
    def errors(self) -> int:
        return self.fp + self.fn + self.cls_err

    def __add__(self, other: MatchCounts) -> MatchCounts:
        return MatchCounts(
            self.tp + other.tp,
            self.fp + other.fp,
            self.fn + other.fn,
            self.cls_err + other.cls_err,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "cls_err": self.cls_err,
            "n_gt": self.n_gt,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


def _remap(idx: I64, mapping: I64) -> I64:
    out = np.full(len(idx), -1, dtype=np.int64)
    valid = idx >= 0
    out[valid] = mapping[idx[valid]]
    return out


@dataclass(slots=True)
class FrameMatch:
    """Predictions (sorted by score desc) and GT of one image with their error-mode labels.

    ``pred_gt`` / ``gt_pred`` cross-reference matched partners (-1 = unmatched); ``gt_index``
    keeps the original GT row so different models' matches can be compared after filtering.
    """

    pred_boxes: F64
    pred_scores: F64
    pred_cls: I64
    pred_kind: I64
    pred_iou: F64
    pred_gt: I64
    gt_boxes: F64
    gt_cls: I64
    gt_kind: I64
    gt_pred: I64
    gt_index: I64
    n_ignored: int = 0

    @property
    def counts(self) -> MatchCounts:
        return MatchCounts(
            tp=int(np.sum(self.pred_kind == BoxKind.TP)),
            fp=int(np.sum(self.pred_kind == BoxKind.FP)),
            fn=int(np.sum(self.gt_kind == BoxKind.FN)),
            cls_err=int(np.sum(self.pred_kind == BoxKind.CLS_ERR)),
        )

    def gt_ids(self, kind: BoxKind) -> set[int]:
        return {int(i) for i in self.gt_index[self.gt_kind == kind]}

    def select(self, pred_keep: npt.ArrayLike, gt_keep: npt.ArrayLike) -> FrameMatch:
        pk = np.asarray(pred_keep, dtype=bool).reshape(-1)
        gk = np.asarray(gt_keep, dtype=bool).reshape(-1)
        pmap = np.full(len(pk), -1, dtype=np.int64)
        pmap[pk] = np.arange(int(pk.sum()))
        gmap = np.full(len(gk), -1, dtype=np.int64)
        gmap[gk] = np.arange(int(gk.sum()))
        return FrameMatch(
            self.pred_boxes[pk],
            self.pred_scores[pk],
            self.pred_cls[pk],
            self.pred_kind[pk],
            self.pred_iou[pk],
            _remap(self.pred_gt[pk], gmap),
            self.gt_boxes[gk],
            self.gt_cls[gk],
            self.gt_kind[gk],
            _remap(self.gt_pred[gk], pmap),
            self.gt_index[gk],
            self.n_ignored,
        )


def match_frame(
    gt_boxes: npt.ArrayLike,
    gt_cls: npt.ArrayLike,
    detections: Detections,
    ignore_xyxy: npt.ArrayLike | None = None,
    iou_thr: float = 0.5,
    conf_thr: float = 0.0,
) -> FrameMatch:
    """Categorise every prediction / GT box of one image into TP, CLS_ERR, FP and FN."""
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    gcls = np.asarray(gt_cls, dtype=np.int64).reshape(-1)
    keep = detections.scores >= conf_thr
    boxes = detections.boxes[keep].astype(np.float64)
    scores = detections.scores[keep].astype(np.float64)
    cls = detections.class_ids[keep].astype(np.int64)
    n_ignored = 0
    if ignore_xyxy is not None:
        k = filter_ignored(boxes, ignore_xyxy)
        n_ignored = int(np.sum(~k))
        boxes, scores, cls = boxes[k], scores[k], cls[k]
    order = np.argsort(-scores, kind="stable")
    boxes, scores, cls = boxes[order], scores[order], cls[order]

    n, g = len(boxes), len(gt)
    pred_kind = np.full(n, BoxKind.FP, dtype=np.int64)
    pred_gt = np.full(n, -1, dtype=np.int64)
    pred_iou = np.zeros(n, dtype=np.float64)
    gt_kind = np.full(g, BoxKind.FN, dtype=np.int64)
    gt_pred = np.full(g, -1, dtype=np.int64)
    if n and g:
        ious = iou_matrix(boxes, gt)
        same = cls[:, None] == gcls[None, :]
        for same_class_pass in (True, False):
            for i in range(n):
                if pred_gt[i] >= 0:
                    continue
                cand = ious[i].copy()
                cand[gt_pred >= 0] = -1.0
                if same_class_pass:
                    cand[~same[i]] = -1.0
                j = int(np.argmax(cand))
                if cand[j] >= iou_thr and cand[j] > 0.0:
                    kind = BoxKind.TP if cls[i] == gcls[j] else BoxKind.CLS_ERR
                    pred_gt[i], gt_pred[j] = j, i
                    pred_iou[i] = ious[i, j]
                    pred_kind[i] = gt_kind[j] = kind
    return FrameMatch(
        boxes,
        scores,
        cls,
        pred_kind,
        pred_iou,
        pred_gt,
        gt,
        gcls,
        gt_kind,
        gt_pred,
        np.arange(g, dtype=np.int64),
        n_ignored,
    )


# --------------------------------------------------------------------------- object filters
def size_mask(boxes: npt.ArrayLike, size: SizeRange | str) -> B:
    """COCO area ranges: small < 32^2, medium 32^2..96^2, large > 96^2 px^2."""
    area = box_area(np.asarray(boxes, dtype=np.float64))
    s = SizeRange(size)
    if s == SizeRange.small:
        return area < SMALL_MAX_AREA
    if s == SizeRange.medium:
        return (area >= SMALL_MAX_AREA) & (area <= MEDIUM_MAX_AREA)
    if s == SizeRange.large:
        return area > MEDIUM_MAX_AREA
    return np.ones(len(area), dtype=bool)


def class_mask(cls: npt.ArrayLike, class_ids: Iterable[int] | None) -> B:
    c = np.asarray(cls, dtype=np.int64).reshape(-1)
    if class_ids is None:
        return np.ones(len(c), dtype=bool)
    return np.isin(c, np.asarray(sorted(class_ids), dtype=np.int64))


def gt_object_mask(
    gt_boxes: npt.ArrayLike,
    gt_cls: npt.ArrayLike,
    size: SizeRange | str = SizeRange.all,
    class_ids: Iterable[int] | None = None,
) -> B:
    return size_mask(gt_boxes, size) & class_mask(gt_cls, class_ids)


def filter_match(
    m: FrameMatch,
    size: SizeRange | str = SizeRange.all,
    class_ids: Iterable[int] | None = None,
) -> FrameMatch:
    """Keep matched pairs by their GT box size and (GT or predicted) class, FN by GT, FP by the
    prediction itself. Pairs are always kept / dropped together."""
    ids = None if class_ids is None else frozenset(class_ids)
    gt_size = size_mask(m.gt_boxes, size)
    gt_cls_ok = class_mask(m.gt_cls, ids)
    pred_size = size_mask(m.pred_boxes, size)
    pred_cls_ok = class_mask(m.pred_cls, ids)
    matched = m.pred_gt >= 0
    pred_keep = pred_size & pred_cls_ok  # FP rule
    gi = m.pred_gt[matched]
    pred_keep[matched] = gt_size[gi] & (gt_cls_ok[gi] | pred_cls_ok[matched])
    gt_keep = gt_size & gt_cls_ok  # FN rule
    has = m.gt_pred >= 0
    gt_keep[has] = pred_keep[m.gt_pred[has]]
    return m.select(pred_keep, gt_keep)


def parse_classes(spec: str | None, names: Sequence[str]) -> frozenset[int] | None:
    """``"truck,bus"`` / ``"1,2"`` -> class ids (case-insensitive names or integer ids)."""
    if spec is None or not spec.strip() or spec.strip().lower() == "all":
        return None
    lookup = {n.lower(): i for i, n in enumerate(names)}
    ids: set[int] = set()
    for tok in (t.strip() for t in spec.split(",")):
        if not tok:
            continue
        if tok.isdigit():
            if int(tok) >= len(names):
                raise ValueError(f"class id {tok} out of range for {list(names)}")
            ids.add(int(tok))
        elif tok.lower() in lookup:
            ids.add(lookup[tok.lower()])
        else:
            raise ValueError(f"unknown class {tok!r}; known: {list(names)}")
    return frozenset(ids)


# --------------------------------------------------------------------------- frame selection
def sequence_of(path: Path | str) -> str:
    """``M1301_img000123.jpg`` -> ``M1301`` (prepare_dataset names files ``<seq>_<frame>``)."""
    return Path(path).stem.split("_", 1)[0]


def make_sequence_filter(spec: str | None) -> Callable[[Path], bool] | None:
    """``--seq M1301`` / ``--seq M13,M0403``: case-insensitive stem-prefix match (any of)."""
    if not spec:
        return None
    prefixes = tuple(p.strip().lower() for p in spec.split(",") if p.strip())
    return lambda p: p.stem.lower().startswith(prefixes)


UAVDT_ATTRS = (
    "daylight",
    "night",
    "fog",
    "low-alt",
    "medium-alt",
    "high-alt",
    "front-view",
    "side-view",
    "bird-view",
    "long-term",
)
_ATTR_ALIASES = {
    "day": "daylight",
    "low": "low-alt",
    "medium": "medium-alt",
    "mid-alt": "medium-alt",
    "high": "high-alt",
    "front": "front-view",
    "side": "side-view",
    "bird": "bird-view",
    "long": "long-term",
}


def normalize_attr(name: str) -> str:
    key = name.strip().lower().replace("_", "-")
    key = _ATTR_ALIASES.get(key, key)
    if key not in UAVDT_ATTRS:
        raise ValueError(f"unknown scene attribute {name!r}; choose from {list(UAVDT_ATTRS)}")
    return key


def load_scene_attributes(attr_dir: Path) -> dict[str, frozenset[str]]:
    """Parse UAVDT ``M_attr/**/<seq>_attr.txt`` (10 comma-separated 0/1 flags, see readme)."""
    out: dict[str, frozenset[str]] = {}
    for f in sorted(Path(attr_dir).rglob("*_attr.txt")):
        seq = f.name.split("_attr", 1)[0].strip()
        text = f.read_text(encoding="utf-8").replace(",", " ").split()
        flags = [t == "1" for t in text[: len(UAVDT_ATTRS)]]
        out[seq] = frozenset(a for a, on in zip(UAVDT_ATTRS, flags, strict=False) if on)
    return out


def sequences_with_attrs(attrs: Mapping[str, frozenset[str]], spec: str) -> set[str]:
    """Sequences having *all* comma-separated attributes (e.g. ``night,low-alt``)."""
    wanted = {normalize_attr(a) for a in spec.split(",") if a.strip()}
    return {seq for seq, have in attrs.items() if wanted <= have}


@dataclass(slots=True)
class InspectOptions:
    iou: float = 0.5
    conf: float = 0.4
    size: SizeRange = SizeRange.all
    class_ids: frozenset[int] | None = None
    filter_case: FilterCase = FilterCase.all
    sort_by: SortBy = SortBy.none
    limit: int = 30  # <= 0: unlimited
    primary: str = PRIMARY
    baseline: str | None = BASELINE


class GroundTruthEntry(Protocol):
    """Structural match for ``training.evaluate.EvalEntry``."""

    image_path: Path
    gt_xyxy: npt.NDArray[np.float64]
    gt_cls: npt.NDArray[np.int64]
    ignore_xyxy: npt.NDArray[np.float64]


@dataclass(slots=True)
class ModelFrameResult:
    match: FrameMatch
    ms: float = 0.0


@dataclass(slots=True)
class FrameRecord:
    image_path: Path
    gt_boxes: F64
    gt_cls: I64
    gt_keep: B  # GT rows passing the object filters (for the GT panel)
    ignore_xyxy: F64
    results: dict[str, ModelFrameResult] = field(default_factory=dict)

    @property
    def stem(self) -> str:
        return self.image_path.stem

    @property
    def seq(self) -> str:
        return sequence_of(self.image_path)

    def counts(self, label: str) -> MatchCounts:
        r = self.results.get(label)
        return r.match.counts if r is not None else MatchCounts()


def _imread(path: Path) -> U8 | None:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return None if img is None else np.asarray(img, dtype=np.uint8)


def evaluate_frames(
    entries: Iterable[GroundTruthEntry],
    predictors: Mapping[str, Predictor],
    opts: InspectOptions,
    image_loader: Callable[[Path], U8 | None] = _imread,
) -> list[FrameRecord]:
    """Run every predictor on every image, match against GT and apply the object filters."""
    records: list[FrameRecord] = []
    for e in entries:
        img = image_loader(Path(e.image_path))
        if img is None:
            log.warning("unreadable image skipped: %s", e.image_path)
            continue
        gt = np.asarray(e.gt_xyxy, dtype=np.float64).reshape(-1, 4)
        gcls = np.asarray(e.gt_cls, dtype=np.int64).reshape(-1)
        ign = np.asarray(e.ignore_xyxy, dtype=np.float64).reshape(-1, 4)
        rec = FrameRecord(
            Path(e.image_path), gt, gcls, gt_object_mask(gt, gcls, opts.size, opts.class_ids), ign
        )
        for label, predict in predictors.items():
            t0 = time.perf_counter()
            dets = predict(img)
            ms = (time.perf_counter() - t0) * 1000.0
            m = match_frame(gt, gcls, dets, ign, opts.iou, opts.conf)
            rec.results[label] = ModelFrameResult(filter_match(m, opts.size, opts.class_ids), ms)
        records.append(rec)
    return records


def diff_objects(rec: FrameRecord, primary: str, baseline: str) -> tuple[set[int], set[int]]:
    """(gained, lost) original GT indices: TP for ``primary`` but not ``baseline`` and back."""
    tp_p = rec.results[primary].match.gt_ids(BoxKind.TP)
    tp_b = rec.results[baseline].match.gt_ids(BoxKind.TP)
    return tp_p - tp_b, tp_b - tp_p


def _needs_baseline(opts: InspectOptions) -> bool:
    return opts.filter_case == FilterCase.tuned_wins or opts.sort_by == SortBy.tuned_gain


def select_frames(records: Sequence[FrameRecord], opts: InspectOptions) -> list[FrameRecord]:
    """Frame-level filter (``filter_case``), ordering (``sort_by``) and ``limit``."""
    p, b = opts.primary, opts.baseline
    if _needs_baseline(opts) and b is None:
        raise ValueError(f"{opts.filter_case} / {opts.sort_by} requires a baseline model")
    out = list(records)
    case = opts.filter_case
    if case == FilterCase.tuned_wins:
        assert b is not None

        def wins(r: FrameRecord) -> bool:
            cp, cb = r.counts(p), r.counts(b)
            return cp.tp > cb.tp or cp.fn < cb.fn

        out = [r for r in out if wins(r)]
    elif case == FilterCase.errors_only:
        out = [r for r in out if r.counts(p).errors > 0]
    elif case == FilterCase.class_confusion:
        out = [r for r in out if r.counts(p).cls_err > 0]
    elif case == FilterCase.high_fn:
        out = [r for r in out if r.counts(p).fn > 0]

    sort_by = opts.sort_by
    if sort_by == SortBy.none and case == FilterCase.high_fn:
        sort_by = SortBy.fn_desc
    if sort_by == SortBy.tuned_gain:
        assert b is not None

        def gain(r: FrameRecord) -> tuple[int, int, int]:
            cp, cb = r.counts(p), r.counts(b)
            return (cp.tp - cb.tp, cb.fn - cp.fn, cb.fp - cp.fp)

        out.sort(key=gain, reverse=True)
    elif sort_by == SortBy.fn_desc:
        out.sort(key=lambda r: r.counts(p).fn, reverse=True)
    elif sort_by == SortBy.fp_desc:
        out.sort(key=lambda r: r.counts(p).fp, reverse=True)
    return out[: opts.limit] if opts.limit > 0 else out


# --------------------------------------------------------------------------- rendering
def _name(names: Sequence[str], c: int) -> str:
    return names[c] if 0 <= c < len(names) else str(c)


def _ibox(box: npt.ArrayLike) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (round(float(v)) for v in np.asarray(box).reshape(4))
    return x1, y1, x2, y2


def _label(img: U8, text: str, box: tuple[int, int, int, int], color: Color) -> None:
    x1, y1, _, y2 = box
    y = y1 - 3 if y1 - 3 >= 10 else min(y2 + 12, img.shape[0] - 2)
    put_text(img, text, (max(x1, 0), y), color, 0.4)


def draw_ignore_regions(img: U8, ignore_xyxy: npt.ArrayLike) -> None:
    for box in np.asarray(ignore_xyxy, dtype=np.float64).reshape(-1, 4):
        x1, y1, x2, y2 = _ibox(box)
        cv2.rectangle(img, (x1, y1), (x2, y2), IGNORE_COLOR, 1, cv2.LINE_AA)
        cv2.line(img, (x1, y1), (x2, y2), IGNORE_COLOR, 1, cv2.LINE_AA)


def draw_gt(
    img: U8, boxes: npt.ArrayLike, cls: npt.ArrayLike, names: Sequence[str], labels: bool = True
) -> None:
    for box, c in zip(np.asarray(boxes).reshape(-1, 4), np.asarray(cls).reshape(-1), strict=True):
        b = _ibox(box)
        cv2.rectangle(img, b[:2], b[2:], GT_COLOR, 1, cv2.LINE_AA)
        if labels:
            _label(img, _name(names, int(c)), b, GT_COLOR)


def draw_match(
    img: U8,
    m: FrameMatch,
    names: Sequence[str],
    *,
    show_fp: bool = True,
    show_fn: bool = True,
    labels: bool = True,
) -> None:
    """Draw FN (red dashed), then TP (green), CLS_ERR (cyan) and FP (orange) boxes."""
    if show_fn:
        for box, c, k in zip(m.gt_boxes, m.gt_cls, m.gt_kind, strict=True):
            if k != BoxKind.FN:
                continue
            b = _ibox(box)
            draw_dashed_rect(img, b[:2], b[2:], COLORS[BoxKind.FN], 2, dash=5)
            if labels:
                w, h = b[2] - b[0], b[3] - b[1]
                _label(img, f"FN {_name(names, int(c))} ({w}x{h} px)", b, COLORS[BoxKind.FN])
    for kind in (BoxKind.TP, BoxKind.CLS_ERR, BoxKind.FP):
        if kind == BoxKind.FP and not show_fp:
            continue
        for i in np.flatnonzero(m.pred_kind == kind):
            b = _ibox(m.pred_boxes[i])
            col = COLORS[kind]
            cv2.rectangle(img, b[:2], b[2:], col, 2 if kind != BoxKind.TP else 1, cv2.LINE_AA)
            if not labels:
                continue
            pc, conf = _name(names, int(m.pred_cls[i])), float(m.pred_scores[i])
            if kind == BoxKind.TP:
                text = f"{pc} {conf:.2f} ({m.pred_iou[i]:.2f})"
            elif kind == BoxKind.CLS_ERR:
                gc = _name(names, int(m.gt_cls[m.pred_gt[i]]))
                text = f"{pc}!={gc} {conf:.2f}"
            else:
                text = f"FP {pc} {conf:.2f}"
            _label(img, text, b, col)


def make_header(width: int, lines: Sequence[tuple[str, Color]], height: int = HEADER_H) -> U8:
    bar = np.full((height, width, 3), 32, dtype=np.uint8)
    for i, (text, col) in enumerate(lines[:2]):
        put_text(bar, text, (8, 22 + 24 * i), col, 0.55)
    return bar


def _metrics_line(c: MatchCounts, ms: float | None) -> str:
    s = f"TP {c.tp}  FP {c.fp}  FN {c.fn}  CLS {c.cls_err}  P {c.precision:.2f}  R {c.recall:.2f}"
    return s + (f"  {ms:.0f} ms" if ms is not None else "")


def _stack(panels: Sequence[U8], scale: float) -> U8:
    if scale != 1.0:
        panels = [
            np.asarray(
                cv2.resize(p, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                dtype=np.uint8,
            )
            for p in panels
        ]
    h = max(p.shape[0] for p in panels)
    w = max(p.shape[1] for p in panels)
    norm = [
        p
        if p.shape[:2] == (h, w)
        else np.asarray(cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA), dtype=np.uint8)
        for p in panels
    ]
    if len(norm) == 4:  # 2x2 grid: [GT | pretrained] / [baseline | tuned]
        return np.vstack([np.hstack(norm[:2]), np.hstack(norm[2:])])
    return np.hstack(norm)


def render_side_by_side(
    image: U8,
    rec: FrameRecord,
    names: Sequence[str],
    order: Sequence[str],
    *,
    titles: Mapping[str, str] | None = None,
    show_gt: bool = True,
    show_fp: bool = True,
    labels: bool = True,
    scale: float = 1.0,
) -> U8:
    """``[GT | model_1 | ... ]`` (2x2 grid for 4 panels) each with a TP/FP/FN/P/R/ms header."""
    titles = titles or {}
    h, w = image.shape[:2]
    gt_img = image.copy()
    draw_ignore_regions(gt_img, rec.ignore_xyxy)
    n_gt = int(rec.gt_keep.sum())
    if show_gt:
        draw_gt(gt_img, rec.gt_boxes[rec.gt_keep], rec.gt_cls[rec.gt_keep], names, labels)
    gt_head = make_header(
        w,
        [
            (f"GT  {rec.stem}", GT_COLOR),
            (f"objects {n_gt}  ignored regions {len(rec.ignore_xyxy)}", (200, 200, 200)),
        ],
    )
    panels = [np.vstack([gt_head, gt_img])]
    for label in order:
        res = rec.results[label]
        img = image.copy()
        draw_ignore_regions(img, rec.ignore_xyxy)
        draw_match(img, res.match, names, show_fp=show_fp, show_fn=show_gt, labels=labels)
        head = make_header(
            w,
            [
                (titles.get(label, label), (0, 255, 255)),
                (_metrics_line(res.match.counts, res.ms), (230, 230, 230)),
            ],
        )
        panels.append(np.vstack([head, img]))
    assert all(p.shape[:2] == (h + HEADER_H, w) for p in panels)
    return _stack(panels, scale)


def render_diff(
    image: U8,
    rec: FrameRecord,
    names: Sequence[str],
    primary: str = PRIMARY,
    baseline: str = BASELINE,
    *,
    show_gt: bool = True,
    show_fp: bool = True,
    labels: bool = True,
    scale: float = 1.0,
) -> U8:
    """Single frame: gained (bright green, thick) / lost (magenta) GT objects of ``primary`` vs
    ``baseline``; objects missed by both are red dashed, primary's FPs orange."""
    img = image.copy()
    draw_ignore_regions(img, rec.ignore_xyxy)
    mp, mb = rec.results[primary].match, rec.results[baseline].match
    gained, lost = diff_objects(rec, primary, baseline)
    both = mp.gt_ids(BoxKind.TP) & mb.gt_ids(BoxKind.TP)
    found_any = mp.gt_ids(BoxKind.TP) | mb.gt_ids(BoxKind.TP)
    keep_ids = [int(i) for i in np.flatnonzero(rec.gt_keep)]
    for gi in keep_ids:
        b = _ibox(rec.gt_boxes[gi])
        cname = _name(names, int(rec.gt_cls[gi]))
        if gi in gained:
            cv2.rectangle(img, b[:2], b[2:], GAINED_COLOR, 3, cv2.LINE_AA)
            if labels:
                _label(img, f"+ {cname}", b, GAINED_COLOR)
        elif gi in lost:
            cv2.rectangle(img, b[:2], b[2:], LOST_COLOR, 3, cv2.LINE_AA)
            if labels:
                _label(img, f"- {cname}", b, LOST_COLOR)
        elif gi in both:
            cv2.rectangle(img, b[:2], b[2:], (0, 120, 0), 1, cv2.LINE_AA)
        elif show_gt and gi not in found_any:
            draw_dashed_rect(img, b[:2], b[2:], COLORS[BoxKind.FN], 1, dash=5)
    if show_fp:
        for i in np.flatnonzero(mp.pred_kind == BoxKind.FP):
            b = _ibox(mp.pred_boxes[i])
            cv2.rectangle(img, b[:2], b[2:], COLORS[BoxKind.FP], 1, cv2.LINE_AA)
    cp, cb = mp.counts, mb.counts
    head = make_header(
        img.shape[1],
        [
            (
                f"DIFF {primary} vs {baseline}  {rec.stem}  "
                f"gained {len(gained)}  lost {len(lost)}  net {len(gained) - len(lost):+d}",
                (0, 255, 255),
            ),
            (
                f"TP {cb.tp}->{cp.tp}  FP {cb.fp}->{cp.fp}  FN {cb.fn}->{cp.fn}  "
                f"CLS {cb.cls_err}->{cp.cls_err}  R {cb.recall:.2f}->{cp.recall:.2f}",
                (230, 230, 230),
            ),
        ],
    )
    return _stack([np.vstack([head, img])], scale)


@dataclass(slots=True)
class RenderSettings:
    names: Sequence[str]
    layout: Layout = Layout.side_by_side
    order: Sequence[str] = (BASELINE, PRIMARY)
    primary: str = PRIMARY
    baseline: str | None = BASELINE
    titles: Mapping[str, str] | None = None
    labels: bool = True
    scale: float = 1.0


def render_frame(
    rec: FrameRecord,
    settings: RenderSettings,
    *,
    image: U8 | None = None,
    show_gt: bool = True,
    show_fp: bool = True,
) -> U8:
    img = image if image is not None else _imread(rec.image_path)
    if img is None:
        raise FileNotFoundError(f"cannot read {rec.image_path}")
    if settings.layout == Layout.diff:
        if settings.baseline is None:
            raise ValueError("diff layout requires a baseline model")
        return render_diff(
            img,
            rec,
            settings.names,
            settings.primary,
            settings.baseline,
            show_gt=show_gt,
            show_fp=show_fp,
            labels=settings.labels,
            scale=settings.scale,
        )
    return render_side_by_side(
        img,
        rec,
        settings.names,
        [o for o in settings.order if o in rec.results],
        titles=settings.titles,
        show_gt=show_gt,
        show_fp=show_fp,
        labels=settings.labels,
        scale=settings.scale,
    )


# --------------------------------------------------------------------------- summary
def aggregate_model(
    records: Iterable[FrameRecord], label: str, names: Sequence[str]
) -> dict[str, Any]:
    total = MatchCounts()
    per_cls: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0, "cls_err_as_gt": 0, "cls_err_as_pred": 0}
    )
    confusion: dict[str, int] = defaultdict(int)  # "gt->pred"
    ms: list[float] = []
    for r in records:
        res = r.results.get(label)
        if res is None:
            continue
        m = res.match
        total = total + m.counts
        ms.append(res.ms)
        for c, k, gi in zip(m.pred_cls, m.pred_kind, m.pred_gt, strict=True):
            pn = _name(names, int(c))
            if k == BoxKind.TP:
                per_cls[pn]["tp"] += 1
            elif k == BoxKind.FP:
                per_cls[pn]["fp"] += 1
            else:
                gn = _name(names, int(m.gt_cls[gi]))
                per_cls[pn]["cls_err_as_pred"] += 1
                per_cls[gn]["cls_err_as_gt"] += 1
                confusion[f"{gn}->{pn}"] += 1
        for c, k in zip(m.gt_cls, m.gt_kind, strict=True):
            if k == BoxKind.FN:
                per_cls[_name(names, int(c))]["fn"] += 1
    classes: dict[str, dict[str, Any]] = {}
    for n in [*names, *sorted(set(per_cls) - set(names))]:
        if n not in per_cls:
            continue
        d = per_cls[n]
        n_pred = d["tp"] + d["fp"] + d["cls_err_as_pred"]
        n_gt = d["tp"] + d["fn"] + d["cls_err_as_gt"]
        classes[n] = {
            **d,
            "n_gt": n_gt,
            "precision": round(d["tp"] / n_pred, 4) if n_pred else 0.0,
            "recall": round(d["tp"] / n_gt, 4) if n_gt else 0.0,
        }
    return {
        **total.to_dict(),
        "mean_ms": round(float(np.mean(ms)), 2) if ms else 0.0,
        "per_class": classes,
        "confusion": dict(sorted(confusion.items(), key=lambda kv: -kv[1])),
    }


def build_summary(
    selected: Sequence[FrameRecord],
    scanned: Sequence[FrameRecord],
    names: Sequence[str],
    opts: InspectOptions,
    *,
    frame_files: Sequence[str | None] | None = None,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    labels = list(scanned[0].results) if scanned else []
    summary: dict[str, Any] = {
        **(dict(meta) if meta else {}),
        "filters": {
            "iou": opts.iou,
            "conf": opts.conf,
            "size": str(opts.size),
            "classes": None
            if opts.class_ids is None
            else [_name(names, c) for c in sorted(opts.class_ids)],
            "filter_case": str(opts.filter_case),
            "sort_by": str(opts.sort_by),
            "limit": opts.limit,
        },
        "n_scanned": len(scanned),
        "n_selected": len(selected),
        "models": {lb: aggregate_model(selected, lb, names) for lb in labels},
        "models_all_scanned": {
            lb: {k: v for k, v in aggregate_model(scanned, lb, names).items() if k != "per_class"}
            for lb in labels
        },
    }
    b, p = opts.baseline, opts.primary
    has_pair = b is not None and b in labels and p in labels
    if has_pair:
        assert b is not None
        g = lo = 0
        for r in selected:
            gained, lost = diff_objects(r, p, b)
            g, lo = g + len(gained), lo + len(lost)
        summary["diff"] = {"primary": p, "baseline": b, "gained": g, "lost": lo, "net": g - lo}
    frames: list[dict[str, Any]] = []
    for i, r in enumerate(selected):
        fd: dict[str, Any] = {
            "rank": i + 1,
            "image": str(r.image_path),
            "seq": r.seq,
            "file": frame_files[i] if frame_files is not None else None,
        }
        for lb in labels:
            fd[lb] = {**r.counts(lb).to_dict(), "ms": round(r.results[lb].ms, 2)}
        if has_pair:
            assert b is not None
            gained, lost = diff_objects(r, p, b)
            fd["gained"], fd["lost"] = len(gained), len(lost)
        frames.append(fd)
    summary["frames"] = frames
    return summary


# --------------------------------------------------------------------------- outputs
def export_outputs(
    selected: Sequence[FrameRecord],
    settings: RenderSettings,
    out_dir: Path | None,
    video_out: Path | None = None,
    fps: float = 5.0,
    codec: str = "mp4v",
) -> list[str | None]:
    """Render each selected frame once; write ``<rank>_<stem>.jpg`` and/or the MP4."""
    files: list[str | None] = []
    writer: Any = None
    size: tuple[int, int] | None = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    try:
        for i, rec in enumerate(selected):
            canvas = render_frame(rec, settings)
            name: str | None = None
            if out_dir is not None:
                name = f"{i + 1:03d}_{rec.stem}.jpg"
                cv2.imwrite(str(out_dir / name), canvas)
            files.append(name)
            if video_out is not None:
                if writer is None:
                    video_out.parent.mkdir(parents=True, exist_ok=True)
                    h, w = canvas.shape[:2]
                    size = (w + w % 2, h + h % 2)  # codecs prefer even frame sizes
                    writer = cv2.VideoWriter(
                        str(video_out), cv2.VideoWriter.fourcc(*codec), fps, size
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"cannot open video writer for {video_out}")
                if size is not None and (canvas.shape[1], canvas.shape[0]) != size:
                    canvas = np.asarray(cv2.resize(canvas, size), dtype=np.uint8)
                writer.write(canvas)
    finally:
        if writer is not None:
            writer.release()
    return files


# --------------------------------------------------------------------------- interactive viewer
_KEYS_NEXT = {ord("d"), ord("D"), 2555904, 65363, 63235}  # d, Right (Win / GTK / macOS)
_KEYS_PREV = {ord("a"), ord("A"), 2424832, 65361, 63234}  # a, Left
_KEYS_QUIT = {ord("q"), ord("Q"), 27}


@dataclass(slots=True)
class ViewerState:
    n: int
    index: int = 0
    show_gt: bool = True
    show_fp: bool = True


def apply_key(state: ViewerState, key: int) -> str:
    """Update ``state`` for a ``cv2.waitKeyEx`` code -> ``quit|save|redraw|none``."""
    if key < 0:
        return "none"
    if key in _KEYS_QUIT:
        return "quit"
    if key in _KEYS_NEXT:
        state.index = min(state.index + 1, max(state.n - 1, 0))
        return "redraw"
    if key in _KEYS_PREV:
        state.index = max(state.index - 1, 0)
        return "redraw"
    ch = key & 0xFF
    if ch in (ord("g"), ord("G")):
        state.show_gt = not state.show_gt
        return "redraw"
    if ch in (ord("f"), ord("F")):
        state.show_fp = not state.show_fp
        return "redraw"
    if ch in (ord("s"), ord("S")):
        return "save"
    return "none"


def interactive_review(
    selected: Sequence[FrameRecord],
    settings: RenderSettings,
    bookmark_dir: Path,
    window: str = "aero-track inspect",
    max_window_width: int = 1800,
) -> int:
    """OpenCV viewer: d/Right next, a/Left prev, g GT/FN, f FP, s bookmark, q/Esc quit.
    Returns the number of saved bookmarks."""
    if not selected:
        return 0
    state = ViewerState(len(selected))
    saved = 0
    sized = False
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        canvas: U8 | None = None
        redraw = True
        while True:
            if redraw:
                rec = selected[state.index]
                canvas = render_frame(rec, settings, show_gt=state.show_gt, show_fp=state.show_fp)
                gt_on = "on" if state.show_gt else "off"
                fp_on = "on" if state.show_fp else "off"
                saved_tag = f"  [saved {saved}]" if saved > 0 else ""
                status = (
                    f"[{state.index + 1}/{state.n}] {rec.stem}  GT/FN {gt_on}  FP {fp_on}"
                    f"  (a/d g f s q){saved_tag}"
                )
                shown = canvas.copy()
                put_text(shown, status, (8, shown.shape[0] - 10), (0, 255, 255), 0.6)
                if not sized:
                    w = min(shown.shape[1], max_window_width)
                    cv2.resizeWindow(window, w, int(shown.shape[0] * w / shown.shape[1]))
                    sized = True
                cv2.imshow(window, shown)
                redraw = False
            key = cv2.waitKeyEx(50)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            action = apply_key(state, key)
            if action == "quit":
                break
            if action == "redraw":
                redraw = True
            elif action == "save" and canvas is not None:
                bookmark_dir.mkdir(parents=True, exist_ok=True)
                path = bookmark_dir / f"{selected[state.index].stem}.jpg"
                cv2.imwrite(str(path), canvas)
                saved += 1
                redraw = True
                log.info("bookmark saved: %s", path)
    finally:
        cv2.destroyWindow(window)
        cv2.waitKey(1)
    return saved


# --------------------------------------------------------------------------- model loading
class ClassRemapDetector:
    """Maps a model's class ids onto the dataset's by (case-insensitive) name, dropping classes
    the dataset does not have - e.g. raw COCO ``yolo11s.pt`` (car=2, bus=5, truck=7) on UAVDT."""

    def __init__(self, inner: Detector, src_names: Sequence[str], dst_names: Sequence[str]) -> None:
        self.inner = inner
        dst = {n.lower(): i for i, n in enumerate(dst_names)}
        self.lut = np.array([dst.get(n.lower(), -1) for n in src_names], dtype=np.int32)

    def detect_batch(self, images: Sequence[U8]) -> list[Detections]:
        out: list[Detections] = []
        for d in self.inner.detect_batch(images):
            ids = d.class_ids
            mapped = np.full(len(ids), -1, dtype=np.int32)
            ok = (ids >= 0) & (ids < len(self.lut))
            mapped[ok] = self.lut[ids[ok]]
            keep = mapped >= 0
            out.append(Detections(d.boxes[keep], d.scores[keep], mapped[keep]))
        return out


def _names_from_obj(names: object) -> list[str] | None:
    if isinstance(names, Mapping):
        return [str(names[k]) for k in sorted(names)]
    if isinstance(names, list | tuple):
        return [str(n) for n in names]
    return None


def model_class_names(detector: object) -> list[str] | None:
    """Class names embedded in Ultralytics weights or Ultralytics-exported ONNX metadata."""
    names = _names_from_obj(getattr(getattr(detector, "model", None), "names", None))
    if names:
        return names
    session = getattr(detector, "session", None)
    if session is not None:
        try:
            raw = session.get_modelmeta().custom_metadata_map.get("names")
            if raw:
                return _names_from_obj(ast.literal_eval(raw))
        except (ValueError, SyntaxError, AttributeError):  # pragma: no cover - odd metadata
            return None
    return None


def load_detector(
    model_cfg: ModelConfig, path: Path, dataset_names: Sequence[str], device: str | None = None
) -> tuple[Detector, list[str] | None]:
    """``.pt`` -> ``TorchDetector``, ``.onnx`` -> ``OnnxDetector``; remapped onto
    ``dataset_names`` when the model's own class list differs."""
    cfg = model_cfg.model_copy(update={"path": path})
    suffix = path.suffix.lower()
    det: Detector
    if suffix == ".onnx":
        from aero_track.detection.onnx_detector import OnnxDetector

        det = OnnxDetector(cfg)
    elif suffix == ".pt":
        from aero_track.detection.torch_detector import TorchDetector

        det = TorchDetector(cfg, device=device)
    else:
        raise ValueError(f"unsupported model type {path} (expected .pt or .onnx)")
    src = model_class_names(det)
    if src is not None and [n.lower() for n in src] != [n.lower() for n in dataset_names]:
        log.warning(
            "%s: model classes %s differ from dataset %s -> remapping by name",
            path.name,
            src[:8] + (["..."] if len(src) > 8 else []),
            list(dataset_names),
        )
        det = ClassRemapDetector(det, src, dataset_names)
    return det, src


# --------------------------------------------------------------------------- orchestration
def run_inspection(
    entries: Iterable[GroundTruthEntry],
    predictors: Mapping[str, Predictor],
    opts: InspectOptions,
    settings: RenderSettings,
    *,
    out_dir: Path | None,
    save_frames: bool = True,
    video_out: Path | None = None,
    fps: float = 5.0,
    interactive: bool = False,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate -> select -> export frames / video / ``summary.json`` -> optional viewer."""
    scanned = evaluate_frames(entries, predictors, opts)
    selected = select_frames(scanned, opts)
    files = export_outputs(selected, settings, out_dir if save_frames else None, video_out, fps)
    summary = build_summary(selected, scanned, settings.names, opts, frame_files=files, meta=meta)
    if video_out is not None:
        summary["video"] = str(video_out)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if interactive:
        bookmark_root = out_dir if out_dir is not None else Path("runs/inspect")
        summary["bookmarks"] = interactive_review(selected, settings, bookmark_root / "bookmarks")
    return summary
