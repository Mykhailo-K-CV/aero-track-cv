"""Dataset preparation for VisDrone (DET / VID / MOT) and UAVDT -> YOLO format.

Leakage and label-quality guarantees
------------------------------------
* **Splits are grouped by video sequence ID.** Every frame of a sequence lands in exactly one
  of train/val/test (``split_groups``), and ``assert_no_leakage`` re-verifies the final
  assignment before anything is written. VisDrone-DET images are named
  ``<seq>_<clip>_d_<frame>.jpg``; the leading token is the sequence ID and is used as the group.
* **Ignored regions are masked before training/evaluation.** VisDrone class-0 boxes (and
  entries whose ``score`` field is 0, which the benchmark defines as "not evaluated") are
  painted over with the letterbox grey in the written image, and saved to a sidecar
  (``ignore/<split>/<name>.txt``) so ``evaluate.py`` can also discard detections inside them.
"""

from __future__ import annotations

import csv
import json
import random
import re
import shutil
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

VISDRONE_CLASSES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]
UAVDT_CLASSES = ["car", "truck", "bus"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
MASK_FILL = 114  # matches the letterbox padding value used at inference

Rect = tuple[float, float, float, float]  # x, y, w, h (pixels)


@dataclass(slots=True)
class FrameRecord:
    image_path: Path
    seq_id: str
    frame_idx: int
    boxes: list[tuple[int, Rect]] = field(default_factory=list)  # (class_id, xywh)
    ignore: list[Rect] = field(default_factory=list)


# --------------------------------------------------------------------------- parsing helpers
def _rows(path: Path) -> list[list[float]]:
    if not path.is_file():
        return []
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.reader(fh):
            vals = [v.strip() for v in raw if v.strip() != ""]
            if vals:
                rows.append([float(v) for v in vals])
    return rows


def classify_visdrone_box(category: int, score: float, mask_others: bool) -> tuple[str, int | None]:
    """Return ("ignore"|"box"|"drop", class_id)."""
    if category == 0 or score == 0:
        return "ignore", None
    if category == 11:  # "others"
        return ("ignore", None) if mask_others else ("drop", None)
    if 1 <= category <= 10:
        return "box", category - 1
    return "drop", None


def _add_visdrone_row(
    rec: FrameRecord,
    x: float,
    y: float,
    w: float,
    h: float,
    score: float,
    cat: int,
    mask_others: bool,
) -> None:
    kind, cls = classify_visdrone_box(cat, score, mask_others)
    if kind == "ignore":
        rec.ignore.append((x, y, w, h))
    elif kind == "box" and cls is not None:
        rec.boxes.append((cls, (x, y, w, h)))


def collect_visdrone_det(root: Path, mask_others: bool = False) -> list[FrameRecord]:
    """``root/images/*.jpg`` + ``root/annotations/*.txt`` (x,y,w,h,score,cat,trunc,occl)."""
    records: list[FrameRecord] = []
    for img in sorted((root / "images").iterdir()):
        if img.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        parts = img.stem.split("_")
        seq = parts[0]
        frame = int(parts[-1]) if parts[-1].isdigit() else len(records)
        rec = FrameRecord(img, seq, frame)
        for r in _rows(root / "annotations" / f"{img.stem}.txt"):
            _add_visdrone_row(rec, r[0], r[1], r[2], r[3], r[4], int(r[5]), mask_others)
        records.append(rec)
    return records


def collect_visdrone_vid(root: Path, mask_others: bool = False) -> list[FrameRecord]:
    """``root/sequences/<seq>/*.jpg`` + ``root/annotations/<seq>.txt``
    (frame,target,x,y,w,h,score,cat,trunc,occl)."""
    records: list[FrameRecord] = []
    for seq_dir in sorted(p for p in (root / "sequences").iterdir() if p.is_dir()):
        by_frame: dict[int, list[list[float]]] = defaultdict(list)
        for r in _rows(root / "annotations" / f"{seq_dir.name}.txt"):
            by_frame[int(r[0])].append(r)
        for img in sorted(seq_dir.iterdir()):
            if img.suffix.lower() not in IMAGE_SUFFIXES or not img.stem.isdigit():
                continue
            frame = int(img.stem)
            rec = FrameRecord(img, seq_dir.name, frame)
            for r in by_frame.get(frame, []):
                _add_visdrone_row(rec, r[2], r[3], r[4], r[5], r[6], int(r[7]), mask_others)
            records.append(rec)
    return records


def collect_visdrone(root: Path, mask_others: bool = False) -> list[FrameRecord]:
    if (root / "sequences").is_dir():
        return collect_visdrone_vid(root, mask_others)
    if (root / "images").is_dir():
        return collect_visdrone_det(root, mask_others)
    raise FileNotFoundError(f"{root}: expected 'sequences/' (VID/MOT) or 'images/' (DET)")


def collect_uavdt(
    root: Path, images_dir: Path | None = None, gt_dir: Path | None = None
) -> list[FrameRecord]:
    """UAVDT detection/MOT benchmark.

    ``images_dir/<seq>/img000001.jpg`` and ``gt_dir/<seq>_gt_whole.txt`` with columns
    ``frame,id,x,y,w,h,out_of_view,occlusion,category`` (1 car, 2 truck, 3 bus).
    ``<seq>_gt_ignore.txt`` (same leading ``frame,id,x,y,w,h`` columns) lists ignored regions;
    a frame index <= 0 is interpreted as "applies to every frame of the sequence".
    """
    images_dir = images_dir or _first_existing(root, ["UAV-benchmark-M", "images", "."])
    gt_dir = gt_dir or _first_existing(root, ["UAV-benchmark-MOTD_v1.0/GT", "GT", "gt"])
    records: list[FrameRecord] = []
    for seq_dir in sorted(p for p in images_dir.iterdir() if p.is_dir()):
        seq = seq_dir.name
        boxes: dict[int, list[tuple[int, Rect]]] = defaultdict(list)
        for r in _rows(gt_dir / f"{seq}_gt_whole.txt"):
            cat = int(r[8]) if len(r) > 8 else 1
            if 1 <= cat <= len(UAVDT_CLASSES):
                boxes[int(r[0])].append((cat - 1, (r[2], r[3], r[4], r[5])))
        ignore: dict[int, list[Rect]] = defaultdict(list)
        for r in _rows(gt_dir / f"{seq}_gt_ignore.txt"):
            ignore[int(r[0])].append((r[2], r[3], r[4], r[5]))
        for img in sorted(seq_dir.iterdir()):
            m = re.search(r"(\d+)$", img.stem)
            if img.suffix.lower() not in IMAGE_SUFFIXES or m is None:
                continue
            frame = int(m.group(1))
            rec = FrameRecord(
                img,
                seq,
                frame,
                list(boxes.get(frame, [])),
                list(ignore.get(0, [])) + list(ignore.get(frame, [])),
            )
            records.append(rec)
    return records


def _first_existing(root: Path, candidates: Sequence[str]) -> Path:
    for c in candidates:
        p = root / c
        if p.is_dir():
            return p
    raise FileNotFoundError(f"none of {list(candidates)} found under {root}")


# --------------------------------------------------------------------------- split logic
def split_groups(
    group_sizes: dict[str, int], val_frac: float, test_frac: float, seed: int = 0
) -> dict[str, str]:
    """Assign whole groups (video sequences) to train/val/test ~ the requested *frame* fractions."""
    if not (0 <= val_frac < 1 and 0 <= test_frac < 1 and val_frac + test_frac < 1):
        raise ValueError("fractions must satisfy 0 <= val, test and val + test < 1")
    groups = sorted(group_sizes)
    random.Random(seed).shuffle(groups)
    total = sum(group_sizes.values())
    assignment: dict[str, str] = {}
    for split, frac in (("test", test_frac), ("val", val_frac)):
        if frac <= 0:
            continue
        got = 0
        for g in groups:
            if g in assignment:
                continue
            if got > 0 and got >= frac * total:
                break
            assignment[g] = split
            got += group_sizes[g]
    for g in groups:
        assignment.setdefault(g, "train")
    if "train" not in assignment.values():
        raise ValueError(
            "not enough sequences: train split would be empty; lower val/test fractions"
        )
    return assignment


def assert_no_leakage(frame_split: dict[str, set[str]]) -> None:
    """``frame_split`` maps split -> set of sequence IDs; sets must be pairwise disjoint."""
    names = list(frame_split)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = frame_split[a] & frame_split[b]
            if shared:
                raise AssertionError(f"sequence leakage between {a} and {b}: {sorted(shared)[:5]}")


def apply_stride(records: Iterable[FrameRecord], stride: int) -> list[FrameRecord]:
    """Keep every ``stride``-th frame *within each sequence* (temporal de-duplication)."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    by_seq: dict[str, list[FrameRecord]] = defaultdict(list)
    for r in records:
        by_seq[r.seq_id].append(r)
    out: list[FrameRecord] = []
    for seq in sorted(by_seq):
        frames = sorted(by_seq[seq], key=lambda r: r.frame_idx)
        out.extend(frames[::stride])
    return out


# --------------------------------------------------------------------------- image / label output
def mask_ignored_regions(
    image: np.ndarray, rects: Iterable[Rect], fill: int = MASK_FILL
) -> np.ndarray:
    """Paint ignored regions (x, y, w, h) with ``fill`` in place and return the image."""
    h, w = image.shape[:2]
    for x, y, rw, rh in rects:
        x0, y0 = max(int(np.floor(x)), 0), max(int(np.floor(y)), 0)
        x1, y1 = min(int(np.ceil(x + rw)), w), min(int(np.ceil(y + rh)), h)
        if x1 > x0 and y1 > y0:
            image[y0:y1, x0:x1] = fill
    return image


def to_yolo_line(cls: int, rect: Rect, img_w: int, img_h: int) -> str | None:
    x, y, w, h = rect
    x0, y0 = max(x, 0.0), max(y, 0.0)
    x1, y1 = min(x + w, img_w), min(y + h, img_h)
    bw, bh = x1 - x0, y1 - y0
    if bw <= 1.0 or bh <= 1.0:
        return None
    cx, cy = (x0 + bw / 2) / img_w, (y0 + bh / 2) / img_h
    return f"{cls} {cx:.6f} {cy:.6f} {bw / img_w:.6f} {bh / img_h:.6f}"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def prepare(
    records: list[FrameRecord],
    out_dir: Path,
    class_names: list[str],
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    stride: int = 1,
    seed: int = 0,
) -> dict[str, object]:
    """Split by sequence, mask ignored regions, write YOLO images/labels and ``dataset.yaml``."""
    records = apply_stride(records, stride)
    sizes: dict[str, int] = defaultdict(int)
    for r in records:
        sizes[r.seq_id] += 1
    assignment = split_groups(dict(sizes), val_frac, test_frac, seed)
    seqs_by_split: dict[str, set[str]] = defaultdict(set)
    for seq, split in assignment.items():
        seqs_by_split[split].add(seq)
    assert_no_leakage(dict(seqs_by_split))

    counts: dict[str, int] = defaultdict(int)
    n_masked = 0
    for r in records:
        split = assignment[r.seq_id]
        name = _safe(f"{r.seq_id}_{r.image_path.stem}")
        img_out = out_dir / "images" / split / f"{name}.jpg"
        lbl_out = out_dir / "labels" / split / f"{name}.txt"
        ign_out = out_dir / "ignore" / split / f"{name}.txt"
        for p in (img_out, lbl_out, ign_out):
            p.parent.mkdir(parents=True, exist_ok=True)
        img = cv2.imread(str(r.image_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        if r.ignore:
            mask_ignored_regions(img, r.ignore)
            n_masked += 1
            cv2.imwrite(str(img_out), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        elif r.image_path.suffix.lower() in (".jpg", ".jpeg"):
            shutil.copy2(r.image_path, img_out)
        else:
            cv2.imwrite(str(img_out), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines = [ln for cls, rect in r.boxes if (ln := to_yolo_line(cls, rect, w, h))]
        lbl_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        ign_out.write_text(
            "".join(f"{x:.1f} {y:.1f} {x + rw:.1f} {y + rh:.1f}\n" for x, y, rw, rh in r.ignore),
            encoding="utf-8",
        )
        counts[split] += 1

    data_yaml = {
        "train": "images/train",
        "val": "images/val" if "val" in counts else "images/train",
        "names": dict(enumerate(class_names)),
    }
    if "test" in counts:
        data_yaml["test"] = "images/test"
    (out_dir / "dataset.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
    )
    manifest = {
        "seed": seed,
        "stride": stride,
        "frames": dict(counts),
        "sequences": {k: sorted(v) for k, v in seqs_by_split.items()},
        "images_with_masked_ignore_regions": n_masked,
    }
    (out_dir / "splits.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def prepare_dataset(
    dataset: str,
    roots: Sequence[Path],
    out_dir: Path,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    stride: int = 1,
    seed: int = 0,
    mask_others: bool = False,
    uavdt_images: Path | None = None,
    uavdt_gt: Path | None = None,
) -> dict[str, object]:
    records: list[FrameRecord] = []
    if dataset == "visdrone":
        for root in roots:
            records += collect_visdrone(root, mask_others)
        names = VISDRONE_CLASSES
    elif dataset == "uavdt":
        for root in roots:
            records += collect_uavdt(root, uavdt_images, uavdt_gt)
        names = UAVDT_CLASSES
    else:
        raise ValueError(f"unknown dataset {dataset!r} (visdrone | uavdt)")
    if not records:
        raise FileNotFoundError("no frames found - check --root")
    return prepare(records, out_dir, names, val_frac, test_frac, stride, seed)
