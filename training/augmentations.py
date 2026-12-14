"""Albumentations pipeline for aerial small-object detection (blur, exposure, noise, compression).

Bounding boxes use ``BboxParams(min_visibility=0.3, min_area=16)`` so boxes that are mostly
cropped away or have collapsed to < 16 px^2 are dropped instead of becoming noisy labels.
Only ever augment the **train** split (augmenting val/test would leak into evaluation).
"""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import numpy.typing as npt

_V2 = int(A.__version__.split(".")[0]) >= 2


def bbox_params() -> A.BboxParams:
    return A.BboxParams(
        format="yolo", label_fields=["class_labels"], min_visibility=0.3, min_area=16
    )


def build_train_transform(seed: int | None = None, p_scale: float = 1.0) -> A.Compose:
    """Photometric/degradation augmentations mimicking UAV motion blur, exposure and codec noise."""
    if _V2:
        noise = A.GaussNoise(std_range=(0.02, 0.08), p=0.3 * p_scale)
        jpeg = A.ImageCompression(quality_range=(40, 90), p=0.3 * p_scale)
    else:  # albumentations 1.x
        noise = A.GaussNoise(var_limit=(10.0, 60.0), p=0.3 * p_scale)
        jpeg = A.ImageCompression(quality_lower=40, quality_upper=90, p=0.3 * p_scale)
    transforms = [
        A.MotionBlur(blur_limit=(3, 9), p=0.3 * p_scale),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5 * p_scale),
        A.RandomGamma(gamma_limit=(70, 140), p=0.3 * p_scale),
        noise,
        jpeg,
        A.HorizontalFlip(p=0.5),
    ]
    kwargs = {"seed": seed} if (_V2 and seed is not None) else {}
    return A.Compose(transforms, bbox_params=bbox_params(), **kwargs)


def augment(
    transform: A.Compose,
    image: npt.NDArray[np.uint8],
    boxes_yolo: npt.ArrayLike,
    class_ids: npt.ArrayLike,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Apply ``transform``; returns (image, boxes (N,4) normalised cx,cy,w,h, class ids)."""
    boxes = np.asarray(boxes_yolo, dtype=np.float64).reshape(-1, 4)
    classes = np.asarray(class_ids, dtype=np.int64).reshape(-1)
    out = transform(image=image, bboxes=boxes.tolist(), class_labels=classes.tolist())
    new_boxes = np.asarray(out["bboxes"], dtype=np.float64).reshape(-1, 4)
    new_cls = np.asarray(out["class_labels"], dtype=np.int64).reshape(-1)
    return out["image"], new_boxes, new_cls


def augment_yolo_split(
    dataset_dir: Path, split: str = "train", copies: int = 1, seed: int = 0
) -> int:
    """Write ``copies`` augmented variants of ``images/<split>`` next to the originals.

    Refuses anything but the train split: augmented copies of val/test frames would inflate and
    contaminate evaluation.
    """
    if split != "train":
        raise ValueError("offline augmentation is only allowed on the train split")
    img_dir, lbl_dir = dataset_dir / "images" / split, dataset_dir / "labels" / split
    originals = [p for p in sorted(img_dir.glob("*.jpg")) if "_aug" not in p.stem]
    written = 0
    for k in range(copies):
        transform = build_train_transform(seed=seed + k)
        for img_path in originals:
            image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if image is None:
                continue
            rows = (
                np.loadtxt(lbl_path, ndmin=2)
                if lbl_path.is_file() and lbl_path.stat().st_size
                else np.zeros((0, 5))
            )
            img2, boxes2, cls2 = augment(
                transform, np.asarray(image, dtype=np.uint8), rows[:, 1:5], rows[:, 0]
            )
            stem = f"{img_path.stem}_aug{k}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), img2, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with (lbl_dir / f"{stem}.txt").open("w", encoding="utf-8") as fh:
                for c, b in zip(cls2, boxes2, strict=True):
                    fh.write(f"{int(c)} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}\n")
            written += 1
    return written
