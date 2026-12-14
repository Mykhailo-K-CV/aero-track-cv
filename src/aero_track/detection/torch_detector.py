"""PyTorch (ultralytics) detector implementing ``Detector`` - used as a benchmark baseline."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from aero_track.domain.config import ModelConfig
from aero_track.domain.types import U8, Detections


class TorchDetector:
    def __init__(self, cfg: ModelConfig, device: str | None = None) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "PyTorch backend needs the optional extra: pip install 'aero-track-cv[train]'"
            ) from exc
        path = Path(cfg.path)
        if not path.is_file():
            raise FileNotFoundError(f"PyTorch weights not found: {path}")
        self.cfg = cfg
        self.device = device
        self.model: Any = YOLO(str(path))
        if cfg.warmup_iters:
            dummy = np.full((cfg.input_size, cfg.input_size, 3), 114, dtype=np.uint8)
            for _ in range(cfg.warmup_iters):
                self.detect_batch([dummy])

    def detect_batch(self, images: Sequence[U8]) -> list[Detections]:
        if not len(images):
            return []
        results = self.model.predict(
            list(images),
            imgsz=self.cfg.input_size,
            conf=self.cfg.conf_threshold,
            iou=self.cfg.nms_iou,
            max_det=self.cfg.max_det,
            classes=self.cfg.class_filter,
            device=self.device,
            verbose=False,
        )
        out: list[Detections] = []
        for r in results:
            boxes = r.boxes
            out.append(
                Detections(
                    boxes.xyxy.cpu().numpy(),
                    boxes.conf.cpu().numpy(),
                    boxes.cls.cpu().numpy().astype(np.int32),
                )
            )
        return out
