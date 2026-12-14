"""Dynamic-batch ONNX Runtime detector (YOLO-family heads) with letterbox pre/post-processing."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import onnxruntime as ort

from aero_track.detection.fusion import nms
from aero_track.domain.config import ModelConfig
from aero_track.domain.types import U8, Detections

log = logging.getLogger(__name__)

PAD_VALUE = 114


def letterbox(
    image: U8, size_hw: tuple[int, int], pad_value: int = PAD_VALUE
) -> tuple[U8, float, tuple[float, float]]:
    """Aspect-preserving resize + centred padding. Returns (image, scale, (pad_x, pad_y))."""
    h, w = image.shape[:2]
    th, tw = size_hw
    scale = min(th / h, tw / w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    if (nw, nh) != (w, h):
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        image = np.asarray(cv2.resize(image, (nw, nh), interpolation=interp), dtype=np.uint8)
    pad_x, pad_y = (tw - nw) / 2.0, (th - nh) / 2.0
    left, top = round(pad_x - 0.1), round(pad_y - 0.1)
    out = np.asarray(
        cv2.copyMakeBorder(
            image,
            top,
            th - nh - top,
            left,
            tw - nw - left,
            cv2.BORDER_CONSTANT,
            value=(pad_value, pad_value, pad_value),
        ),
        dtype=np.uint8,
    )
    return out, scale, (float(left), float(top))


def preprocess_batch(
    images: Sequence[U8], size_hw: tuple[int, int], dtype: npt.DTypeLike = np.float32
) -> tuple[npt.NDArray[Any], list[tuple[float, tuple[float, float]]]]:
    """BGR HWC uint8 crops -> NCHW RGB in [0,1] plus per-image (scale, pad) metadata."""
    batch = np.empty((len(images), 3, size_hw[0], size_hw[1]), dtype=dtype)
    meta: list[tuple[float, tuple[float, float]]] = []
    for i, img in enumerate(images):
        lb, scale, pad = letterbox(img, size_hw)
        batch[i] = (lb[:, :, ::-1].transpose(2, 0, 1)).astype(dtype) / 255.0
        meta.append((scale, pad))
    return batch, meta


def decode_output(
    raw: npt.NDArray[Any],
    fmt: str,
    conf_thr: float,
    nms_iou: float,
    max_det: int,
    meta: Sequence[tuple[float, tuple[float, float]]],
    image_shapes: Sequence[tuple[int, int]],
    class_filter: Sequence[int] | None = None,
) -> list[Detections]:
    """Decode a raw network output into per-image :class:`Detections` in original-crop pixels."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim == 2:
        raw = raw[None]
    results: list[Detections] = []
    for b in range(raw.shape[0]):
        pred = raw[b]
        if fmt == "nms_rows":  # (N, 6+): x1 y1 x2 y2 score cls
            boxes_l, scores, cls = pred[:, :4], pred[:, 4], pred[:, 5].astype(np.int32)
            do_nms = False
        else:
            min_cols = 6 if fmt == "yolov5" else 5
            if (pred.shape[1] < min_cols <= pred.shape[0]) or (
                pred.shape[0] < pred.shape[1] and pred.shape[0] >= min_cols
            ):  # (C, A) -> (A, C)
                pred = pred.T
            xywh = pred[:, :4]
            cls_scores = pred[:, 5:] * pred[:, 4:5] if fmt == "yolov5" else pred[:, 4:]
            cls = np.argmax(cls_scores, axis=1).astype(np.int32)
            scores = cls_scores[np.arange(len(cls_scores)), cls]
            boxes_l = np.stack(
                [
                    xywh[:, 0] - xywh[:, 2] / 2,
                    xywh[:, 1] - xywh[:, 3] / 2,
                    xywh[:, 0] + xywh[:, 2] / 2,
                    xywh[:, 1] + xywh[:, 3] / 2,
                ],
                axis=1,
            )
            do_nms = True
        mask = scores >= conf_thr
        if class_filter is not None:
            mask &= np.isin(cls, np.asarray(class_filter))
        boxes_l, scores, cls = boxes_l[mask], scores[mask], cls[mask]
        scale, (px, py) = meta[b]
        boxes = (boxes_l - np.array([px, py, px, py], dtype=np.float32)) / scale
        h, w = image_shapes[b]
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
        valid = ((boxes[:, 2] - boxes[:, 0]) > 0.5) & ((boxes[:, 3] - boxes[:, 1]) > 0.5)
        boxes, scores, cls = boxes[valid], scores[valid], cls[valid]
        if do_nms and len(boxes):
            keep = nms(boxes, scores, nms_iou, cls, max_det)
        else:
            keep = np.argsort(-scores, kind="stable")[:max_det]
        results.append(Detections(boxes[keep], scores[keep], cls[keep]))
    return results


class OnnxDetector:
    """Wraps an ``onnxruntime.InferenceSession``; handles FP32/FP16/INT8-QDQ graphs transparently
    (the input dtype is read from the graph), dynamic or fixed batch dimensions and warm-up."""

    def __init__(self, cfg: ModelConfig, session: ort.InferenceSession | None = None) -> None:
        self.cfg = cfg
        self.session = session if session is not None else self._create_session(cfg)
        inp = self.session.get_inputs()[0]
        self.input_name: str = inp.name
        self.input_dtype: type[np.floating[Any]] = (
            np.float16 if "float16" in inp.type else np.float32
        )
        shape = inp.shape
        self.static_batch: int | None = shape[0] if isinstance(shape[0], int) else None
        h = shape[2] if isinstance(shape[2], int) else cfg.input_size
        w = shape[3] if isinstance(shape[3], int) else cfg.input_size
        self.input_hw: tuple[int, int] = (int(h), int(w))
        self.chunk = self.static_batch or cfg.max_batch
        if cfg.warmup_iters:
            self.warmup(cfg.warmup_iters)

    @staticmethod
    def _create_session(cfg: ModelConfig) -> ort.InferenceSession:
        path = Path(cfg.path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")
        available = ort.get_available_providers()
        providers = [p for p in cfg.providers if p in available]
        if len(providers) != len(cfg.providers):
            log.warning("Providers %s unavailable; using %s", cfg.providers, providers or "CPU")
        if not providers:
            providers = ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if cfg.intra_op_threads:
            opts.intra_op_num_threads = cfg.intra_op_threads
        return ort.InferenceSession(str(path), sess_options=opts, providers=providers)

    def warmup(self, iters: int = 3) -> None:
        dummy = np.full((self.input_hw[0], self.input_hw[1], 3), PAD_VALUE, dtype=np.uint8)
        for _ in range(iters):
            self.detect_batch([dummy] * min(self.chunk, 2))

    def _run(self, batch: npt.NDArray[Any]) -> npt.NDArray[Any]:
        n = batch.shape[0]
        if self.static_batch is not None and n < self.static_batch:  # pad to the fixed batch
            pad = np.repeat(batch[-1:], self.static_batch - n, axis=0)
            batch = np.concatenate([batch, pad], axis=0)
        out = self.session.run(None, {self.input_name: batch})[0]
        return np.asarray(out)[:n]

    def detect_batch(self, images: Sequence[U8]) -> list[Detections]:
        results: list[Detections] = []
        for start in range(0, len(images), self.chunk):
            chunk = images[start : start + self.chunk]
            batch, meta = preprocess_batch(chunk, self.input_hw, self.input_dtype)
            raw = self._run(batch)
            results.extend(
                decode_output(
                    raw,
                    self.cfg.output_format,
                    self.cfg.conf_threshold,
                    self.cfg.nms_iou,
                    self.cfg.max_det,
                    meta,
                    [im.shape[:2] for im in chunk],
                    self.cfg.class_filter,
                )
            )
        return results

    def detect(self, image: U8) -> Detections:
        return self.detect_batch([image])[0]
