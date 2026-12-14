"""Model export: PyTorch -> ONNX FP32, ONNX FP32 -> FP16, ONNX FP32 -> INT8 (static QDQ)."""

from __future__ import annotations

import logging
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from aero_track.detection.onnx_detector import letterbox

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def export_pt_to_onnx(
    weights: Path, out_path: Path, imgsz: int = 640, dynamic: bool = True, opset: int = 17
) -> Path:
    """Export Ultralytics weights to ONNX FP32 with dynamic batch (and spatial) axes."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - optional extra
        raise RuntimeError("Export needs: pip install 'aero-track-cv[train]'") from exc
    produced = Path(
        YOLO(str(weights)).export(
            format="onnx", imgsz=imgsz, dynamic=dynamic, simplify=True, opset=opset, half=False
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if produced.resolve() != out_path.resolve():
        shutil.move(str(produced), str(out_path))
    return out_path


def convert_fp16(src: Path, dst: Path, keep_io_types: bool = True) -> Path:
    """FP32 -> FP16 weights/activations. ``keep_io_types`` keeps FP32 I/O with inserted casts."""
    import onnx

    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16
    except ImportError:  # pragma: no cover
        from onnxconverter_common.float16 import convert_float_to_float16
    model = onnx.load(str(src))
    fp16 = convert_float_to_float16(model, keep_io_types=keep_io_types)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(fp16, str(dst))
    return dst


def iter_calibration_images(root: Path, limit: int) -> list[Path]:
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"no calibration images under {root}")
    step = max(1, len(paths) // limit)
    return paths[::step][:limit]


class ImageCalibrationReader:
    """``CalibrationDataReader`` over letterboxed (optionally cropped) images."""

    def __init__(
        self,
        input_name: str,
        image_paths: list[Path],
        input_hw: tuple[int, int],
        crop_size: int | None = None,
        seed: int = 0,
    ) -> None:
        self.input_name = input_name
        self.paths = image_paths
        self.input_hw = input_hw
        self.crop_size = crop_size
        self.rng = np.random.default_rng(seed)
        self._iter: Iterator[dict[str, Any]] = self._gen()

    def _gen(self) -> Iterator[dict[str, Any]]:
        for p in self.paths:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            if self.crop_size and min(img.shape[:2]) > self.crop_size:
                h, w = img.shape[:2]
                y0 = int(self.rng.integers(0, h - self.crop_size + 1))
                x0 = int(self.rng.integers(0, w - self.crop_size + 1))
                img = img[y0 : y0 + self.crop_size, x0 : x0 + self.crop_size]
            lb, _, _ = letterbox(np.asarray(img, dtype=np.uint8), self.input_hw)
            x = (lb[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0)[None]
            yield {self.input_name: x}

    def get_next(self) -> dict[str, Any] | None:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = self._gen()


def quantize_int8(
    src: Path,
    dst: Path,
    calib_dir: Path,
    input_hw: tuple[int, int] = (640, 640),
    n_samples: int = 200,
    crop_size: int | None = None,
    per_channel: bool = True,
) -> Path:
    """Static INT8 (QDQ) quantization with MinMax calibration on real images."""
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    sess = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    reader = ImageCalibrationReader(
        input_name, iter_calibration_images(calib_dir, n_samples), input_hw, crop_size
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        str(src),
        str(dst),
        reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )
    return dst
