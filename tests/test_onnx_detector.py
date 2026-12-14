from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")
from aero_track.detection.onnx_detector import (
    OnnxDetector,
    decode_output,
    letterbox,
    preprocess_batch,
)
from aero_track.domain.config import ModelConfig
from helpers import build_const_onnx

# YOLOv8-style head, 1 class, 64x64 network input. Columns are anchors: cx, cy, w, h, score.
ROWS = [
    [32.0, 32.5, 10.0],  # cx
    [32.0, 32.0, 10.0],  # cy
    [16.0, 16.0, 8.0],  # w
    [16.0, 16.0, 8.0],  # h
    [0.90, 0.60, 0.05],  # score (3rd below threshold, 2nd is an NMS duplicate of the 1st)
]


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    return build_const_onnx(tmp_path / "head.onnx", ROWS, size=64)


def cfg_for(path: Path, **kw: object) -> ModelConfig:
    return ModelConfig(
        path=path, input_size=64, warmup_iters=1, conf_threshold=0.25, nms_iou=0.5, **kw
    )  # type: ignore[arg-type]


def test_letterbox_geometry() -> None:
    img = np.zeros((50, 100, 3), np.uint8)
    out, scale, (px, py) = letterbox(img, (64, 64))
    assert out.shape == (64, 64, 3)
    assert scale == pytest.approx(0.64)
    assert px == 0 and py == pytest.approx(16, abs=1)
    assert out[0, 0, 0] == 114  # padding colour


def test_preprocess_layout_and_range() -> None:
    img = np.zeros((64, 64, 3), np.uint8)
    img[..., 2] = 255  # pure red in BGR
    batch, meta = preprocess_batch([img, img], (64, 64))
    assert batch.shape == (2, 3, 64, 64) and batch.dtype == np.float32
    assert batch[0, 0].min() == pytest.approx(1.0)  # RGB channel 0 is red
    assert batch[0, 2].max() == 0.0
    assert len(meta) == 2


def test_decode_maps_back_to_crop_pixels_and_applies_nms() -> None:
    raw = np.array(ROWS, np.float32)[None]  # (1, 5, 3)
    meta = [(0.5, (0.0, 0.0))]  # crop was 128x128 downscaled 2x into 64x64
    (d,) = decode_output(raw, "yolov8", 0.25, 0.5, 100, meta, [(128, 128)])
    assert len(d) == 1  # low-score anchor filtered, duplicate suppressed
    np.testing.assert_allclose(d.boxes[0], [48, 48, 80, 80], atol=1e-4)
    assert d.scores[0] == pytest.approx(0.9)


def test_decode_clips_and_handles_formats() -> None:
    rows = np.array([[0, 0, 100, 100, 0.8, 2.0]], np.float32)  # nms_rows x1 y1 x2 y2 score cls
    (d,) = decode_output(rows[None], "nms_rows", 0.5, 0.5, 10, [(1.0, (0.0, 0.0))], [(50, 60)])
    np.testing.assert_allclose(d.boxes[0], [0, 0, 60, 50])
    assert d.class_ids[0] == 2
    v5 = np.array([[32, 32, 10, 10, 0.9, 0.1, 0.8]], np.float32)  # cx cy w h obj c0 c1 (A,C)
    (d5,) = decode_output(
        v5[None].transpose(0, 2, 1), "yolov5", 0.5, 0.5, 10, [(1.0, (0.0, 0.0))], [(64, 64)]
    )
    assert d5.class_ids[0] == 1 and d5.scores[0] == pytest.approx(0.72, abs=1e-6)
    assert (
        len(
            decode_output(
                np.zeros((1, 5, 4), np.float32),
                "yolov8",
                0.5,
                0.5,
                10,
                [(1.0, (0.0, 0.0))],
                [(64, 64)],
            )[0]
        )
        == 0
    )
    (df,) = decode_output(
        np.array(ROWS, np.float32)[None],
        "yolov8",
        0.25,
        0.5,
        10,
        [(1.0, (0.0, 0.0))],
        [(64, 64)],
        class_filter=[5],
    )
    assert len(df) == 0


def test_onnx_detector_dynamic_batch_end_to_end(model_path: Path) -> None:
    det = OnnxDetector(cfg_for(model_path, max_batch=2))
    assert det.static_batch is None and det.input_hw == (64, 64) and det.chunk == 2
    crops = [np.full((128, 128, 3), 50, np.uint8) for _ in range(5)]  # 5 crops -> 3 chunks of <=2
    out = det.detect_batch(crops)
    assert len(out) == 5
    for d in out:
        assert len(d) == 1
        np.testing.assert_allclose(d.boxes[0], [48, 48, 80, 80], atol=1e-3)
    # different crop size -> different back-projection
    (small,) = det.detect_batch([np.full((64, 64, 3), 50, np.uint8)])
    np.testing.assert_allclose(small.boxes[0], [24, 24, 40, 40], atol=1e-3)
    assert det.detect_batch([]) == []
    assert len(det.detect(crops[0])) == 1


def test_missing_model_and_provider_fallback(tmp_path: Path, model_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        OnnxDetector(cfg_for(tmp_path / "nope.onnx"))
    det = OnnxDetector(
        cfg_for(model_path, providers=["TensorrtExecutionProvider", "CPUExecutionProvider"])
    )
    assert "CPUExecutionProvider" in det.session.get_providers()


def test_fp16_export_runs_and_matches_fp32(model_path: Path, tmp_path: Path) -> None:
    from aero_track.detection.export import convert_fp16

    fp16 = convert_fp16(model_path, tmp_path / "head_fp16.onnx")
    a = OnnxDetector(cfg_for(model_path)).detect(np.full((64, 64, 3), 9, np.uint8))
    b = OnnxDetector(cfg_for(fp16)).detect(np.full((64, 64, 3), 9, np.uint8))
    assert len(a) == len(b) == 1
    np.testing.assert_allclose(a.boxes, b.boxes, atol=0.1)


def test_calibration_reader_yields_model_inputs(tmp_path: Path) -> None:
    import cv2

    from aero_track.detection.export import ImageCalibrationReader, iter_calibration_images

    for i in range(4):
        cv2.imwrite(
            str(tmp_path / f"{i}.jpg"),
            np.random.default_rng(i).integers(0, 255, (120, 200, 3), dtype=np.uint8),
        )
    paths = iter_calibration_images(tmp_path, 3)
    reader = ImageCalibrationReader("images", paths, (64, 64), crop_size=100)
    batches = []
    while (b := reader.get_next()) is not None:
        batches.append(b["images"])
    assert len(batches) == len(paths) and batches[0].shape == (1, 3, 64, 64)
    reader.rewind()
    assert reader.get_next() is not None
    with pytest.raises(FileNotFoundError):
        iter_calibration_images(tmp_path / "empty_missing", 3)
