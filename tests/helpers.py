"""Shared test fixtures: synthetic ONNX model, synthetic aerial scene, blob 'detector'."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from aero_track.domain.config import (
    AppConfig,
    CameraConfig,
    ModelConfig,
    TilingConfig,
    TrackerConfig,
)
from aero_track.domain.types import Detections


def build_const_onnx(path: Path, rows: Sequence[Sequence[float]], size: int = 64) -> Path:
    """ONNX graph with dynamic batch whose output is the constant ``rows`` (C, A) tiled over the
    batch - a stand-in for a YOLOv8 head: images [N,3,size,size] -> output0 [N,C,A]."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    arr = np.asarray(rows, dtype=np.float32)
    c, a = arr.shape
    nodes = [
        helper.make_node("Shape", ["images"], ["shape"]),
        helper.make_node("Gather", ["shape", "idx0"], ["batch"], axis=0),
        helper.make_node("Concat", ["batch", "tail"], ["out_shape"], axis=0),
        helper.make_node("Expand", ["const_out", "out_shape"], ["output0"]),
    ]
    inits = [
        numpy_helper.from_array(np.array([0], dtype=np.int64), "idx0"),
        numpy_helper.from_array(np.array([c, a], dtype=np.int64), "tail"),
        numpy_helper.from_array(arr[None], "const_out"),
    ]
    graph = helper.make_graph(
        nodes,
        "const_head",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["N", 3, size, size])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, ["N", c, a])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def make_cfg(mode: str = "full", **tiling: object) -> AppConfig:
    return AppConfig(
        camera=CameraConfig(
            width=640,
            height=480,
            fx=500.0,
            fy=500.0,
            cx=320.0,
            cy=240.0,
            dist_coeffs=[-0.05, 0.01, 0.0, 0.0, 0.0],
        ),
        model=ModelConfig(path=Path("unused.onnx"), warmup_iters=0),
        tiling=TilingConfig(
            mode=mode,
            tile_size=320,
            overlap=0.25,
            keyframe_interval=5,  # type: ignore[arg-type]
            roi_min_size=160,
            **tiling,
        ),  # type: ignore[arg-type]
        tracker=TrackerConfig(min_hits=2, nominal_fps=30),
    )


class Scene:
    """Dark textured world viewed through a panning 640x480 window with bright square targets."""

    W, H = 640, 480
    TARGET = 16

    def __init__(
        self, n_frames: int = 40, pan: tuple[float, float] = (2.0, 1.0), seed: int = 0
    ) -> None:
        rng = np.random.default_rng(seed)
        bg = rng.integers(0, 256, (self.H + 300, self.W + 300), dtype=np.uint8)
        bg = cv2.GaussianBlur(bg, (0, 0), 1.5)
        bg = cv2.normalize(bg, None, 0, 140, cv2.NORM_MINMAX)
        self.bg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
        self.n = n_frames
        self.pan = pan
        # world positions (centre) and velocities in world px/frame
        self.start = np.array([[150.0, 160.0], [420.0, 200.0], [300.0, 330.0]]) + 100
        self.vel = np.array([[3.0, 0.0], [-2.0, 1.0], [0.0, -2.0]])

    def offset(self, t: int) -> np.ndarray:
        return np.array([50 + self.pan[0] * t, 50 + self.pan[1] * t])

    def centers(self, t: int) -> np.ndarray:
        """Target centres in image coordinates at frame t."""
        return self.start + self.vel * t - self.offset(t)

    def frame(self, t: int) -> np.ndarray:
        ox, oy = self.offset(t).astype(int)
        img = self.bg[oy : oy + self.H, ox : ox + self.W].copy()
        for cx, cy in self.centers(t):
            h = self.TARGET // 2
            cv2.rectangle(
                img, (int(cx) - h, int(cy) - h), (int(cx) + h, int(cy) + h), (255, 255, 255), -1
            )
        return img

    def write_video(self, path: Path, fps: float = 30.0) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (self.W, self.H))
        for t in range(self.n):
            vw.write(self.frame(t))
        vw.release()
        return path


class BlobDetector:
    """Test double implementing the ``Detector`` protocol: bright (>200) connected components."""

    def __init__(self) -> None:
        self.calls = 0
        self.crops_seen: list[tuple[int, int]] = []

    def detect_batch(self, images: Sequence[np.ndarray]) -> list[Detections]:
        self.calls += 1
        out: list[Detections] = []
        for img in images:
            self.crops_seen.append(img.shape[:2])
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            mask = (gray > 200).astype(np.uint8)
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            boxes, scores = [], []
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                if area >= 20:
                    boxes.append([x, y, x + w, y + h])
                    scores.append(0.9)
            out.append(
                Detections(
                    np.array(boxes, np.float32),
                    np.array(scores, np.float32),
                    np.zeros(len(boxes), np.int32),
                )
            )
        return out
