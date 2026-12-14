"""Validated Pydantic v2 configuration schemas and YAML loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --------------------------------------------------------------------------- camera
_PINHOLE_COEFF_COUNTS = {0, 4, 5, 8, 12, 14}


class CameraConfig(_Strict):
    """Pinhole (Brown-Conrady) or fisheye (equidistant, 4 coeffs) intrinsics."""

    width: PositiveInt
    height: PositiveInt
    fx: PositiveFloat
    fy: PositiveFloat
    cx: float
    cy: float
    dist_coeffs: list[float] = Field(default_factory=list)
    model: Literal["pinhole", "fisheye"] = "pinhole"

    @model_validator(mode="after")
    def _check_coeffs(self) -> CameraConfig:
        n = len(self.dist_coeffs)
        if self.model == "fisheye" and n not in (0, 4):
            raise ValueError("fisheye model requires exactly 4 distortion coefficients")
        if self.model == "pinhole" and n not in _PINHOLE_COEFF_COUNTS:
            raise ValueError(
                f"pinhole model supports {sorted(_PINHOLE_COEFF_COUNTS)} coeffs, got {n}"
            )
        return self


# --------------------------------------------------------------------------- detection
class ModelConfig(_Strict):
    path: Path
    input_size: PositiveInt = 640  # square network input if the ONNX input is dynamic
    precision: Literal["fp32", "fp16", "int8"] = (
        "fp32"  # informative; runtime dtype is read from the graph
    )
    output_format: Literal["yolov8", "yolov5", "nms_rows"] = "yolov8"
    conf_threshold: float = Field(0.2, ge=0.0, le=1.0)
    nms_iou: float = Field(0.5, gt=0.0, le=1.0)
    max_det: PositiveInt = 300
    max_batch: PositiveInt = 8
    warmup_iters: int = Field(3, ge=0)
    providers: list[str] = Field(default_factory=lambda: ["CPUExecutionProvider"])
    intra_op_threads: int | None = Field(None, ge=1)
    class_names: list[str] = Field(default_factory=list)
    class_filter: list[int] | None = None


class TilingConfig(_Strict):
    mode: Literal["full", "static", "adaptive"] = "full"
    tile_size: PositiveInt = 640
    overlap: float = Field(0.2, ge=0.0, lt=1.0)
    include_global: bool = (
        True  # also run a downscaled full frame (catches objects larger than a tile)
    )
    edge_filter_px: float = Field(2.0, ge=0.0)  # drop boxes cut by *internal* tile borders
    # adaptive-only
    keyframe_interval: PositiveInt = 15
    roi_margin: float = Field(1.0, ge=0.0)  # ROI half-side = box_side * (0.5 + margin)
    roi_min_size: PositiveInt = 320
    roi_max_size: PositiveInt = 1280
    roi_max_count: PositiveInt = 6
    idle_full_frame: bool = True  # no tracks on a non-keyframe -> cheap full-frame pass
    # fusion
    fusion: Literal["nms", "wbf"] = "nms"
    fusion_iou: float = Field(0.55, gt=0.0, le=1.0)
    wbf_conf_type: Literal["avg", "max", "box_and_model_avg"] = "avg"
    wbf_skip_threshold: float = Field(0.0, ge=0.0, le=1.0)


# --------------------------------------------------------------------------- tracking
class KalmanConfig(_Strict):
    """Noise scales are relative to the box height so one tuning works across ranges."""

    pos_acc_std: PositiveFloat = 4.0  # centre acceleration std  [box-heights / s^2]
    size_acc_std: PositiveFloat = 0.5  # w/h "acceleration" std   [box-heights / s^2]
    meas_std_pos: PositiveFloat = 0.08  # centre measurement std   [box-heights]
    meas_std_size: PositiveFloat = 0.12  # w/h measurement std      [box-heights]
    init_vel_std: PositiveFloat = 6.0  # initial velocity std     [box-heights / s]
    min_box_size: PositiveFloat = 2.0  # px; clamps w/h after prediction


class TrackerConfig(_Strict):
    nominal_fps: PositiveFloat = 30.0
    track_high_thresh: float = Field(0.4, ge=0.0, le=1.0)
    track_low_thresh: float = Field(0.1, ge=0.0, le=1.0)
    new_track_thresh: float = Field(0.5, ge=0.0, le=1.0)
    first_match_iou: float = Field(0.2, ge=0.0, le=1.0)
    second_match_iou: float = Field(0.3, ge=0.0, le=1.0)
    unconfirmed_match_iou: float = Field(0.3, ge=0.0, le=1.0)
    iou_expand_ratio: float = Field(0.0, ge=0.0, le=1.0)  # buffered IoU for tiny targets
    max_age_frames: PositiveInt = 30
    min_hits: PositiveInt = 3
    tentative_max_age: int = Field(1, ge=0)
    class_aware: bool = True
    emit_max_coast: int = Field(0, ge=0)  # also emit confirmed tracks coasting <= N frames
    tail_length: PositiveInt = 30
    kalman: KalmanConfig = Field(default_factory=KalmanConfig)

    @model_validator(mode="after")
    def _check_thresholds(self) -> TrackerConfig:
        if self.track_low_thresh > self.track_high_thresh:
            raise ValueError("track_low_thresh must be <= track_high_thresh")
        return self


class GMCConfig(_Strict):
    enabled: bool = True
    scale: float = Field(0.5, gt=0.0, le=1.0)  # working-resolution factor
    max_corners: PositiveInt = 300
    quality_level: float = Field(0.01, gt=0.0, lt=1.0)
    min_distance: float = Field(8.0, gt=0.0)
    block_size: PositiveInt = 3
    lk_win_size: PositiveInt = 21
    lk_levels: int = Field(3, ge=0)
    fb_check: bool = True  # forward-backward LK consistency filter
    ransac_thresh: PositiveFloat = 2.0  # px at working resolution
    min_inliers: PositiveInt = 10
    min_inlier_ratio: float = Field(0.3, ge=0.0, le=1.0)
    box_mask_margin: float = Field(0.25, ge=0.0)  # inflate excluded track boxes by this ratio
    # Static overlay regions (OSD / watermark / gimbal frame), normalised [x0, y0, x1, y1].
    osd_regions: list[list[float]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_regions(self) -> GMCConfig:
        for r in self.osd_regions:
            if len(r) != 4 or not (0 <= r[0] < r[2] <= 1 and 0 <= r[1] < r[3] <= 1):
                raise ValueError(
                    f"osd region must be normalised [x0,y0,x1,y1] with x0<x1,y0<y1: {r}"
                )
        return self


class ForecastConfig(_Strict):
    horizon_frames: PositiveInt = 10


# --------------------------------------------------------------------------- runtime
class RuntimeConfig(_Strict):
    source: str | None = None  # file path, camera index, or stream URL (CLI may override)
    realtime: bool = False  # pace file playback to its fps and use the drop-oldest buffer
    max_frames: PositiveInt | None = None
    profiler_window: PositiveInt = 2000


class OutputConfig(_Strict):
    telemetry_path: Path | None = None
    video_path: Path | None = None
    display: bool = False
    hud: bool = True
    draw_tail: bool = True
    draw_forecast: bool = True
    video_codec: str = Field("mp4v", min_length=4, max_length=4)


class AppConfig(_Strict):
    camera: CameraConfig
    model: ModelConfig
    tiling: TilingConfig = Field(default_factory=TilingConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    gmc: GMCConfig = Field(default_factory=GMCConfig)
    forecast: ForecastConfig = Field(default_factory=ForecastConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)


# --------------------------------------------------------------------------- loading
def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def load_camera_config(path: str | Path) -> CameraConfig:
    """Load a camera YAML (either ``camera: {...}`` or a bare mapping)."""
    data = _read_yaml(Path(path))
    return CameraConfig.model_validate(data.get("camera", data))


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> AppConfig:
    """Load and validate an application config.

    * ``extends: other.yaml`` (relative to this file) merges a parent config first.
    * ``camera_file: camera.yaml`` (relative to this file) is loaded into ``camera``.
    * ``overrides`` (nested dict) is merged last, e.g. from CLI flags.
    """
    path = Path(path)
    raw = _read_yaml(path)
    parent = raw.pop("extends", None)
    if parent is not None:
        raw = deep_merge(_read_yaml(path.parent / parent), raw)
    camera_file = raw.pop("camera_file", None)
    if camera_file is not None and "camera" not in raw:
        cam = _read_yaml(path.parent / camera_file)
        raw["camera"] = cam.get("camera", cam)
    if overrides:
        raw = deep_merge(raw, overrides)
    return AppConfig.model_validate(raw)
