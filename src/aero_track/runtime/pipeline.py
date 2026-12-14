"""Orchestrator: capture -> (gmc) -> tile/detect/fuse -> track -> geometry -> viz/telemetry.

GMC runs *before* detection (it only needs the raw frame) so the adaptive tiler can plan ROI
crops around Kalman predictions that are already compensated for this frame's camera motion.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from aero_track.detection.engine import DetectionEngine
from aero_track.detection.fusion import make_fusion
from aero_track.detection.onnx_detector import OnnxDetector
from aero_track.detection.tiler import make_planner
from aero_track.domain.config import AppConfig
from aero_track.domain.geometry import CameraModel
from aero_track.domain.interfaces import (
    Detector,
    FusionStrategy,
    MotionEstimator,
    TilePlanner,
    Tracker,
)
from aero_track.domain.types import U8, FramePacket, MotionEstimate, TelemetryRecord, TrackState
from aero_track.runtime.capture import (
    is_file_source,
    iter_offline,
    open_capture,
    parse_source,
    start_live_capture,
)
from aero_track.runtime.profiler import TOTAL, StageProfiler
from aero_track.runtime.telemetry import JsonlTelemetryWriter
from aero_track.tracking.bytetrack import ByteTracker
from aero_track.tracking.gmc import GlobalMotionCompensator
from aero_track.viz.overlay import draw_frame


@dataclass(slots=True)
class FrameResult:
    record: TelemetryRecord
    tracks: list[TrackState]
    annotated: U8 | None


class Pipeline:
    def __init__(
        self,
        cfg: AppConfig,
        detector: Detector,
        *,
        camera: CameraModel | None = None,
        planner: TilePlanner | None = None,
        fusion: FusionStrategy | None = None,
        gmc: MotionEstimator | None = None,
        tracker: Tracker | None = None,
        profiler: StageProfiler | None = None,
        telemetry: JsonlTelemetryWriter | None = None,
    ) -> None:
        self.cfg = cfg
        self.camera = camera or CameraModel(cfg.camera)
        self.profiler = profiler or StageProfiler(cfg.runtime.profiler_window)
        self.engine = DetectionEngine(
            detector,
            planner or make_planner(cfg.tiling),
            fusion or make_fusion(cfg.tiling, cfg.model.max_det),
            edge_filter_px=cfg.tiling.edge_filter_px,
            timer=self.profiler.stage,
        )
        self.gmc: MotionEstimator = gmc or GlobalMotionCompensator(cfg.gmc)
        self.tracker: Tracker = tracker or ByteTracker(cfg.tracker, cfg.forecast)
        self.telemetry = telemetry
        self._n_processed = 0

    @classmethod
    def from_config(
        cls, cfg: AppConfig, detector: Detector | None = None, **kwargs: Any
    ) -> Pipeline:
        return cls(cfg, detector or OnnxDetector(cfg.model), **kwargs)

    def reset(self) -> None:
        self.gmc.reset()
        self.tracker.reset()
        self._n_processed = 0

    # ------------------------------------------------------------------ geometry stage
    def _attach_geometry(self, tracks: list[TrackState]) -> None:
        if not tracks:
            return
        pts: list[tuple[float, float]] = []
        spans: list[int] = []
        for t in tracks:
            pts.append(t.center)
            pts.extend((float(p[0]), float(p[1])) for p in t.forecast_centers)
            spans.append(1 + len(t.forecast_centers))
        angles = self.camera.pixels_to_angles(np.asarray(pts))
        i = 0
        for t, n in zip(tracks, spans, strict=True):
            t.yaw_deg, t.pitch_deg = float(angles[i, 0]), float(angles[i, 1])
            t.forecast_yaw_deg = angles[i + 1 : i + n, 0].astype(np.float32)
            t.forecast_pitch_deg = angles[i + 1 : i + n, 1].astype(np.float32)
            i += n

    # ------------------------------------------------------------------ one frame
    def process(self, packet: FramePacket, draw: bool = False) -> FrameResult:
        prof = self.profiler
        img = packet.image
        annotated: U8 | None = None
        n_tiles = 0
        n_dets = 0
        with prof.frame():
            with prof.stage("gmc"):
                motion: MotionEstimate = self.gmc.estimate(img, self.tracker.active_boxes())
            predicted = None
            if self.cfg.tiling.mode == "adaptive":
                with prof.stage("roi_predict"):
                    predicted = self.tracker.predicted_boxes(motion)
            res = self.engine.detect(img, self._n_processed, predicted)
            n_tiles, n_dets = len(res.tiles), len(res.detections)
            with prof.stage("track"):
                tracks = self.tracker.update(res.detections, packet.capture_ts_ns, motion)
            with prof.stage("geometry"):
                self._attach_geometry(tracks)
            if draw:
                with prof.stage("viz"):
                    out = self.cfg.output
                    annotated = draw_frame(
                        img,
                        tracks,
                        prof.summary(),
                        prof.effective_fps or prof.processing_fps,
                        hud=out.hud,
                        draw_tail=out.draw_tail,
                        draw_forecast=out.draw_forecast,
                        extra=f"tiles {n_tiles} drop {packet.dropped_before}",
                    )
        self._n_processed += 1

        stage_ms = prof.last_frame_ms
        now = time.monotonic_ns()
        record = TelemetryRecord(
            frame_id=packet.frame_id,
            capture_ts_ns=packet.capture_ts_ns,
            process_ts_ns=now,
            process_ms=stage_ms.get(TOTAL, 0.0),
            e2e_latency_ms=(now - packet.capture_ts_ns) / 1e6 if packet.is_live else None,
            dropped_frames=packet.dropped_before,
            n_tiles=n_tiles,
            n_detections=n_dets,
            stage_ms=stage_ms,
            motion=motion,
            tracks=tracks,
        )
        if self.telemetry is not None:
            self.telemetry.write(record)
        return FrameResult(record, tracks, annotated)

    def run(self, packets: Iterable[FramePacket], draw: bool = False) -> Iterable[FrameResult]:
        for p in packets:
            yield self.process(p, draw=draw)


# --------------------------------------------------------------------------- stream runner
def _packets_from_buffer(source: str | int, realtime_file: bool) -> Iterable[FramePacket]:
    buffer, thread = start_live_capture(source, realtime_file)
    try:
        while True:
            packet = buffer.get(timeout=2.0)
            if packet is None:
                if buffer.closed:
                    return
                continue
            yield packet
    finally:
        thread.stop()
        buffer.close()
        thread.join(timeout=2.0)


def run_stream(
    pipeline: Pipeline,
    source: str | int,
    *,
    realtime: bool | None = None,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Run a source through ``pipeline`` honoring ``cfg.output`` (video, display, telemetry).

    Live sources (camera index / URL) and ``realtime`` files use the drop-oldest threaded
    buffer; plain files are processed losslessly with stream-derived timestamps."""
    cfg = pipeline.cfg
    realtime = cfg.runtime.realtime if realtime is None else realtime
    max_frames = max_frames if max_frames is not None else cfg.runtime.max_frames
    src = parse_source(source)
    live = realtime or not is_file_source(src)
    packets = _packets_from_buffer(src, realtime) if live else iter_offline(src)

    draw = cfg.output.video_path is not None or cfg.output.display
    writer: cv2.VideoWriter | None = None
    display = cfg.output.display
    total_drops = 0
    n = 0
    try:
        for packet in packets:
            result = pipeline.process(packet, draw=draw)
            total_drops += packet.dropped_before
            n += 1
            if result.annotated is not None:
                frame = result.annotated
                if cfg.output.video_path is not None and writer is None:
                    cap = open_capture(src) if is_file_source(src) else None
                    fps = (cap.get(cv2.CAP_PROP_FPS) if cap else 0.0) or 30.0
                    if cap:
                        cap.release()
                    cfg.output.video_path.parent.mkdir(parents=True, exist_ok=True)
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(cfg.output.video_path),
                        cv2.VideoWriter.fourcc(*cfg.output.video_codec),
                        fps,
                        (w, h),
                    )
                if writer is not None:
                    writer.write(frame)
                if display:
                    try:
                        cv2.imshow("aero-track", frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    except cv2.error:  # headless build
                        display = False
            if max_frames is not None and n >= max_frames:
                break
    finally:
        if writer is not None:
            writer.release()
        if cfg.output.display:
            with contextlib.suppress(cv2.error):
                cv2.destroyAllWindows()
        if pipeline.telemetry is not None:
            pipeline.telemetry.close()
    return {"frames": n, "dropped_frames": total_drops, "profile": pipeline.profiler.report()}
