import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from aero_track.domain.config import AppConfig, GMCConfig, load_camera_config, load_config
from aero_track.domain.types import FramePacket, TelemetryRecord, TrackState, TrackStatus
from aero_track.runtime.profiler import TOTAL, StageProfiler
from aero_track.runtime.telemetry import JsonlTelemetryWriter
from aero_track.viz.overlay import color_for_id, draw_frame

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- config
def test_shipped_configs_validate() -> None:
    d = load_config(ROOT / "configs" / "default.yaml")
    e = load_config(ROOT / "configs" / "adaptive_edge.yaml")
    assert d.tiling.mode == "full" and e.tiling.mode == "adaptive"
    assert e.model.precision == "int8" and e.tracker.iou_expand_ratio == 0.2
    assert e.model.class_names == d.model.class_names  # inherited through `extends`
    assert d.camera.width == 1920 and len(d.camera.dist_coeffs) == 5
    assert load_camera_config(ROOT / "configs" / "camera_intrinsics.yaml") == d.camera


def test_overrides_and_validation_errors(tmp_path: Path) -> None:
    cfg = load_config(
        ROOT / "configs" / "default.yaml",
        {"tiling": {"mode": "static"}, "tracker": {"min_hits": 1}},
    )
    assert (
        cfg.tiling.mode == "static"
        and cfg.tracker.min_hits == 1
        and cfg.tracker.max_age_frames == 30
    )
    with pytest.raises(ValueError):
        load_config(ROOT / "configs" / "default.yaml", {"tiling": {"mode": "bogus"}})
    with pytest.raises(ValueError):
        load_config(
            ROOT / "configs" / "default.yaml", {"tiling": {"unknown_key": 1}}
        )  # extra=forbid
    with pytest.raises(ValueError):
        GMCConfig(osd_regions=[[0.5, 0.0, 0.2, 1.0]])
    with pytest.raises(ValueError):
        load_config(ROOT / "configs" / "default.yaml", {"tiling": {"overlap": 1.0}})
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n")
    with pytest.raises(ValueError):
        load_config(bad)
    no_cam = tmp_path / "nocam.yaml"
    no_cam.write_text(yaml.safe_dump({"model": {"path": "m.onnx"}}))
    with pytest.raises(ValueError):
        load_config(no_cam)


def test_configs_contain_no_absolute_paths() -> None:
    for f in (ROOT / "configs").glob("*.yaml"):
        text = f.read_text()
        assert ":\\" not in text and "/home/" not in text and "/Users/" not in text, f
    assert isinstance(AppConfig.model_json_schema(), dict)


# ----------------------------------------------------------------------------- profiler
class FakeClock:
    def __init__(self) -> None:
        self.t = 0

    def __call__(self) -> int:
        return self.t


def test_profiler_percentiles_and_fps() -> None:
    clock = FakeClock()
    prof = StageProfiler(window=1000, clock_ns=clock)
    for i in range(100):
        with prof.frame():
            with prof.stage("detect"):
                clock.t += (i + 1) * 1_000_000  # 1..100 ms
            with prof.stage("track"):
                clock.t += 2_000_000
        clock.t += 5_000_000  # idle gap between frames
    st = prof.stats("detect")
    assert st is not None and st.count == 100
    assert st.mean_ms == pytest.approx(50.5)
    assert st.p50_ms == pytest.approx(50.5)
    assert st.p95_ms == pytest.approx(95.05)
    assert st.p99_ms == pytest.approx(99.01)
    assert st.max_ms == 100.0
    total = prof.stats(TOTAL)
    assert total is not None and total.mean_ms == pytest.approx(52.5)
    assert prof.processing_fps == pytest.approx(1000 / 52.5)
    span_s = (
        sum(range(1, 101)) * 1e-3 + 100 * 2e-3 + 99 * 5e-3
    ) - 0.0  # first frame end -> last frame end
    first_frame_ms = 1 + 2
    span_s -= first_frame_ms * 1e-3
    assert prof.effective_fps == pytest.approx(99 / span_s, rel=1e-6)
    assert prof.effective_fps < prof.processing_fps  # idle gaps lower wall-clock throughput
    rep = prof.report()
    assert set(rep["stages"]) == {"detect", "track", TOTAL}  # type: ignore[arg-type]
    assert prof.last_frame_ms["track"] == pytest.approx(2.0)
    prof.reset()
    assert prof.stats("detect") is None and prof.effective_fps == 0.0 and prof.processing_fps == 0.0


def test_profiler_window_is_rolling() -> None:
    prof = StageProfiler(window=10)
    for i in range(50):
        prof.record("x", float(i))
    st = prof.stats("x")
    assert st is not None and st.count == 10 and st.mean_ms == pytest.approx(44.5)


def test_profiler_stage_records_even_on_exception() -> None:
    prof = StageProfiler()
    with pytest.raises(RuntimeError), prof.stage("boom"):
        raise RuntimeError
    assert prof.stats("boom") is not None


# ----------------------------------------------------------------------------- telemetry
def make_track(i: int = 1) -> TrackState:
    return TrackState(
        i,
        np.array([10, 20, 30, 50], np.float32),
        0.8,
        3,
        TrackStatus.CONFIRMED,
        5,
        5,
        0,
        velocity=np.array([1.5, -2.0], np.float32),
        tail=np.array([[5, 5], [6, 6]], np.float32),
        forecast_centers=np.array([[21, 36], [22, 37]], np.float32),
        yaw_deg=1.25,
        pitch_deg=-0.5,
        forecast_yaw_deg=np.array([1.3, 1.35], np.float32),
        forecast_pitch_deg=np.array([-0.5, -0.52], np.float32),
    )


def test_jsonl_telemetry_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "t.jsonl"
    nan_track = make_track(2)
    nan_track.yaw_deg = float("nan")
    with JsonlTelemetryWriter(path, flush_every=2) as w:
        for k in range(5):
            w.write(
                TelemetryRecord(
                    k,
                    100 + k,
                    200 + k,
                    12.5,
                    None if k else 33.3,
                    k,
                    4,
                    2,
                    {"detect": 8.1234567},
                    None,
                    [make_track(1), nan_track],
                )
            )
        assert w.count == 5
    lines = path.read_text().splitlines()
    assert len(lines) == 5
    recs = [json.loads(line) for line in lines]
    assert [r["frame_id"] for r in recs] == list(range(5))
    assert recs[0]["e2e_latency_ms"] == 33.3 and recs[1]["e2e_latency_ms"] is None
    t0 = recs[0]["tracks"][0]
    assert (
        t0["yaw_deg"] == 1.25
        and t0["box_xyxy"] == [10.0, 20.0, 30.0, 50.0]
        and t0["status"] == "confirmed"
    )
    assert t0["forecast"]["centers_px"] == [[21.0, 36.0], [22.0, 37.0]]
    assert recs[0]["tracks"][1]["yaw_deg"] is None  # NaN -> null (valid JSON)
    assert recs[0]["stage_ms"]["detect"] == 8.123
    with pytest.raises(ValueError):
        w.write(TelemetryRecord(9, 0, 0, 0.0, None, 0, 0, 0))


# ----------------------------------------------------------------------------- overlay
def test_overlay_draws_everything_without_error() -> None:
    img = np.zeros((480, 640, 3), np.uint8)
    t = make_track()
    t.box = np.array([300, 200, 340, 240], np.float32)
    t.tail = np.array([[300, 300], [310, 290], [320, 220]], np.float32)
    t.forecast_centers = np.array([[330, 215], [340, 210], [350, 205]], np.float32)
    coasting = make_track(2)
    coasting.status, coasting.time_since_update = TrackStatus.LOST, 2
    prof = StageProfiler()
    for _ in range(3):
        with prof.frame(), prof.stage("detect"):
            pass
    out = draw_frame(img, [t, coasting], prof.summary(), 29.7, extra="tiles 4")
    assert out is img and img.any()
    blank = np.zeros((480, 640, 3), np.uint8)
    draw_frame(blank, [], None, hud=True)  # "NO TARGET" path
    assert blank.any()
    off = np.zeros((480, 640, 3), np.uint8)
    draw_frame(off, [], None, hud=False)
    assert not off.any()
    assert color_for_id(1) != color_for_id(2) and all(0 <= c <= 255 for c in color_for_id(99))


def test_frame_packet_is_slotted() -> None:
    p = FramePacket(1, np.zeros((1, 1, 3), np.uint8), 5)
    with pytest.raises(AttributeError):
        p.bogus = 1  # type: ignore[attr-defined]
