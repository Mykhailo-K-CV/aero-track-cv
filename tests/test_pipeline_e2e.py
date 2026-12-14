import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from aero_track.cli import app
from aero_track.domain.types import FramePacket
from aero_track.runtime.pipeline import Pipeline, run_stream
from aero_track.runtime.telemetry import JsonlTelemetryWriter
from helpers import BlobDetector, Scene, build_const_onnx, make_cfg


@pytest.mark.parametrize("mode", ["full", "static", "adaptive"])
def test_pipeline_tracks_three_targets_under_camera_pan(mode: str, tmp_path: Path) -> None:
    scene = Scene(n_frames=30, pan=(2.0, 1.0))
    cfg = make_cfg(mode)
    tel_path = tmp_path / f"{mode}.jsonl"
    det = BlobDetector()
    with JsonlTelemetryWriter(tel_path) as tel:
        pipe = Pipeline(cfg, det, telemetry=tel)
        results = []
        for t in range(scene.n):
            pkt = FramePacket(t, scene.frame(t), int(t / 30.0 * 1e9))
            results.append(pipe.process(pkt, draw=(t == scene.n - 1)))

    # By the final frame all 3 targets are confirmed with valid angular offsets & forecasts.
    final = results[-1]
    assert len(final.tracks) == 3
    assert final.annotated is not None and final.annotated.shape == (scene.H, scene.W, 3)
    for tr in final.tracks:
        assert np.isfinite(tr.yaw_deg) and np.isfinite(tr.pitch_deg)
        assert tr.forecast_centers.shape == (cfg.forecast.horizon_frames, 2)
        assert tr.forecast_yaw_deg.shape == (cfg.forecast.horizon_frames,)
        assert tr.forecast_pitch_deg.shape == (cfg.forecast.horizon_frames,)

    # IDs stay stable across the second half of the clip (no churn).
    mid_ids = {tr.track_id for tr in results[15].tracks}
    end_ids = {tr.track_id for tr in final.tracks}
    assert mid_ids == end_ids and len(end_ids) == 3

    # Telemetry file has one valid JSON record per frame.
    lines = tel_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == scene.n
    last_rec = json.loads(lines[-1])
    assert len(last_rec["tracks"]) == 3
    assert last_rec["motion"]["valid"] is True
    assert last_rec["motion"]["dx"] == pytest.approx(-scene.pan[0], abs=0.8)
    assert last_rec["motion"]["dy"] == pytest.approx(-scene.pan[1], abs=0.8)


def test_adaptive_tiling_runs_fewer_tiles_than_static() -> None:
    scene = Scene(n_frames=25, pan=(1.0, 0.5))
    tiles_by_mode: dict[str, int] = {}
    for mode in ("static", "adaptive"):
        pipe = Pipeline(make_cfg(mode), BlobDetector())
        total = 0
        for t in range(scene.n):
            res = pipe.process(FramePacket(t, scene.frame(t), int(t / 30.0 * 1e9)))
            total += res.record.n_tiles
        tiles_by_mode[mode] = total
    assert tiles_by_mode["adaptive"] < tiles_by_mode["static"]


def test_run_stream_offline_and_realtime_with_video_output(tmp_path: Path) -> None:
    scene = Scene(n_frames=20, pan=(1.0, 0.0))
    vid_in = scene.write_video(tmp_path / "in.avi", fps=30.0)
    vid_out = tmp_path / "out.avi"
    tel_out = tmp_path / "tel.jsonl"

    cfg = make_cfg("adaptive")
    cfg.output.video_path = vid_out
    cfg.output.video_codec = "MJPG"
    cfg.output.telemetry_path = tel_out

    pipe = Pipeline(cfg, BlobDetector(), telemetry=JsonlTelemetryWriter(tel_out))
    summary = run_stream(pipe, str(vid_in), realtime=False)
    assert summary["frames"] == scene.n
    assert summary["dropped_frames"] == 0
    assert vid_out.is_file() and vid_out.stat().st_size > 0
    cap = cv2.VideoCapture(str(vid_out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == scene.n
    cap.release()
    assert len(tel_out.read_text(encoding="utf-8").splitlines()) == scene.n

    # Realtime mode exercises the threaded drop-oldest capture buffer.
    pipe2 = Pipeline(make_cfg("full"), BlobDetector())
    summary_rt = run_stream(pipe2, str(vid_in), realtime=True, max_frames=8)
    assert 1 <= summary_rt["frames"] <= 8


def test_benchmark_matrix_and_cli_smoke(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    from benchmarks.run_matrix import run_matrix

    rows = [
        [32.0, 10.0],
        [32.0, 10.0],
        [16.0, 8.0],
        [16.0, 8.0],
        [0.90, 0.05],
    ]
    fp32 = build_const_onnx(tmp_path / "m_fp32.onnx", rows, size=64)
    scene = Scene(n_frames=10, pan=(1.0, 0.0))
    vid = scene.write_video(tmp_path / "clip.avi", fps=30.0)

    # CLI export: FP32 -> FP16
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "export",
            "--weights",
            str(fp32),
            "--out-dir",
            str(tmp_path / "exported"),
            "--precisions",
            "fp32",
            "--precisions",
            "fp16",
            "--imgsz",
            "64",
        ],
    )
    assert res.exit_code == 0, res.output
    fp16 = tmp_path / "exported" / "m_fp32_fp16.onnx"
    assert fp16.is_file()

    # Benchmark matrix across FP32, FP16, and a deliberately missing backend (must not abort)
    cfg = make_cfg("full")
    cfg.model.input_size = 64
    cfg.model.warmup_iters = 0
    packets = [FramePacket(t, scene.frame(t), int(t / 30.0 * 1e9)) for t in range(8)]
    bench_rows = run_matrix(
        cfg,
        packets,
        {"fp32": fp32, "fp16": fp16, "missing": tmp_path / "nope.onnx"},
        strategies=["full", "static", "adaptive"],
        warmup=2,
    )
    assert len(bench_rows) == 9
    ok_rows = [r for r in bench_rows if r.backend in ("fp32", "fp16")]
    assert all(r.error is None and r.frames == 6 and r.fps > 0 for r in ok_rows)
    err_rows = [r for r in bench_rows if r.backend == "missing"]
    assert all(r.error is not None for r in err_rows)

    # CLI run command on the video with config overrides
    cam_cfg = tmp_path / "cfg.yaml"
    cam_cfg.write_text(
        "\n".join(
            [
                "camera:",
                "  width: 640",
                "  height: 480",
                "  fx: 500.0",
                "  fy: 500.0",
                "  cx: 320.0",
                "  cy: 240.0",
                "model:",
                f"  path: {fp32.as_posix()}",
                "  input_size: 64",
                "  warmup_iters: 0",
                "  providers: [CPUExecutionProvider]",
                "output:",
                "  video_path: null",
                "  telemetry_path: null",
            ]
        ),
        encoding="utf-8",
    )
    tel_cli = tmp_path / "cli_tel.jsonl"
    res_run = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(cam_cfg),
            "--source",
            str(vid),
            "--telemetry-out",
            str(tel_cli),
            "--mode",
            "adaptive",
            "--max-frames",
            "5",
        ],
    )
    assert res_run.exit_code == 0, res_run.output
    assert len(tel_cli.read_text(encoding="utf-8").splitlines()) == 5

    # CLI benchmark command
    bench_out = tmp_path / "bench.json"
    res_bench = runner.invoke(
        app,
        [
            "benchmark",
            "--config",
            str(cam_cfg),
            "--source",
            str(vid),
            "--model",
            f"fp32={fp32}",
            "--strategy",
            "full",
            "--strategy",
            "adaptive",
            "--frames",
            "6",
            "--warmup",
            "1",
            "--out",
            str(bench_out),
        ],
    )
    assert res_bench.exit_code == 0, res_bench.output
    assert bench_out.is_file() and bench_out.with_suffix(".md").is_file()
    data = json.loads(bench_out.read_text(encoding="utf-8"))
    assert len(data) == 2 and all(r["error"] is None for r in data)
