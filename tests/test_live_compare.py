import json
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
from training.evaluate import EvalEntry, load_yolo_split
from training.prepare_dataset import prepare_dataset
from typer.testing import CliRunner

from aero_track.cli import app
from aero_track.domain.types import U8, Detections
from aero_track.viz.inspector import BASELINE, PRETRAINED, PRIMARY, Layout, make_sequence_filter
from aero_track.viz.live_compare import (
    FOOTER_H,
    FrameGT,
    FrameSource,
    LiveCompareOptions,
    LiveFrameRecord,
    LiveSessionState,
    ModelRunner,
    ModelStepOutput,
    SourceFrame,
    apply_live_key,
    compose_live_canvas,
    diff_detections,
    filter_detections_by_conf,
    infer_sequence_fps,
    render_live_diff,
    render_live_side_by_side,
    resolve_sequence_split,
    run_live_compare,
    save_snapshot,
)
from helpers import BlobDetector, Scene, build_const_onnx, make_cfg


class _FixedDetector:
    """Deterministic test double returning fixed detections in crop coordinates."""

    def __init__(self, dets: Detections) -> None:
        self._dets = dets
        self.calls = 0

    def detect_batch(self, images: Sequence[U8]) -> list[Detections]:
        self.calls += len(images)
        return [self._dets for _ in images]


def _make_dets(
    boxes: list[list[float]], scores: list[float], classes: list[int] | None = None
) -> Detections:
    if not boxes:
        return Detections.empty()
    cls = classes if classes is not None else [0] * len(boxes)
    return Detections(
        np.asarray(boxes, dtype=np.float32),
        np.asarray(scores, dtype=np.float32),
        np.asarray(cls, dtype=np.int32),
    )


def _make_sample_dataset(root: Path, n_frames: int = 6) -> Path:
    """Create a tiny VisDrone-DET raw tree and prepare it into a YOLO dataset under ``root/ds``."""
    raw = root / "raw_vd"
    ds = root / "ds"
    for seq_idx, seq_name in enumerate(("M1301", "M0401", "M0901", "M0101")):
        for f in range(n_frames):
            stem = f"{seq_name}_0001_d_{f:04d}"
            img = np.full((240, 320, 3), 40, dtype=np.uint8)
            # Draw two bright targets matching the GT annotations
            cv2.rectangle(img, (40 + f * 4, 60), (64 + f * 4, 84), (255, 255, 255), -1)
            cv2.rectangle(img, (180, 120), (204, 144), (255, 255, 255), -1)
            p_img = raw / "images" / f"{stem}.jpg"
            p_img.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p_img), img)

            p_ann = raw / "annotations" / f"{stem}.txt"
            p_ann.parent.mkdir(parents=True, exist_ok=True)
            p_ann.write_text(
                f"{40 + f * 4},60,24,24,1,4,0,0\n180,120,24,24,1,4,0,0\n250,10,40,40,0,0,0,0\n",
                encoding="utf-8",
            )
        _ = seq_idx
    prepare_dataset("visdrone", [raw], ds, val_frac=0.25, test_frac=0.25, stride=1, seed=0)
    return ds


# --------------------------------------------------------------------------- pure diff & filtering
def test_diff_detections_gained_shared_lost() -> None:
    tuned = _make_dets(
        [[10, 10, 30, 30], [100, 100, 120, 120], [200, 200, 220, 220]],
        [0.9, 0.8, 0.7],
        [0, 0, 1],
    )
    baseline = _make_dets(
        [[11, 10, 31, 30], [300, 50, 320, 70]],
        [0.85, 0.75],
        [0, 0],
    )
    diff = diff_detections(tuned, baseline, iou_thr=0.5)
    assert diff.shared_pairs == [(0, 0)]
    assert diff.gained_idx == [1, 2]
    assert diff.lost_idx == [1]

    empty_vs = diff_detections(Detections.empty(), baseline)
    assert empty_vs.gained_idx == [] and empty_vs.lost_idx == [0, 1]
    vs_empty = diff_detections(tuned, Detections.empty())
    assert vs_empty.gained_idx == [0, 1, 2] and vs_empty.lost_idx == []


def test_filter_detections_by_conf_and_ignore() -> None:
    dets = _make_dets(
        [[10, 10, 30, 30], [50, 50, 70, 70], [200, 10, 220, 30]],
        [0.9, 0.2, 0.85],
    )
    ign = np.array([[195, 5, 225, 35]], dtype=np.float64)
    out = filter_detections_by_conf(dets, conf=0.4, ignore_xyxy=ign)
    assert len(out) == 1
    np.testing.assert_allclose(out.boxes[0], [10, 10, 30, 30])


# --------------------------------------------------------------------------- rendering modes
def test_render_side_by_side_and_diff_with_and_without_gt() -> None:
    cfg = make_cfg("full")
    names = ["car", "truck", "bus"]
    img = np.full((240, 320, 3), 50, dtype=np.uint8)
    gt = FrameGT(
        boxes=np.array([[20, 20, 50, 50], [120, 80, 150, 110]], dtype=np.float64),
        cls=np.array([0, 1], dtype=np.int64),
        ignore=np.array([[260, 10, 300, 50]], dtype=np.float64),
        stem="M1301_img000001",
    )
    det_pre = _make_dets([[20, 20, 50, 50]], [0.6], [0])
    det_base = _make_dets([[20, 20, 50, 50], [200, 180, 230, 210]], [0.7, 0.55], [0, 0])
    det_tuned = _make_dets([[20, 20, 50, 50], [120, 80, 150, 110]], [0.9, 0.8], [0, 1])

    r_pre = ModelRunner(PRETRAINED, "PRE yolo11s.pt", _FixedDetector(det_pre), cfg)
    r_base = ModelRunner(BASELINE, "BASE base.pt", _FixedDetector(det_base), cfg)
    r_tuned = ModelRunner(PRIMARY, "TUNED tuned.pt", _FixedDetector(det_tuned), cfg)
    runners = [r_pre, r_base, r_tuned]

    src_gt = SourceFrame(0, img, 0, stem=gt.stem, gt=gt)
    rec_gt = LiveFrameRecord(
        source=src_gt,
        outputs={
            PRETRAINED: ModelStepOutput(det_pre, 12.0, 1, "full"),
            BASELINE: ModelStepOutput(det_base, 10.0, 1, "full"),
            PRIMARY: ModelStepOutput(det_tuned, 9.0, 1, "full"),
        },
    )
    state = LiveSessionState(view=Layout.side_by_side, tiling_mode="full", conf=0.40)

    # 3 models + GT -> 2x2 grid
    grid, counts, det_counts = render_live_side_by_side(rec_gt, runners, names, state)
    assert grid.shape == (2 * (240 + 54), 2 * 320, 3)
    assert counts[PRIMARY] is not None and counts[PRIMARY].tp == 2 and counts[PRIMARY].fn == 0
    assert counts[BASELINE] is not None and counts[BASELINE].tp == 1 and counts[BASELINE].fp == 1
    assert det_counts == {PRETRAINED: 1, BASELINE: 2, PRIMARY: 2}

    # Diff view highlights 1 gained (index 1), 1 shared (index 0), 1 lost (index 1 of baseline)
    diff_img, diff_res, _, _ = render_live_diff(
        rec_gt, {r.label: r for r in runners}, names, state, iou_thr=0.5
    )
    assert diff_img.shape == (240 + 54, 320, 3)
    assert diff_res.gained_idx == [1]
    assert diff_res.shared_pairs == [(0, 0)]
    assert diff_res.lost_idx == [1]

    # Compose with max_width clamping & footer bar
    composed, _, _ = compose_live_canvas(rec_gt, runners, names, state, max_width=500)
    assert composed.shape[1] == 500
    assert composed.shape[0] > FOOTER_H

    # Without GT: 2 models -> 1x3 horizontal [RAW | BASE | TUNED]
    src_raw = SourceFrame(0, img, 0, stem="clip#00000", gt=None)
    rec_raw = LiveFrameRecord(
        source=src_raw,
        outputs={
            BASELINE: ModelStepOutput(det_base, 10.0, 1, "full"),
            PRIMARY: ModelStepOutput(det_tuned, 9.0, 1, "full"),
        },
    )
    row_img, raw_counts, _ = render_live_side_by_side(rec_raw, [r_base, r_tuned], names, state)
    assert row_img.shape == (240 + 54, 3 * 320, 3)
    assert raw_counts[PRIMARY] is None

    state_diff = LiveSessionState(view=Layout.diff, tiling_mode="full", conf=0.40)
    diff_raw, _, _, _ = render_live_diff(
        rec_raw, {BASELINE: r_base, PRIMARY: r_tuned}, names, state_diff
    )
    assert diff_raw.shape == (240 + 54, 320, 3)


# --------------------------------------------------------------------------- keyboard & ring buffer
def test_keyboard_state_transitions_and_bounds() -> None:
    st = LiveSessionState(view=Layout.side_by_side, tiling_mode="adaptive", conf=0.40, cursor=4)

    # Space pauses; a/d step only while paused
    assert apply_live_key(st, ord("a"), has_baseline=True, history_len=5) == "none"
    assert apply_live_key(st, ord(" "), has_baseline=True, history_len=5) == "redraw"
    assert st.paused is True
    assert apply_live_key(st, ord("a"), has_baseline=True, history_len=5) == "step_back"
    assert st.cursor == 3
    assert apply_live_key(st, ord("d"), has_baseline=True, history_len=5) == "step_fwd"

    # c / v adjust confidence by +-0.05 with clamping
    assert apply_live_key(st, ord("c"), has_baseline=True, history_len=5) == "redraw"
    assert st.conf == pytest.approx(0.45)
    assert apply_live_key(st, ord("v"), has_baseline=True, history_len=5) == "redraw"
    assert st.conf == pytest.approx(0.40)

    # t cycles tiling mode: adaptive -> full -> static -> adaptive
    assert apply_live_key(st, ord("t"), has_baseline=True, history_len=5) == "rerun"
    assert st.tiling_mode == "full"
    assert apply_live_key(st, ord("t"), has_baseline=True, history_len=5) == "rerun"
    assert st.tiling_mode == "static"
    assert apply_live_key(st, ord("t"), has_baseline=True, history_len=5) == "rerun"
    assert st.tiling_mode == "adaptive"

    # m cycles view (and refuses diff cleanly if no baseline)
    assert apply_live_key(st, ord("m"), has_baseline=False, history_len=5) == "redraw"
    assert st.view == Layout.side_by_side
    assert apply_live_key(st, ord("m"), has_baseline=True, history_len=5) == "redraw"
    assert st.view == Layout.diff
    assert apply_live_key(st, ord("m"), has_baseline=True, history_len=5) == "redraw"
    assert st.view == Layout.side_by_side

    # g, s, r, q
    assert apply_live_key(st, ord("g"), has_baseline=True, history_len=5) == "redraw"
    assert st.show_gt is False
    assert apply_live_key(st, ord("s"), has_baseline=True, history_len=5) == "snapshot"
    assert apply_live_key(st, ord("r"), has_baseline=True, history_len=5) == "toggle_rec"
    assert st.recording is True
    assert apply_live_key(st, ord("q"), has_baseline=True, history_len=5) == "quit"
    assert apply_live_key(st, 27, has_baseline=True, history_len=5) == "quit"


def test_interactive_session_ring_buffer_toggles_and_snapshot(tmp_path: Path) -> None:
    """Exercise pause, backward/forward stepping, conf/tiling/view toggles, snapshot, and quit."""
    ds = _make_sample_dataset(tmp_path, n_frames=5)
    split = resolve_sequence_split(ds, "M1301", "auto")
    entries = load_yolo_split(ds, split, path_filter=make_sequence_filter("M1301"))
    assert len(entries) == 5

    cfg = make_cfg("full")
    runners = [
        ModelRunner(BASELINE, "BASE", BlobDetector(), cfg, with_tracking=True),
        ModelRunner(PRIMARY, "TUNED", BlobDetector(), cfg, with_tracking=True),
    ]
    source = FrameSource(entries=entries, target_fps=120.0, loop=True, realtime=False)

    # Scripted key sequence:
    # 3 play frames -> pause -> step back -> step back -> step fwd -> step fwd (fetches 4th) ->
    # toggle conf -> cycle tiling -> switch to diff -> save snapshot -> quit
    keys = iter(
        [
            -1,
            -1,
            ord(" "),  # pause after 3 frames
            ord("a"),  # back to frame 1
            ord("a"),  # back to frame 0
            ord("d"),  # forward to frame 1
            ord("d"),  # forward to frame 2
            ord("d"),  # fetch new frame 3 while paused
            ord("c"),  # conf +0.05
            ord("t"),  # tiling full -> static (re-runs current frame)
            ord("m"),  # view side-by-side -> diff
            ord("s"),  # snapshot PNG + JSON
            ord("q"),  # quit
        ]
    )
    opts = LiveCompareOptions(
        view=Layout.side_by_side,
        tiling_mode="full",
        conf=0.40,
        fps=120.0,
        loop=True,
        with_tracking=True,
        out_dir=tmp_path / "out",
    )
    summary = run_live_compare(
        source, runners, ["car"], opts, key_source=lambda _ms: next(keys, ord("q"))
    )
    assert summary["frames_processed"] == 4
    assert summary["view"] == "diff"
    assert summary["tiling_mode"] == "static"
    assert summary["conf"] == pytest.approx(0.45)
    assert summary["snapshots_saved"] == 1

    snaps = sorted((tmp_path / "out" / "snapshots").glob("*.png"))
    jsons = sorted((tmp_path / "out" / "snapshots").glob("*.json"))
    assert len(snaps) == 1 and len(jsons) == 1
    snap_meta = json.loads(jsons[0].read_text(encoding="utf-8"))
    assert snap_meta["conf"] == pytest.approx(0.45)
    assert set(snap_meta["models"]) == {BASELINE, PRIMARY}
    assert "gt_metrics" in summary["models"][PRIMARY]


# --------------------------------------------------------------------------- sequence streaming
def test_sequence_streaming_loop_and_realtime_buffer(tmp_path: Path) -> None:
    ds = _make_sample_dataset(tmp_path, n_frames=4)
    # Verify stride inference from splits.json
    splits_p = ds / "splits.json"
    meta = json.loads(splits_p.read_text(encoding="utf-8"))
    meta["stride"] = 5
    splits_p.write_text(json.dumps(meta), encoding="utf-8")
    assert infer_sequence_fps(ds) == pytest.approx(6.0)

    split = resolve_sequence_split(ds, "M1301")
    entries: list[EvalEntry] = load_yolo_split(ds, split, path_filter=make_sequence_filter("M1301"))
    assert len(entries) == 4

    # Paced looping over sequence images without any MP4
    src_loop = FrameSource(entries=entries, target_fps=0.0, loop=True, sequence_default_fps=6.0)
    assert src_loop.fps == pytest.approx(6.0)
    ids = []
    for _ in range(7):
        f = src_loop.next_frame()
        assert f is not None and f.gt is not None
        ids.append(f.frame_id)
    src_loop.close()
    assert ids == [0, 1, 2, 3, 0, 1, 2]

    # Realtime mode uses LatestFrameBuffer + CaptureThread cleanly
    src_rt = FrameSource(entries=entries, target_fps=60.0, loop=False, realtime=True)
    got = []
    while (f := src_rt.next_frame(timeout=1.0)) is not None:
        got.append(f.frame_id)
    src_rt.close()
    assert len(got) >= 1 and got == sorted(got)


def test_save_snapshot_standalone(tmp_path: Path) -> None:
    cfg = make_cfg("full")
    runner = ModelRunner(PRIMARY, "TUNED", _FixedDetector(Detections.empty()), cfg)
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    rec = LiveFrameRecord(
        source=SourceFrame(7, img, 0, stem="f7"),
        outputs={PRIMARY: ModelStepOutput(Detections.empty(), 5.0, 1, "full")},
    )
    state = LiveSessionState(view=Layout.side_by_side, tiling_mode="full", conf=0.35)
    png_p, json_p = save_snapshot(img, rec, [runner], state, tmp_path)
    assert png_p.is_file() and json_p.is_file()


# --------------------------------------------------------------------------- CLI integration
def test_cli_live_compare_headless_sequence_and_video(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    runner = CliRunner()

    # --help exposes all key flags
    help_res = runner.invoke(
        app, ["live-compare", "--help"], env={"COLUMNS": "140", "NO_COLOR": "1"}
    )
    assert help_res.exit_code == 0
    for flag in (
        "--source",
        "--model",
        "--baseline-model",
        "--pretrained-model",
        "--dataset-dir",
        "--seq",
        "--mode",
        "--view",
        "--conf",
        "--fps",
        "--loop",
        "--realtime",
        "--with-tracking",
        "--max-width",
        "--out-dir",
        "--video-out",
        "--headless-frames",
    ):
        assert flag in help_res.output

    # Build two tiny synthetic ONNX models + config + prepared dataset + video
    rows_tuned = [[32.0, 48.0], [32.0, 48.0], [12.0, 12.0], [12.0, 12.0], [0.90, 0.75]]
    rows_base = [[32.0, 10.0], [32.0, 10.0], [12.0, 8.0], [12.0, 8.0], [0.85, 0.10]]
    m_tuned = build_const_onnx(tmp_path / "tuned.onnx", rows_tuned, size=64)
    m_base = build_const_onnx(tmp_path / "base.onnx", rows_base, size=64)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "camera:",
                "  width: 320",
                "  height: 240",
                "  fx: 300.0",
                "  fy: 300.0",
                "  cx: 160.0",
                "  cy: 120.0",
                "model:",
                f"  path: {m_tuned.as_posix()}",
                "  input_size: 64",
                "  warmup_iters: 0",
                "  providers: [CPUExecutionProvider]",
            ]
        ),
        encoding="utf-8",
    )

    # Validation errors
    res_err1 = runner.invoke(app, ["live-compare", "--model", str(m_tuned)])
    assert res_err1.exit_code != 0
    res_err2 = runner.invoke(
        app, ["live-compare", "--model", str(m_tuned), "--source", "0", "--view", "diff"]
    )
    assert res_err2.exit_code != 0

    # 1. Sequence image streaming directly from --dataset-dir + --seq (no MP4!) + video recording
    ds = _make_sample_dataset(tmp_path, n_frames=4)
    rec_mp4 = tmp_path / "out_seq.avi"
    res_seq = runner.invoke(
        app,
        [
            "live-compare",
            "--config",
            str(cfg_path),
            "--model",
            str(m_tuned),
            "--baseline-model",
            str(m_base),
            "--dataset-dir",
            str(ds),
            "--seq",
            "M1301",
            "--mode",
            "adaptive",
            "--view",
            "side-by-side",
            "--with-tracking",
            "--loop",
            "--headless-frames",
            "6",
            "--video-out",
            str(rec_mp4),
        ],
    )
    assert res_seq.exit_code == 0, res_seq.output
    assert "live-compare session: 6 frames" in res_seq.output
    assert "TP" in res_seq.output
    assert rec_mp4.is_file() and rec_mp4.stat().st_size > 0

    # 2. Video file in live diff mode without GT
    scene = Scene(n_frames=6, pan=(1.0, 0.0))
    vid = scene.write_video(tmp_path / "clip.avi", fps=30.0)
    res_vid = runner.invoke(
        app,
        [
            "live-compare",
            "--config",
            str(cfg_path),
            "--source",
            str(vid),
            "--model",
            str(m_tuned),
            "--baseline-model",
            str(m_base),
            "--view",
            "diff",
            "--mode",
            "full",
            "--headless-frames",
            "4",
        ],
    )
    assert res_vid.exit_code == 0, res_vid.output
    assert "live-compare session: 4 frames" in res_vid.output
