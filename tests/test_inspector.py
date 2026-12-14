"""Inspector: error-mode matching, object / frame filters, rendering, summary and CLI smoke test."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest

from aero_track.domain.types import U8, Detections
from aero_track.viz.inspector import (
    HEADER_H,
    BoxKind,
    ClassRemapDetector,
    FilterCase,
    FrameRecord,
    InspectOptions,
    Layout,
    ModelFrameResult,
    RenderSettings,
    SizeRange,
    SortBy,
    ViewerState,
    apply_key,
    build_summary,
    evaluate_frames,
    filter_match,
    load_scene_attributes,
    make_sequence_filter,
    match_frame,
    parse_classes,
    render_frame,
    run_inspection,
    select_frames,
    sequences_with_attrs,
)

NAMES = ["car", "truck", "bus"]


def dets(rows: list[tuple[float, float, float, float, float, int]]) -> Detections:
    if not rows:
        return Detections.empty()
    a = np.asarray(rows, dtype=np.float64)
    return Detections(a[:, :4], a[:, 4], a[:, 5].astype(np.int32))


# ----------------------------------------------------------------------------- matching
def test_match_tp_fp_fn_cls_err() -> None:
    gt = np.array([[10, 10, 50, 50], [100, 100, 140, 140], [200, 200, 240, 240]], float)
    gcls = np.array([0, 1, 0])
    d = dets(
        [
            (11, 11, 51, 51, 0.9, 0),  # TP on gt0
            (100, 100, 140, 141, 0.8, 2),  # bus on truck -> CLS_ERR on gt1
            (400, 400, 420, 420, 0.7, 0),  # FP
        ]
    )
    m = match_frame(gt, gcls, d, iou_thr=0.5)
    c = m.counts
    assert (c.tp, c.cls_err, c.fp, c.fn) == (1, 1, 1, 1)
    assert list(m.pred_kind) == [BoxKind.TP, BoxKind.CLS_ERR, BoxKind.FP]
    assert list(m.gt_kind) == [BoxKind.TP, BoxKind.CLS_ERR, BoxKind.FN]
    assert m.pred_gt.tolist() == [0, 1, -1] and m.gt_pred.tolist() == [0, 1, -1]
    assert m.pred_iou[0] > 0.9
    assert c.precision == pytest.approx(1 / 3) and c.recall == pytest.approx(1 / 3)


def test_same_class_match_wins_over_higher_scored_wrong_class() -> None:
    gt = np.array([[0, 0, 40, 40]], float)
    d = dets([(0, 0, 40, 40, 0.95, 2), (1, 1, 41, 41, 0.6, 1)])  # bus (wrong) scored higher
    m = match_frame(gt, [1], d)
    assert m.counts.tp == 1 and m.counts.fp == 1 and m.counts.cls_err == 0


def test_conf_and_iou_thresholds() -> None:
    gt = np.array([[0, 0, 40, 40]], float)
    d = dets([(0, 0, 40, 40, 0.3, 0), (20, 20, 60, 60, 0.9, 0)])  # low conf / low IoU
    m = match_frame(gt, [0], d, iou_thr=0.5, conf_thr=0.4)
    assert len(m.pred_boxes) == 1 and m.counts.fp == 1 and m.counts.fn == 1
    m2 = match_frame(gt, [0], d, iou_thr=0.1, conf_thr=0.4)
    assert m2.counts.tp == 1


def test_ignore_region_predictions_are_excluded() -> None:
    gt = np.array([[0, 0, 40, 40]], float)
    d = dets([(0, 0, 40, 40, 0.9, 0), (300, 300, 340, 340, 0.9, 0), (290, 330, 330, 370, 0.9, 0)])
    ignore = np.array([[280, 280, 360, 350]], float)  # fully covers #2, ~half of #3 (>= 50%)
    m = match_frame(gt, [0], d, ignore, iou_thr=0.5)
    assert m.n_ignored == 2 and m.counts.fp == 0 and m.counts.tp == 1


# ----------------------------------------------------------------------------- object filters
def _mixed_match():  # type: ignore[no-untyped-def]
    gt = np.array(
        [
            [0, 0, 20, 20],  # small car  (TP)
            [100, 100, 160, 160],  # medium truck (CLS_ERR as bus)
            [300, 300, 310, 310],  # small bus (FN)
            [500, 0, 700, 200],  # large car (FN)
        ],
        float,
    )
    gcls = np.array([0, 1, 2, 0])
    d = dets(
        [
            (0, 0, 20, 21, 0.9, 0),
            (100, 100, 160, 161, 0.8, 2),
            (400, 400, 410, 410, 0.7, 1),  # small FP truck
            (600, 300, 660, 360, 0.6, 0),  # medium FP car
        ]
    )
    return match_frame(gt, gcls, d)


def test_size_filter_small_vs_medium() -> None:
    m = _mixed_match()
    s = filter_match(m, SizeRange.small).counts
    assert (s.tp, s.cls_err, s.fp, s.fn) == (1, 0, 1, 1)
    md = filter_match(m, SizeRange.medium).counts
    assert (md.tp, md.cls_err, md.fp, md.fn) == (0, 1, 1, 0)
    lg = filter_match(m, SizeRange.large).counts
    assert (lg.tp, lg.cls_err, lg.fp, lg.fn) == (0, 0, 0, 1)
    assert filter_match(m, SizeRange.all).counts == m.counts


def test_size_filter_keeps_boundary_pairs_together() -> None:
    gt = np.array([[0, 0, 31, 31]], float)  # small GT
    d = dets([(0, 0, 33, 33, 0.9, 0)])  # medium-sized prediction, IoU ~0.88
    m = match_frame(gt, [0], d)
    assert filter_match(m, SizeRange.small).counts.tp == 1
    assert filter_match(m, SizeRange.medium).counts.n_pred == 0


def test_class_filter_and_cross_references() -> None:
    m = _mixed_match()
    ids = parse_classes("truck,bus", NAMES)
    assert ids == frozenset({1, 2})
    f = filter_match(m, SizeRange.all, ids)
    c = f.counts
    assert (c.tp, c.cls_err, c.fp, c.fn) == (0, 1, 1, 1)
    # remapped partner indices stay consistent
    for i, gi in enumerate(f.pred_gt):
        if gi >= 0:
            assert f.gt_pred[gi] == i
    assert set(f.gt_index.tolist()) == {1, 2}
    assert filter_match(m, SizeRange.all, parse_classes("car", NAMES)).counts.tp == 1
    assert parse_classes("1, 2", NAMES) == ids and parse_classes(None, NAMES) is None
    with pytest.raises(ValueError):
        parse_classes("plane", NAMES)


# ----------------------------------------------------------------------------- frame filters
def _record(
    stem: str, gt: np.ndarray, gcls: list[int], per_model: dict[str, Detections]
) -> FrameRecord:
    rec = FrameRecord(
        Path(f"{stem}.jpg"),
        gt,
        np.asarray(gcls, np.int64),
        np.ones(len(gt), bool),
        np.zeros((0, 4)),
    )
    for label, d in per_model.items():
        rec.results[label] = ModelFrameResult(match_frame(gt, gcls, d), 10.0)
    return rec


def _records() -> list[FrameRecord]:
    gt = np.array([[0, 0, 20, 20], [50, 50, 70, 70]], float)
    hit0 = (0, 0, 20, 20, 0.9, 0)
    hit1 = (50, 50, 70, 70, 0.9, 0)
    fp = (200, 200, 220, 220, 0.9, 0)
    return [
        # tuned finds both, baseline one -> tuned win
        _record("M0101_img1", gt, [0, 0], {"baseline": dets([hit0]), "tuned": dets([hit0, hit1])}),
        # equal
        _record("M0101_img2", gt, [0, 0], {"baseline": dets([hit0]), "tuned": dets([hit0])}),
        # tuned worse + FP
        _record("M1301_img3", gt, [0, 0], {"baseline": dets([hit0, hit1]), "tuned": dets([fp])}),
        # class confusion only
        _record(
            "M1301_img4",
            gt,
            [0, 0],
            {"baseline": dets([hit0, hit1]), "tuned": dets([hit0, (50, 50, 70, 70, 0.9, 1)])},
        ),
    ]


def test_tuned_wins_frame_filter_and_sorting() -> None:
    recs = _records()
    sel = select_frames(recs, InspectOptions(filter_case=FilterCase.tuned_wins))
    assert [r.stem for r in sel] == ["M0101_img1"]
    gain = select_frames(recs, InspectOptions(sort_by=SortBy.tuned_gain, limit=2))
    assert [r.stem for r in gain] == ["M0101_img1", "M0101_img2"]
    with pytest.raises(ValueError):
        select_frames(recs, InspectOptions(filter_case=FilterCase.tuned_wins, baseline=None))


def test_other_frame_filters() -> None:
    recs = _records()
    conf = select_frames(recs, InspectOptions(filter_case=FilterCase.class_confusion))
    assert [r.stem for r in conf] == ["M1301_img4"]
    errs = select_frames(recs, InspectOptions(filter_case=FilterCase.errors_only))
    assert {r.stem for r in errs} == {"M0101_img2", "M1301_img3", "M1301_img4"}
    hfn = select_frames(recs, InspectOptions(filter_case=FilterCase.high_fn))
    assert hfn[0].stem == "M1301_img3" and hfn[0].counts("tuned").fn == 2
    fpd = select_frames(recs, InspectOptions(sort_by=SortBy.fp_desc, limit=1))
    assert [r.stem for r in fpd] == ["M1301_img3"]
    assert len(select_frames(recs, InspectOptions(limit=0))) == 4


def test_sequence_and_scene_attribute_filters(tmp_path: Path) -> None:
    f = make_sequence_filter("M1301,m0403")
    assert f is not None
    assert f(Path("M1301_img000001.jpg")) and f(Path("M0403_img1.jpg"))
    assert not f(Path("M0101_img1.jpg"))
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / "M0101_attr.txt").write_text("1,0,0,0,1,0,1,1,0,0\n")
    (tmp_path / "test" / "M0701 _attr.txt").write_text("0,0,1,0,0,1,0,0,1,0\n")
    (tmp_path / "test" / "M1001_attr.txt").write_text("0,1,0,1,0,0,1,0,0,1\n")
    attrs = load_scene_attributes(tmp_path)
    assert attrs["M0701"] == {"fog", "high-alt", "bird-view"}
    assert sequences_with_attrs(attrs, "night") == {"M1001"}
    assert sequences_with_attrs(attrs, "day,medium-alt") == {"M0101"}
    with pytest.raises(ValueError):
        sequences_with_attrs(attrs, "rain")


# ----------------------------------------------------------------------------- rendering & summary
def test_render_side_by_side_and_diff_shapes() -> None:
    recs = _records()
    img = np.zeros((120, 240, 3), np.uint8)
    names = NAMES
    s2 = RenderSettings(names, Layout.side_by_side, order=["baseline", "tuned"])
    out = render_frame(recs[0], s2, image=img)
    assert out.shape == (120 + HEADER_H, 240 * 3, 3) and out.dtype == np.uint8
    # 4 panels -> 2x2 grid
    rec = recs[0]
    rec.results["pretrained"] = rec.results["baseline"]
    s4 = RenderSettings(names, order=["pretrained", "baseline", "tuned"])
    assert render_frame(rec, s4, image=img).shape == (2 * (120 + HEADER_H), 480, 3)
    small = RenderSettings(names, order=["tuned"], scale=0.5)
    assert render_frame(rec, small, image=img).shape == ((120 + HEADER_H) // 2, 240, 3)
    diff = render_frame(recs[0], RenderSettings(names, Layout.diff), image=img)
    assert diff.shape == (120 + HEADER_H, 240, 3)
    # gained object drawn in bright green somewhere inside the image area
    assert np.any(np.all(diff[HEADER_H:] == (0, 255, 0), axis=-1))
    hidden = render_frame(recs[2], s2, image=img, show_gt=False, show_fp=False)
    assert not np.any(np.all(hidden[HEADER_H:] == (0, 140, 255), axis=-1))  # no FP orange
    with pytest.raises(ValueError):
        render_frame(recs[0], RenderSettings(names, Layout.diff, baseline=None), image=img)


def test_render_diff_skips_out_of_filter_gt_cls_err() -> None:
    entry = _Entry(
        Path("M0101_img1.jpg"),
        np.array([[20, 20, 60, 60]], float),  # car (class 0)
        np.array([0]),
        np.zeros((0, 4)),
    )
    img = np.zeros((120, 160, 3), np.uint8)
    recs = evaluate_frames(
        [entry],
        {
            "baseline": lambda _im: Detections.empty(),
            "tuned": lambda _im: dets([(20, 20, 60, 60, 0.9, 1)]),  # car GT predicted as truck
        },
        InspectOptions(class_ids=parse_classes("truck,bus", NAMES)),
        image_loader=lambda _p: img,
    )
    diff = render_frame(recs[0], RenderSettings(NAMES, Layout.diff), image=img)
    assert not np.any(np.all(diff[HEADER_H:] == (0, 0, 255), axis=-1))  # no red FN for car GT


def test_build_summary_counts_and_confusion() -> None:
    recs = _records()
    opts = InspectOptions()
    s = build_summary(recs, recs, NAMES, opts)
    t = s["models"]["tuned"]
    assert (t["tp"], t["fp"], t["fn"], t["cls_err"]) == (4, 1, 3, 1)
    assert t["confusion"] == {"car->truck": 1}
    assert t["per_class"]["car"]["cls_err_as_gt"] == 1
    assert t["per_class"]["truck"]["cls_err_as_pred"] == 1
    assert s["diff"]["gained"] == 1 and s["diff"]["lost"] == 3
    assert s["n_selected"] == s["n_scanned"] == 4 and len(s["frames"]) == 4
    json.dumps(s)  # serialisable


def test_viewer_key_handling() -> None:
    st = ViewerState(n=3)
    assert apply_key(st, ord("d")) == "redraw" and st.index == 1
    assert apply_key(st, 2555904) == "redraw" and st.index == 2  # Right arrow (Windows)
    apply_key(st, ord("d"))
    assert st.index == 2  # clamped
    assert apply_key(st, 2424832) == "redraw" and st.index == 1  # Left arrow
    assert apply_key(st, ord("a")) == "redraw" and st.index == 0
    apply_key(st, ord("g"))
    apply_key(st, ord("f"))
    assert not st.show_gt and not st.show_fp
    assert apply_key(st, ord("s")) == "save"
    assert apply_key(st, 27) == "quit" and apply_key(st, ord("q")) == "quit"
    assert apply_key(st, -1) == "none"


def test_class_remap_detector() -> None:
    class Fake:
        def detect_batch(self, images: list[U8]) -> list[Detections]:
            return [dets([(0, 0, 5, 5, 0.9, 2), (0, 0, 5, 5, 0.8, 0), (0, 0, 5, 5, 0.7, 7)])]

    coco = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck"]
    out = ClassRemapDetector(Fake(), coco, NAMES).detect_batch([np.zeros((4, 4, 3), np.uint8)])
    assert out[0].class_ids.tolist() == [0, 1]  # car -> 0, person dropped, truck -> 1


# ----------------------------------------------------------------------------- end-to-end
@dataclass
class _Entry:
    image_path: Path
    gt_xyxy: np.ndarray
    gt_cls: np.ndarray
    ignore_xyxy: np.ndarray


def _write_dataset(root: Path) -> list[_Entry]:
    entries = []
    for stem in ("M1301_img000001", "M1301_img000006", "M0101_img000001"):
        img = np.full((120, 160, 3), 40, np.uint8)
        cv2.rectangle(img, (20, 20), (40, 40), (255, 255, 255), -1)
        path = root / "images" / "test" / f"{stem}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img)
        lbl = root / "labels" / "test" / f"{stem}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        # small car at (20..40, 20..40) + medium truck at (100..140, 60..100)
        lbl.write_text("0 0.1875 0.25 0.125 0.166667\n1 0.75 0.666667 0.25 0.333333\n")
        entries.append(
            _Entry(
                path,
                np.array([[20, 20, 40, 40], [100, 60, 140, 100]], float),
                np.array([0, 1]),
                np.zeros((0, 4)),
            )
        )
    (root / "dataset.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: car\n  1: truck\n  2: bus\n"
    )
    return entries


def test_run_inspection_writes_frames_video_and_summary(tmp_path: Path) -> None:
    entries = _write_dataset(tmp_path / "ds")
    tuned = lambda _img: dets([(20, 20, 40, 40, 0.9, 0), (100, 60, 140, 100, 0.8, 1)])  # noqa: E731
    base = lambda _img: dets([(20, 20, 40, 40, 0.9, 0), (5, 90, 20, 110, 0.5, 0)])  # noqa: E731
    opts = InspectOptions(filter_case=FilterCase.tuned_wins, limit=2)
    settings = RenderSettings(NAMES, order=["baseline", "tuned"])
    out = tmp_path / "out"
    summary = run_inspection(
        entries,
        {"baseline": base, "tuned": tuned},
        opts,
        settings,
        out_dir=out,
        video_out=out / "cmp.mp4",
        fps=2.0,
    )
    assert summary["n_scanned"] == 3 and summary["n_selected"] == 2
    data = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert data["models"]["tuned"]["recall"] == 1.0
    assert data["models"]["baseline"]["fp"] == 2 and data["diff"]["gained"] == 2
    jpgs = sorted(out.glob("*.jpg"))
    assert [p.name for p in jpgs] == [f["file"] for f in data["frames"]]
    assert cv2.imread(str(jpgs[0])).shape == (120 + HEADER_H, 160 * 3, 3)
    cap = cv2.VideoCapture(str(out / "cmp.mp4"))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 2
    cap.release()
    # evaluate_frames honours object filters
    recs = evaluate_frames(entries[:1], {"tuned": tuned}, InspectOptions(size=SizeRange.small))
    assert recs[0].counts("tuned").tp == 1 and int(recs[0].gt_keep.sum()) == 1


def test_cli_inspect_smoke(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from aero_track.cli import app
    from helpers import build_const_onnx

    ds = tmp_path / "ds"
    _write_dataset(ds)
    # one constant box (cx,cy,w,h at 64px input) -> on 160x120 letterboxed: ~ (20..40, 20..40)
    scale = 64 / 160
    pad_y = (64 - 120 * scale) / 2
    row = [30 * scale, 30 * scale + pad_y, 20 * scale, 20 * scale]
    model = build_const_onnx(tmp_path / "m.onnx", [[v] for v in [*row, 0.9, 0.0, 0.0]], size=64)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "camera: {width: 160, height: 120, fx: 100.0, fy: 100.0, cx: 80.0, cy: 60.0}\n"
        f"model: {{path: {model.as_posix()}, input_size: 64, warmup_iters: 0, "
        "providers: [CPUExecutionProvider]}\n",
        encoding="utf-8",
    )
    out = tmp_path / "inspect"
    res = CliRunner().invoke(
        app,
        [
            "inspect",
            "--model", str(model),
            "--baseline-model", str(model),
            "--dataset-dir", str(ds),
            "--config", str(cfg),
            "--mode", "full",
            "--seq", "M1301",
            "--layout", "diff",
            "--out-dir", str(out),
            "--no-interactive",
        ],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    data = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert data["n_scanned"] == 2 and data["layout"] == "diff"
    assert data["model_paths"] == {"baseline": str(model), "tuned": str(model)}
    assert data["models"]["tuned"]["tp"] == 2 and data["models"]["tuned"]["fn"] == 2
    assert len(list(out.glob("*.jpg"))) == 2
    bad = CliRunner().invoke(
        app, ["inspect", "--model", str(model), "--dataset-dir", str(ds), "--layout", "diff"]
    )
    assert bad.exit_code != 0
