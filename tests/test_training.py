import json
import pickle
import sys
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from training.augmentations import augment, augment_yolo_split, bbox_params, build_train_transform
from training.evaluate import (
    EvalEntry,
    best_fbeta_threshold,
    class_names_from_dataset,
    evaluate_predictions,
    evaluate_split,
    filter_ignored,
)
from training.prepare_dataset import (
    MASK_FILL,
    assert_no_leakage,
    classify_visdrone_box,
    prepare_dataset,
    split_groups,
)
from training.train import (
    AerialAlbumentationsTransform,
    DatasetCheck,
    DeviceInfo,
    PreflightReport,
    TrainConfig,
    build_ultralytics_overrides,
    check_cuda_environment,
    inject_aerial_transforms,
    load_train_config,
    save_training_artifacts,
    validate_dataset,
)
from typer.testing import CliRunner

from aero_track.cli import app
from aero_track.domain.types import Detections


def _write_img(path: Path, value: int = 200, h: int = 200, w: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), value, dtype=np.uint8))


def _make_visdrone_det(root: Path, n_seqs: int = 6, frames_per_seq: int = 4) -> None:
    for s in range(n_seqs):
        for f in range(frames_per_seq):
            stem = f"seq{s:02d}_0001_d_{f:04d}"
            _write_img(root / "images" / f"{stem}.jpg", value=220)
            ann = root / "annotations" / f"{stem}.txt"
            ann.parent.mkdir(parents=True, exist_ok=True)
            # 1 valid car (cat 4 -> class 3), 1 ignored region (cat 0), 1 score=0 ignored box
            ann.write_text(
                "10,20,40,30,1,4,0,0\n150,50,60,60,0,0,0,0\n220,10,30,30,0,4,0,0\n",
                encoding="utf-8",
            )


def _make_visdrone_vid(root: Path, n_seqs: int = 5, frames_per_seq: int = 6) -> None:
    for s in range(n_seqs):
        seq = f"uav{s:03d}"
        lines = []
        for f in range(1, frames_per_seq + 1):
            _write_img(root / "sequences" / seq / f"{f:07d}.jpg", value=210)
            lines.append(f"{f},1,20,30,24,18,1,4,0,0")
            lines.append(f"{f},0,100,80,50,40,0,0,0,0")  # ignored region
        ann = root / "annotations" / f"{seq}.txt"
        ann.parent.mkdir(parents=True, exist_ok=True)
        ann.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_uavdt(root: Path, n_seqs: int = 5, frames_per_seq: int = 4) -> None:
    for s in range(n_seqs):
        seq = f"M{s:04d}"
        gt_lines, ign_lines = [], ["0,0,180,100,50,50"]  # global ignore region
        for f in range(1, frames_per_seq + 1):
            _write_img(root / "UAV-benchmark-M" / seq / f"img{f:06d}.jpg", value=190)
            gt_lines.append(f"{f},1,30,40,25,20,0,0,1")  # car
            gt_lines.append(f"{f},2,90,40,35,25,0,0,3")  # bus
        gt_dir = root / "GT"
        gt_dir.mkdir(parents=True, exist_ok=True)
        (gt_dir / f"{seq}_gt_whole.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
        (gt_dir / f"{seq}_gt_ignore.txt").write_text("\n".join(ign_lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- prepare_dataset
def test_visdrone_det_split_has_zero_leakage_and_masks_ignored_regions(tmp_path: Path) -> None:
    src = tmp_path / "vd_det"
    out = tmp_path / "yolo_det"
    _make_visdrone_det(src)

    manifest = prepare_dataset(
        "visdrone", [src], out, val_frac=0.2, test_frac=0.2, stride=1, seed=42
    )
    seqs = manifest["sequences"]
    assert isinstance(seqs, dict)
    assert set(seqs) == {"train", "val", "test"}
    assert_no_leakage({k: set(v) for k, v in seqs.items()})
    assert sum(manifest["frames"].values()) == 24  # type: ignore[union-attr]
    assert manifest["images_with_masked_ignore_regions"] == 24
    assert (out / "dataset.yaml").is_file() and (out / "splits.json").is_file()
    assert len(class_names_from_dataset(out)) == 10

    # Verify ignored regions are painted over with MASK_FILL and NOT written as YOLO labels.
    sample_img = next((out / "images" / "train").glob("*.jpg"))
    img = cv2.imread(str(sample_img))
    assert img is not None
    # Inside ignored region [150..210, 50..110]: pixels near MASK_FILL (JPEG compression +/- 2)
    patch = img[60:100, 160:200]
    assert np.abs(patch.astype(float) - MASK_FILL).mean() < 3.0
    # Outside ignored region: original bright background (~220)
    assert img[150:180, 10:50].mean() > 200.0
    # Label file has only the 1 valid car (class 3), not the ignored boxes
    lbl = (out / "labels" / "train" / f"{sample_img.stem}.txt").read_text().strip().splitlines()
    assert len(lbl) == 1 and lbl[0].startswith("3 ")
    # Ignore sidecar records both ignored boxes
    ign = (out / "ignore" / "train" / f"{sample_img.stem}.txt").read_text().strip().splitlines()
    assert len(ign) == 2


def test_visdrone_vid_stride_and_uavdt(tmp_path: Path) -> None:
    vid_src, vid_out = tmp_path / "vd_vid", tmp_path / "yolo_vid"
    _make_visdrone_vid(vid_src, n_seqs=5, frames_per_seq=6)
    m_vid = prepare_dataset(
        "visdrone", [vid_src], vid_out, val_frac=0.2, test_frac=0.2, stride=2, seed=1
    )
    assert sum(m_vid["frames"].values()) == 5 * 3  # type: ignore[union-attr]

    uav_src, uav_out = tmp_path / "uavdt", tmp_path / "yolo_uavdt"
    _make_uavdt(uav_src, n_seqs=5, frames_per_seq=4)
    m_uav = prepare_dataset(
        "uavdt", [uav_src], uav_out, val_frac=0.2, test_frac=0.2, stride=1, seed=2
    )
    assert sum(m_uav["frames"].values()) == 20  # type: ignore[union-attr]
    assert class_names_from_dataset(uav_out) == ["car", "truck", "bus"]
    assert_no_leakage({k: set(v) for k, v in m_uav["sequences"].items()})  # type: ignore[union-attr]


def test_leakage_detector_and_helpers() -> None:
    with pytest.raises(AssertionError):
        assert_no_leakage({"train": {"s1", "s2"}, "val": {"s2", "s3"}})
    with pytest.raises(ValueError):
        split_groups({"only_one": 10}, val_frac=0.5, test_frac=0.0)
    assert classify_visdrone_box(0, 1.0, False) == ("ignore", None)
    assert classify_visdrone_box(4, 0.0, False) == ("ignore", None)
    assert classify_visdrone_box(11, 1.0, True) == ("ignore", None)
    assert classify_visdrone_box(11, 1.0, False) == ("drop", None)
    assert classify_visdrone_box(1, 1.0, False) == ("box", 0)


# ----------------------------------------------------------------------------- augmentations
def test_augmentations_bbox_params_and_min_area_filtering(tmp_path: Path) -> None:
    bp = bbox_params()
    assert bp.min_visibility == pytest.approx(0.3) and bp.min_area == pytest.approx(16.0)
    tf = build_train_transform(seed=0, p_scale=1.0)
    img = np.random.default_rng(0).integers(0, 255, (200, 200, 3), dtype=np.uint8)
    # box 0: 40x40 = 1600 px^2 (kept); box 1: 2x2 = 4 px^2 < min_area=16 (dropped)
    boxes = [[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.01, 0.01]]
    out_img, out_boxes, out_cls = augment(tf, img, boxes, [0, 1])
    assert out_img.shape == img.shape
    assert len(out_boxes) == 1 and int(out_cls[0]) == 0

    # Offline split augmentation refuses val/test and works on train
    src = tmp_path / "vd"
    ds = tmp_path / "ds"
    _make_visdrone_det(src, n_seqs=4, frames_per_seq=2)
    prepare_dataset("visdrone", [src], ds, val_frac=0.25, test_frac=0.0, seed=0)
    with pytest.raises(ValueError):
        augment_yolo_split(ds, split="val")
    n_train_before = len(list((ds / "images" / "train").glob("*.jpg")))
    written = augment_yolo_split(ds, split="train", copies=1, seed=0)
    assert written == n_train_before
    assert len(list((ds / "images" / "train").glob("*.jpg"))) == 2 * n_train_before


# ----------------------------------------------------------------------------- evaluate
def test_filter_ignored_and_fbeta_threshold() -> None:
    boxes = np.array([[10, 10, 30, 30], [100, 100, 120, 120]], dtype=float)
    ignore = np.array([[5, 5, 35, 35]], dtype=float)
    np.testing.assert_array_equal(filter_ignored(boxes, ignore), [False, True])

    # 3 GT objects: two high-score TPs, one medium-score TP + one FP, then low-score FPs
    scores = [0.95, 0.85, 0.60, 0.55, 0.20, 0.10]
    is_tp = [True, True, False, True, False, False]
    f1 = best_fbeta_threshold(scores, is_tp, n_gt=3, beta=1.0)
    f2 = best_fbeta_threshold(scores, is_tp, n_gt=3, beta=2.0)
    # At 0.85: P=1.0, R=2/3 -> F1=0.8, F2=10/14=0.714
    # At 0.55: P=3/4, R=1.0 -> F1=6/7=0.857, F2=15/16=0.9375
    assert f1["threshold"] == pytest.approx(0.55) and f1["fbeta"] == pytest.approx(6 / 7)
    assert f2["threshold"] == pytest.approx(0.55) and f2["fbeta"] == pytest.approx(15 / 16)
    # Case where F1 and F2 disagree: 2 GT; at 0.9 -> 1 TP (P=1, R=0.5, F1=0.667, F2=0.556);
    # at 0.4 -> 2 TP + 2 FP (P=0.5, R=1.0, F1=0.667, F2=0.833) -> F2 strictly picks 0.4!
    f2_recall = best_fbeta_threshold(
        [0.9, 0.5, 0.45, 0.4], [True, False, False, True], n_gt=2, beta=2.0
    )
    assert f2_recall["threshold"] == pytest.approx(0.4)


def test_coco_eval_perfect_and_ignores_masked_fp(tmp_path: Path) -> None:
    p = tmp_path / "img.jpg"
    _write_img(p)
    # Two small (< 32x32) GT boxes and one ignored region
    gt = np.array([[10, 10, 26, 26], [60, 60, 80, 80]], dtype=np.float64)
    ign = np.array([[200, 100, 260, 160]], dtype=np.float64)
    entry = EvalEntry(p, 300, 200, gt, np.array([0, 0]), ign)
    # Predictions include both GT boxes plus a spurious box inside the ignored region
    det = Detections(
        np.array([[10, 10, 26, 26], [60, 60, 80, 80], [210, 110, 240, 140]], np.float32),
        np.array([0.9, 0.8, 0.99], np.float32),
        np.array([0, 0, 0], np.int32),
    )
    res = evaluate_predictions([entry], [det], ["car"])
    assert res.metrics["mAP50"] == pytest.approx(1.0, abs=1e-3)
    assert res.metrics["mAP50_95"] == pytest.approx(1.0, abs=1e-3)
    assert res.metrics["AP_small"] == pytest.approx(1.0, abs=1e-3)
    assert res.thresholds["f1"]["fbeta"] == pytest.approx(1.0, abs=1e-3)
    assert res.thresholds["f2"]["fbeta"] == pytest.approx(1.0, abs=1e-3)

    # Without ignoring, the high-confidence FP would have dropped precision/mAP
    entry_no_ign = EvalEntry(p, 300, 200, gt, np.array([0, 0]), np.zeros((0, 4)))
    res_bad = evaluate_predictions([entry_no_ign], [det], ["car"])
    assert res_bad.metrics["mAP50"] < 0.8


def test_cli_prepare_data_and_eval_split(tmp_path: Path) -> None:
    src = tmp_path / "vd"
    ds = tmp_path / "prepared"
    _make_visdrone_det(src, n_seqs=4, frames_per_seq=2)
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "prepare-data",
            "--dataset",
            "visdrone",
            "--root",
            str(src),
            "--out",
            str(ds),
            "--val-frac",
            "0.25",
            "--test-frac",
            "0.25",
        ],
    )
    assert res.exit_code == 0, res.output
    manifest = json.loads(res.output)
    assert set(manifest["sequences"]) == {"train", "val", "test"}

    # Evaluate a constant oracle predictor on the prepared val split
    def oracle(_img: np.ndarray) -> Detections:
        return Detections(
            np.array([[10, 20, 50, 50]], np.float32),
            np.array([0.95], np.float32),
            np.array([3], np.int32),
        )

    ev = evaluate_split(oracle, ds, "val", class_names_from_dataset(ds))
    assert ev.metrics["mAP50"] == pytest.approx(1.0, abs=1e-3)
    assert ev.n_images > 0 and ev.n_gt == ev.n_images


# ---------------------------------------------------------------------------- training orchestrator
ROOT = Path(__file__).resolve().parents[1]


def test_train_config_loads_yaml_and_validates() -> None:
    cfg = load_train_config(ROOT / "configs" / "train.yaml")
    assert cfg.mode == "baseline"
    assert cfg.model == "yolo11s.pt"
    assert cfg.project == Path("runs/train")
    assert cfg.weights_dir == Path("weights")
    assert cfg.exp_name == "yolo11s_baseline"

    tuned = load_train_config(
        ROOT / "configs" / "train.yaml",
        {"mode": "tuned", "model": "yolov8s.pt", "epochs": 50, "workers": 0},
    )
    assert tuned.mode == "tuned" and tuned.exp_name == "yolov8s_tuned" and tuned.workers == 0
    ov = build_ultralytics_overrides(tuned)
    assert ov["model"] == "yolov8s.pt" and ov["epochs"] == 50 and ov["workers"] == 0

    with pytest.raises(ValueError):
        TrainConfig(batch=0)
    with pytest.raises(ValueError):
        load_train_config(ROOT / "configs" / "train.yaml", {"mode": "invalid"})
    with pytest.raises(ValueError):
        load_train_config(ROOT / "configs" / "train.yaml", {"unknown_flag": 123})


class _FakeBboxes:
    def __init__(self, bboxes: np.ndarray, fmt: str = "xywh") -> None:
        self.bboxes = bboxes
        self.format = fmt


class _FakeInstances:
    """Minimal duck-type of Ultralytics ``Instances`` for unit testing transform integration."""

    def __init__(self, bboxes: np.ndarray, fmt: str = "xywh", normalized: bool = True) -> None:
        self._bboxes = _FakeBboxes(bboxes.astype(np.float32), fmt)
        self.normalized = normalized

    @property
    def bboxes(self) -> np.ndarray:
        return self._bboxes.bboxes

    def convert_bbox(self, format: str) -> None:
        if self._bboxes.format == format:
            return
        b = self._bboxes.bboxes
        if self._bboxes.format == "xyxy" and format == "xywh":
            w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
            self._bboxes.bboxes = np.stack([b[:, 0] + w / 2, b[:, 1] + h / 2, w, h], axis=1)
        elif self._bboxes.format == "xywh" and format == "xyxy":
            hw, hh = b[:, 2] / 2, b[:, 3] / 2
            self._bboxes.bboxes = np.stack(
                [b[:, 0] - hw, b[:, 1] - hh, b[:, 0] + hw, b[:, 1] + hh], axis=1
            )
        self._bboxes.format = format

    def normalize(self, w: int, h: int) -> None:
        if not self.normalized:
            self._bboxes.bboxes = self._bboxes.bboxes / np.array([w, h, w, h], dtype=np.float32)
            self.normalized = True

    def denormalize(self, w: int, h: int) -> None:
        if self.normalized:
            self._bboxes.bboxes = self._bboxes.bboxes * np.array([w, h, w, h], dtype=np.float32)
            self.normalized = False

    def update(self, bboxes: np.ndarray) -> None:
        self._bboxes.bboxes = bboxes


def test_aerial_transform_is_picklable_and_runs_augmentations() -> None:
    tf = AerialAlbumentationsTransform(p_scale=1.0, seed=7)
    _ = tf.transform  # materialize A.Compose before pickling
    restored: AerialAlbumentationsTransform = pickle.loads(pickle.dumps(tf))
    assert restored.p_scale == 1.0 and restored.seed == 7 and restored._tf is None

    img = np.random.default_rng(1).integers(0, 255, (200, 200, 3), dtype=np.uint8)
    # Box 0: valid 40x40 (slightly >1.0 from float rounding), Box 1: tiny 2x2 (< min_area=16)
    xyxy = np.array([[160.0, 80.0, 200.2, 120.0], [20.0, 20.0, 22.0, 22.0]], dtype=np.float32)
    inst = _FakeInstances(xyxy, fmt="xyxy", normalized=False)
    labels: dict[str, Any] = {
        "img": img,
        "cls": np.array([[3.0], [1.0]], dtype=np.float32),
        "instances": inst,
    }
    out = restored(labels)
    assert restored.calls == 1
    assert out["img"].shape == img.shape
    # Tiny 2x2 box dropped by BboxParams(min_area=16), valid box retained in original xyxy/pixel fmt
    assert out["cls"].shape == (1, 1) and int(out["cls"][0, 0]) == 3
    assert inst._bboxes.format == "xyxy" and inst.normalized is False
    assert inst.bboxes.shape == (1, 4)


def test_inject_aerial_transforms_replaces_ultralytics_albumentations() -> None:
    class Albumentations:
        pass

    class Format:
        pass

    class Compose:
        def __init__(self, transforms: list[Any]) -> None:
            self.transforms = transforms

    aerial = AerialAlbumentationsTransform(p_scale=1.0, seed=0)

    # Case 1: nested Compose containing Ultralytics's Albumentations step
    inner = Compose([object(), Albumentations()])
    outer = Compose([inner, Format()])
    assert inject_aerial_transforms(outer, aerial) is True
    assert inner.transforms[1] is aerial

    # Case 2: no Albumentations present -> inserted right before Format
    plain = Compose([object(), Format()])
    assert inject_aerial_transforms(plain, aerial) is True
    assert plain.transforms[1] is aerial and type(plain.transforms[2]).__name__ == "Format"


def test_preflight_dataset_validation_passes_and_catches_errors(tmp_path: Path) -> None:
    # Missing YAML
    with pytest.raises(FileNotFoundError):
        validate_dataset(tmp_path / "missing.yaml")

    # Valid prepared dataset passes
    src = tmp_path / "vd"
    ds = tmp_path / "prepared"
    _make_visdrone_det(src, n_seqs=4, frames_per_seq=2)
    prepare_dataset("visdrone", [src], ds, val_frac=0.25, test_frac=0.0, seed=0)
    check = validate_dataset(ds / "dataset.yaml")
    assert check.num_classes == 10
    assert check.train_images > 0 and check.val_images > 0
    assert check.train_boxes == check.train_images
    assert check.classes_seen == [3]

    # Out-of-range class ID caught
    lbl_file = next((ds / "labels" / "train").glob("*.txt"))
    orig = lbl_file.read_text(encoding="utf-8")
    lbl_file.write_text("99 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        validate_dataset(ds / "dataset.yaml")
    lbl_file.write_text(orig, encoding="utf-8")

    # Empty train image directory caught
    for p in (ds / "images" / "train").glob("*.jpg"):
        p.unlink()
    with pytest.raises(ValueError, match="empty"):
        validate_dataset(ds / "dataset.yaml")


def _fake_torch(cuda_ok: bool) -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.__version__ = "2.5.0+cu124" if cuda_ok else "2.5.0+cpu"  # type: ignore[attr-defined]
    version = types.SimpleNamespace(cuda="12.4" if cuda_ok else None)
    props = types.SimpleNamespace(total_memory=12 * (1024**3))
    cuda = types.SimpleNamespace(
        is_available=lambda: cuda_ok,
        device_count=lambda: 1 if cuda_ok else 0,
        get_device_name=lambda _idx=0: "NVIDIA GeForce RTX 4070",
        get_device_properties=lambda _idx=0: props,
    )
    mod.version = version  # type: ignore[attr-defined]
    mod.cuda = cuda  # type: ignore[attr-defined]
    return mod


def test_cuda_preflight_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    # CUDA available
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(True))
    info = check_cuda_environment("0")
    assert info.cuda_available is True
    assert info.gpu_name == "NVIDIA GeForce RTX 4070"
    assert info.cuda_version == "12.4" and info.vram_gb == pytest.approx(12.0)

    # CUDA unavailable + GPU requested -> fail fast with actionable install hint
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(False))
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        check_cuda_environment("0")

    # CUDA unavailable + explicit CPU -> allowed
    cpu_info = check_cuda_environment("cpu")
    assert cpu_info.cuda_available is False and cpu_info.requested == "cpu"


def test_save_training_artifacts(tmp_path: Path) -> None:
    cfg = TrainConfig(
        mode="tuned",
        model="yolo11s.pt",
        data_yaml=tmp_path / "dataset.yaml",
        weights_dir=tmp_path / "weights",
        name="visdrone_tuned",
    )
    run_dir = tmp_path / "runs" / "train" / "visdrone_tuned"
    best = run_dir / "weights" / "best.pt"
    best.parent.mkdir(parents=True, exist_ok=True)
    best.write_bytes(b"fake-weights")
    report = PreflightReport(
        dataset=DatasetCheck(str(cfg.data_yaml), 10, ["car"], 100, 20, 500, 100, [0]),
        device=DeviceInfo("0", "2.5.0", "8.3.0", True, "12.4", 1, "RTX 4070", 12.0),
    )
    copied, summary_path = save_training_artifacts(
        cfg, report, run_dir, best, {"metrics/mAP50(B)": 0.42}
    )
    assert copied == tmp_path / "weights" / "visdrone_tuned_best.pt"
    assert copied.is_file() and copied.read_bytes() == b"fake-weights"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["mode"] == "tuned" and summary["metrics"]["metrics/mAP50(B)"] == 0.42


def test_cli_train_help_and_check_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    help_res = runner.invoke(app, ["train", "--help"])
    assert help_res.exit_code == 0
    for flag in (
        "--config",
        "--mode",
        "--data",
        "--model",
        "--epochs",
        "--imgsz",
        "--batch",
        "--device",
        "--name",
        "--check-only",
    ):
        assert flag in help_res.output

    # Missing dataset fails cleanly with exit code 1
    bad_res = runner.invoke(
        app,
        [
            "train",
            "--config",
            str(ROOT / "configs" / "train.yaml"),
            "--data",
            str(tmp_path / "nope.yaml"),
            "--check-only",
        ],
    )
    assert bad_res.exit_code == 1
    assert "Dataset YAML not found" in bad_res.output

    # Valid dataset + CUDA available passes --check-only with exit code 0
    src = tmp_path / "vd"
    ds = tmp_path / "prepared"
    _make_visdrone_det(src, n_seqs=4, frames_per_seq=2)
    prepare_dataset("visdrone", [src], ds, val_frac=0.25, test_frac=0.0, seed=0)
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(True))
    ok_res = runner.invoke(
        app,
        [
            "train",
            "--config",
            str(ROOT / "configs" / "train.yaml"),
            "--mode",
            "tuned",
            "--data",
            str(ds / "dataset.yaml"),
            "--check-only",
        ],
    )
    assert ok_res.exit_code == 0, ok_res.output
    assert "NVIDIA GeForce RTX 4070" in ok_res.output
    assert "Custom aerial Albumentations" in ok_res.output

    # Valid dataset + no CUDA + --device 0 fails cleanly with actionable hint
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(False))
    no_cuda = runner.invoke(
        app,
        [
            "train",
            "--config",
            str(ROOT / "configs" / "train.yaml"),
            "--data",
            str(ds / "dataset.yaml"),
            "--device",
            "0",
            "--check-only",
        ],
    )
    assert no_cuda.exit_code == 1
    assert "CUDA is not available" in no_cuda.output


def test_run_training_dispatches_baseline_vs_tuned_augmentations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.train import run_training

    src = tmp_path / "vd"
    ds = tmp_path / "prepared"
    _make_visdrone_det(src, n_seqs=4, frames_per_seq=2)
    prepare_dataset("visdrone", [src], ds, val_frac=0.25, test_frac=0.0, seed=0)

    class _FakeAlbumentations:
        pass

    _FakeAlbumentations.__name__ = "Albumentations"

    class _FakeCompose:
        def __init__(self, transforms: list[Any]) -> None:
            self.transforms = transforms

    class _FakeDataset:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.transforms = _FakeCompose([_FakeAlbumentations()] if mode == "train" else [])

    built_datasets: dict[str, list[_FakeDataset]] = {"baseline": [], "tuned": []}
    active_run: list[str] = [""]

    class _FakeDetectionTrainer:
        def __init__(self, overrides: dict[str, Any]) -> None:
            self.overrides = overrides
            self.save_dir = Path(overrides["project"]) / overrides["name"]
            self.best = self.save_dir / "weights" / "best.pt"
            self.metrics = {"metrics/mAP50(B)": 0.51}

        def build_dataset(
            self, img_path: str, mode: str = "train", batch: int | None = None
        ) -> _FakeDataset:
            return _FakeDataset(mode)

        def train(self) -> None:
            built_datasets[active_run[0]].append(self.build_dataset("train_dir", mode="train"))
            built_datasets[active_run[0]].append(self.build_dataset("val_dir", mode="val"))
            self.best.parent.mkdir(parents=True, exist_ok=True)
            self.best.write_bytes(b"pt-bytes")

    # Wire fake torch + fake ultralytics.models.yolo.detect.DetectionTrainer
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(True))
    u_root = types.ModuleType("ultralytics")
    u_root.__version__ = "8.3.0"  # type: ignore[attr-defined]
    u_models = types.ModuleType("ultralytics.models")
    u_yolo = types.ModuleType("ultralytics.models.yolo")
    u_detect = types.ModuleType("ultralytics.models.yolo.detect")
    u_detect.DetectionTrainer = _FakeDetectionTrainer  # type: ignore[attr-defined]
    for name, mod in (
        ("ultralytics", u_root),
        ("ultralytics.models", u_models),
        ("ultralytics.models.yolo", u_yolo),
        ("ultralytics.models.yolo.detect", u_detect),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    for mode in ("baseline", "tuned"):
        active_run[0] = mode
        cfg = TrainConfig(
            mode=mode,  # type: ignore[arg-type]
            model="yolo11s.pt",
            data_yaml=ds / "dataset.yaml",
            project=tmp_path / "runs" / "train",
            weights_dir=tmp_path / "weights",
            name=f"exp_{mode}",
            epochs=1,
            workers=0,
        )
        res = run_training(cfg)
        assert res["check_only"] is False
        assert Path(res["best_weights"]).is_file()
        assert Path(res["summary_path"]).is_file()

    # Baseline train keeps Ultralytics default Albumentations (not AerialAlbumentationsTransform)
    base_train, base_val = built_datasets["baseline"]
    assert not any(
        isinstance(t, AerialAlbumentationsTransform) for t in base_train.transforms.transforms
    )
    assert base_val.transforms.transforms == []

    # Tuned train injects AerialAlbumentationsTransform; val remains completely untouched
    tuned_train, tuned_val = built_datasets["tuned"]
    assert any(
        isinstance(t, AerialAlbumentationsTransform) for t in tuned_train.transforms.transforms
    )
    assert tuned_val.transforms.transforms == []
