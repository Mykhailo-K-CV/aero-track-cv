"""Typer CLI: ``run``, ``train``, ``benchmark``, ``export``, ``prepare-data``, ``eval``,
``inspect``, ``live-compare``."""

from __future__ import annotations

import importlib
import json
import logging
import sys
from enum import StrEnum
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from aero_track.domain.config import load_config
from aero_track.viz.inspector import FilterCase, Layout, SizeRange, SortBy

app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="aero-track-cv command line interface"
)
console = Console()


class Mode(StrEnum):
    full = "full"
    static = "static"
    adaptive = "adaptive"


class TrainMode(StrEnum):
    baseline = "baseline"
    tuned = "tuned"


class Dataset(StrEnum):
    visdrone = "visdrone"
    uavdt = "uavdt"


def _repo_module(name: str) -> ModuleType:
    """``training`` / ``benchmarks`` live beside ``src/`` in a source checkout (not in wheel)."""
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / name.split(".")[0]).is_dir() and str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        raise typer.BadParameter(
            f"'{name}' is only available from a source checkout (pip install -e .)"
        ) from exc


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


Verbose = Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging")]


# --------------------------------------------------------------------------- run
@app.command()
def run(
    config: Annotated[Path, typer.Option("--config", "-c", help="App config YAML")] = Path(
        "configs/default.yaml"
    ),
    source: Annotated[
        str | None, typer.Option(help="Video file, camera index or stream URL")
    ] = None,
    video_out: Annotated[Path | None, typer.Option(help="Write HUD overlay video here")] = None,
    telemetry_out: Annotated[Path | None, typer.Option(help="Write JSONL telemetry here")] = None,
    display: Annotated[
        bool | None, typer.Option("--display/--no-display", help="Show a live window")
    ] = None,
    realtime: Annotated[
        bool | None,
        typer.Option("--realtime/--offline", help="Drop-oldest live buffer vs lossless file mode"),
    ] = None,
    mode: Annotated[Mode | None, typer.Option(help="Override tiling mode")] = None,
    model: Annotated[Path | None, typer.Option(help="Override ONNX model path")] = None,
    max_frames: Annotated[int | None, typer.Option(help="Stop after N frames")] = None,
    verbose: Verbose = False,
) -> None:
    """Run the detection + tracking + geometry pipeline on a video source."""
    _setup_logging(verbose)
    from aero_track.runtime.pipeline import Pipeline, run_stream
    from aero_track.runtime.telemetry import JsonlTelemetryWriter

    overrides: dict[str, Any] = {}
    if video_out is not None:
        overrides.setdefault("output", {})["video_path"] = str(video_out)
    if telemetry_out is not None:
        overrides.setdefault("output", {})["telemetry_path"] = str(telemetry_out)
    if display is not None:
        overrides.setdefault("output", {})["display"] = display
    if mode is not None:
        overrides.setdefault("tiling", {})["mode"] = mode.value
    if model is not None:
        overrides.setdefault("model", {})["path"] = str(model)
    cfg = load_config(config, overrides)
    src = source if source is not None else cfg.runtime.source
    if src is None:
        raise typer.BadParameter("no source: pass --source or set runtime.source in the config")

    telemetry = (
        JsonlTelemetryWriter(cfg.output.telemetry_path) if cfg.output.telemetry_path else None
    )
    pipeline = Pipeline.from_config(cfg, telemetry=telemetry)
    summary = run_stream(pipeline, src, realtime=realtime, max_frames=max_frames)
    _print_profile(summary)


def _print_profile(summary: dict[str, Any]) -> None:
    table = Table(title=f"{summary['frames']} frames, {summary['dropped_frames']} dropped")
    for c in ("stage", "n", "mean ms", "p50", "p95", "p99"):
        table.add_column(c, justify="left" if c == "stage" else "right")
    for name, s in summary["profile"]["stages"].items():
        table.add_row(
            name,
            str(int(s["count"])),
            f"{s['mean_ms']:.2f}",
            f"{s['p50_ms']:.2f}",
            f"{s['p95_ms']:.2f}",
            f"{s['p99_ms']:.2f}",
        )
    console.print(table)
    console.print(
        f"effective FPS {summary['profile']['effective_fps']:.1f} | "
        f"processing FPS {summary['profile']['processing_fps']:.1f}"
    )


# --------------------------------------------------------------------------- benchmark
@app.command()
def benchmark(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/default.yaml"),
    source: Annotated[Path, typer.Option(help="Video file used for timing")] = Path("clip.mp4"),
    model: Annotated[
        list[str] | None, typer.Option(help="LABEL=PATH (.onnx/.pt), repeatable")
    ] = None,
    strategy: Annotated[
        list[str] | None, typer.Option(help="full | static | adaptive, repeatable")
    ] = None,
    frames: int = 120,
    warmup: int = 5,
    out: Annotated[Path | None, typer.Option(help="Write JSON (+ .md) results")] = None,
    eval_dir: Annotated[
        Path | None, typer.Option(help="Prepared YOLO dataset for mAP columns")
    ] = None,
    eval_split: str = "val",
    eval_limit: int | None = None,
    verbose: Verbose = False,
) -> None:
    """Latency (and optional accuracy) matrix: tiling strategy x inference backend."""
    if strategy is None:
        strategy = []
    if model is None:
        model = []
    _setup_logging(verbose)
    rm = _repo_module("benchmarks.run_matrix")
    rm.run_benchmark(
        config,
        source,
        model,
        strategy or list(rm.STRATEGIES),
        frames,
        warmup,
        out,
        eval_dir,
        eval_split,
        eval_limit,
    )


# --------------------------------------------------------------------------- export
@app.command()
def export(
    weights: Annotated[
        Path, typer.Option(help="Ultralytics .pt weights, or an existing FP32 .onnx")
    ],
    out_dir: Annotated[Path, typer.Option(help="Output directory")] = Path("models"),
    precisions: Annotated[
        list[str] | None, typer.Option(help="fp32 | fp16 | int8 (repeatable)")
    ] = None,
    imgsz: int = 640,
    calib_dir: Annotated[
        Path | None, typer.Option(help="Image folder for INT8 calibration")
    ] = None,
    calib_samples: int = 200,
    calib_crop: Annotated[
        int | None, typer.Option(help="Random crop size for calibration (match tile size)")
    ] = None,
    verbose: Verbose = False,
) -> None:
    """Export weights to ONNX FP32 and derive FP16 / INT8 variants."""
    if precisions is None:
        precisions = ["fp32", "fp16"]
    _setup_logging(verbose)
    from aero_track.detection import export as ex

    for p in precisions:
        if p not in ("fp32", "fp16", "int8"):
            raise typer.BadParameter(f"unknown precision {p!r}")
    if "int8" in precisions and calib_dir is None:
        raise typer.BadParameter("--calib-dir is required for int8")
    stem = weights.stem
    fp32 = out_dir / f"{stem}_fp32.onnx"
    if weights.suffix.lower() == ".onnx":
        out_dir.mkdir(parents=True, exist_ok=True)
        if weights.resolve() != fp32.resolve():
            fp32.write_bytes(weights.read_bytes())
    else:
        ex.export_pt_to_onnx(weights, fp32, imgsz=imgsz)
    console.print(f"[green]fp32[/green] {fp32}")
    if "fp16" in precisions:
        console.print(f"[green]fp16[/green] {ex.convert_fp16(fp32, out_dir / f'{stem}_fp16.onnx')}")
    if "int8" in precisions:
        assert calib_dir is not None
        path = ex.quantize_int8(
            fp32,
            out_dir / f"{stem}_int8.onnx",
            calib_dir,
            (imgsz, imgsz),
            calib_samples,
            calib_crop,
        )
        console.print(f"[green]int8[/green] {path}")


# --------------------------------------------------------------------------- prepare-data
@app.command("prepare-data")
def prepare_data(
    dataset: Annotated[Dataset, typer.Option(help="visdrone | uavdt")],
    root: Annotated[
        list[Path],
        typer.Option(help="Dataset root(s); repeat to merge e.g. official train+val dirs"),
    ],
    out: Annotated[
        Path | None,
        typer.Option(help="Output YOLO dataset dir (default: data/processed/<dataset>)"),
    ] = None,
    stride: Annotated[int, typer.Option(help="Keep every Nth frame per sequence")] = 1,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 0,
    mask_others: Annotated[
        bool, typer.Option(help="Also mask VisDrone class 11 ('others')")
    ] = False,
    uavdt_images: Annotated[
        Path | None, typer.Option(help="UAVDT sequences dir (default: <root>/UAV-benchmark-M)")
    ] = None,
    uavdt_gt: Annotated[Path | None, typer.Option(help="UAVDT GT dir")] = None,
) -> None:
    """Sequence-grouped split + ignored-region masking -> YOLO dataset."""
    pd = _repo_module("training.prepare_dataset")
    out_dir = out if out is not None else (Path("data/processed") / dataset.value)
    manifest = pd.prepare_dataset(
        dataset.value,
        root,
        out_dir,
        val_frac,
        test_frac,
        stride,
        seed,
        mask_others,
        uavdt_images,
        uavdt_gt,
    )
    console.print_json(json.dumps(manifest))


# --------------------------------------------------------------------------- train
@app.command()
def train(
    config: Annotated[Path, typer.Option("--config", "-c", help="Training config YAML")] = Path(
        "configs/train.yaml"
    ),
    mode: Annotated[
        TrainMode | None, typer.Option(help="baseline (Ultralytics defaults) | tuned (aerial augs)")
    ] = None,
    data: Annotated[Path | None, typer.Option(help="Override dataset.yaml path")] = None,
    model: Annotated[
        str | None, typer.Option(help="Model weights or YAML (e.g. yolo11s.pt, yolov8s.pt)")
    ] = None,
    epochs: Annotated[int | None, typer.Option(help="Override training epochs")] = None,
    imgsz: Annotated[int | None, typer.Option(help="Override input image size")] = None,
    batch: Annotated[
        int | None, typer.Option(help="Override batch size (positive int or -1)")
    ] = None,
    workers: Annotated[
        int | None, typer.Option(help="DataLoader worker processes (0 for single-process Windows)")
    ] = None,
    device: Annotated[str | None, typer.Option(help="CUDA device ('0', '0,1') or 'cpu'")] = None,
    name: Annotated[str | None, typer.Option(help="Experiment name under runs/train/")] = None,
    check_only: Annotated[
        bool, typer.Option("--check-only", help="Run dataset + GPU pre-flight checks only")
    ] = False,
    verbose: Verbose = False,
) -> None:
    """Train a detector in reproducible `baseline` or `tuned` (aerial Albumentations) mode."""
    _setup_logging(verbose)
    tr = _repo_module("training.train")

    overrides: dict[str, Any] = {}
    if mode is not None:
        overrides["mode"] = mode.value
    if data is not None:
        overrides["data_yaml"] = str(data)
    if model is not None:
        overrides["model"] = model
    if epochs is not None:
        overrides["epochs"] = epochs
    if imgsz is not None:
        overrides["imgsz"] = imgsz
    if batch is not None:
        overrides["batch"] = batch
    if workers is not None:
        overrides["workers"] = workers
    if device is not None:
        overrides["device"] = device
    if name is not None:
        overrides["name"] = name

    cfg = tr.load_train_config(config, overrides)
    try:
        tr.run_training(cfg, check_only=check_only, console=console)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        console.print(f"[bold red]Pre-flight / training error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


# --------------------------------------------------------------------------- eval
@app.command("eval")
def eval_(
    dataset_dir: Annotated[Path, typer.Option(help="Dataset produced by prepare-data")],
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/default.yaml"),
    split: str = "val",
    mode: Annotated[Mode | None, typer.Option(help="Override tiling mode")] = None,
    model: Annotated[Path | None, typer.Option(help="Override ONNX model path")] = None,
    conf: Annotated[
        float, typer.Option(help="Detector confidence floor used for AP (low!)")
    ] = 0.001,
    limit: Annotated[int | None, typer.Option(help="Max images")] = None,
    out: Annotated[Path | None, typer.Option(help="Write metrics JSON here")] = None,
    verbose: Verbose = False,
) -> None:
    """COCO mAP@50 / mAP@50:95 / AP_small and the optimal F1/F2 confidence threshold."""
    _setup_logging(verbose)
    from aero_track.detection.engine import build_engine, make_predictor
    from aero_track.detection.onnx_detector import OnnxDetector

    ev = _repo_module("training.evaluate")
    overrides: dict[str, Any] = {"model": {"conf_threshold": conf}}
    if mode is not None:
        overrides["tiling"] = {"mode": mode.value}
    if model is not None:
        overrides["model"]["path"] = str(model)
    cfg = load_config(config, overrides)
    names = cfg.model.class_names or ev.class_names_from_dataset(dataset_dir)
    predictor = make_predictor(build_engine(cfg, OnnxDetector(cfg.model)))
    result = ev.evaluate_split(predictor, dataset_dir, split, names, limit)
    payload = result.to_dict()
    console.print_json(json.dumps(payload))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- inspect
@app.command("inspect")
def inspect_(
    model: Annotated[Path, typer.Option(help="Primary / tuned model (.pt or .onnx)")],
    baseline_model: Annotated[
        Path | None, typer.Option(help="Baseline model (.pt/.onnx) for comparison & diff")
    ] = None,
    pretrained_model: Annotated[
        Path | None,
        typer.Option(help="Optional raw pretrained model (e.g. yolo11s.pt), classes remapped"),
    ] = None,
    dataset_dir: Annotated[Path, typer.Option(help="Dataset produced by prepare-data")] = Path(
        "data/processed/uavdt"
    ),
    split: Annotated[str, typer.Option(help="test | val | train")] = "test",
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/default.yaml"),
    mode: Annotated[Mode, typer.Option(help="Tiling mode")] = Mode.adaptive,
    conf: Annotated[float, typer.Option(help="Display / matching confidence threshold")] = 0.40,
    iou: Annotated[float, typer.Option(help="IoU threshold for a GT match")] = 0.50,
    size: Annotated[SizeRange, typer.Option(help="COCO object size filter")] = SizeRange.all,
    classes: Annotated[
        str | None, typer.Option(help="Comma-separated class names / ids, e.g. truck,bus")
    ] = None,
    filter_case: Annotated[FilterCase, typer.Option(help="Frame-level filter")] = FilterCase.all,
    seq: Annotated[
        str | None, typer.Option(help="Sequence prefix(es), e.g. M1301 or M1301,M0403")
    ] = None,
    scene_attr: Annotated[
        str | None,
        typer.Option(help="UAVDT scene attributes (AND), e.g. night | fog | low-alt,daylight"),
    ] = None,
    attr_dir: Annotated[Path, typer.Option(help="UAVDT M_attr directory")] = Path(
        "data/raw/uavdt/M_attr"
    ),
    sort_by: Annotated[SortBy, typer.Option(help="Frame ordering")] = SortBy.none,
    limit: Annotated[int, typer.Option(help="Max frames kept after filtering (0 = all)")] = 30,
    max_images: Annotated[
        int | None, typer.Option(help="Scan at most N images (after --seq/--scene-attr)")
    ] = None,
    layout: Annotated[Layout, typer.Option(help="side-by-side | diff")] = Layout.side_by_side,
    out_dir: Annotated[Path, typer.Option(help="Output directory")] = Path("runs/inspect"),
    save_frames: Annotated[
        bool, typer.Option("--save-frames/--no-save-frames", help="Write annotated JPEGs")
    ] = True,
    video_out: Annotated[
        Path | None, typer.Option(help="Compile the selected frames into an MP4")
    ] = None,
    fps: Annotated[float, typer.Option(help="FPS of --video-out")] = 5.0,
    scale: Annotated[float, typer.Option(help="Resize factor of each panel")] = 1.0,
    labels: Annotated[
        bool, typer.Option("--labels/--no-labels", help="Per-box text labels")
    ] = True,
    interactive: Annotated[
        bool,
        typer.Option("--interactive/--no-interactive", help="OpenCV viewer after export"),
    ] = False,
    device: Annotated[
        str | None, typer.Option(help="PyTorch device for .pt models ('0', 'cpu')")
    ] = None,
    verbose: Verbose = False,
) -> None:
    """Visual inspection: TP / CLS_ERR / FP / FN overlays, baseline-vs-tuned panels and diffs."""
    _setup_logging(verbose)
    from rich.progress import track

    from aero_track.detection.engine import build_engine, make_predictor
    from aero_track.viz import inspector as ins

    ev = _repo_module("training.evaluate")
    needs_baseline = (
        layout == Layout.diff
        or filter_case == FilterCase.tuned_wins
        or sort_by == SortBy.tuned_gain
    )
    if needs_baseline and baseline_model is None:
        raise typer.BadParameter(
            "--baseline-model is required for --layout diff, --filter-case tuned_wins "
            "and --sort-by tuned_gain"
        )
    for p in (model, baseline_model, pretrained_model):
        if p is not None and not p.is_file():
            raise typer.BadParameter(f"model not found: {p}")
    if not (dataset_dir / "images" / split).is_dir():
        raise typer.BadParameter(f"no images/{split} under {dataset_dir}")

    names = ev.class_names_from_dataset(dataset_dir)
    try:
        class_ids = ins.parse_classes(classes, names)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    # frame pre-selection (before any inference): sequence prefix and scene attributes
    seq_filter = ins.make_sequence_filter(seq)
    attr_seqs: set[str] | None = None
    if scene_attr:
        if not attr_dir.is_dir():
            raise typer.BadParameter(f"--scene-attr needs UAVDT attributes in {attr_dir}")
        try:
            attr_seqs = ins.sequences_with_attrs(ins.load_scene_attributes(attr_dir), scene_attr)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        console.print(f"scene '{scene_attr}': {len(attr_seqs)} sequences")

    def keep_path(p: Path) -> bool:
        if seq_filter is not None and not seq_filter(p):
            return False
        return attr_seqs is None or ins.sequence_of(p) in attr_seqs

    entries = ev.load_yolo_split(dataset_dir, split, max_images, path_filter=keep_path)
    if not entries:
        raise typer.BadParameter("no images match --seq / --scene-attr")

    cfg = load_config(
        config,
        {
            "model": {"path": str(model), "conf_threshold": conf, "class_names": names},
            "tiling": {"mode": mode.value},
        },
    )
    specs = [
        (ins.PRETRAINED, pretrained_model),
        (ins.BASELINE, baseline_model),
        (ins.PRIMARY, model),
    ]
    predictors: dict[str, ins.Predictor] = {}
    titles: dict[str, str] = {}
    for label, path in specs:
        if path is None:
            continue
        det, _ = ins.load_detector(cfg.model, path, names, device)
        predictors[label] = make_predictor(build_engine(cfg, det))
        titles[label] = f"{label.upper()}  {path.name}  [{mode.value}]"

    opts = ins.InspectOptions(
        iou=iou,
        conf=conf,
        size=size,
        class_ids=class_ids,
        filter_case=filter_case,
        sort_by=sort_by,
        limit=limit,
        baseline=ins.BASELINE if baseline_model is not None else None,
    )
    settings = ins.RenderSettings(
        names=names,
        layout=layout,
        order=list(predictors),
        baseline=opts.baseline,
        titles=titles,
        labels=labels,
        scale=scale,
    )
    meta = {
        "dataset_dir": str(dataset_dir),
        "split": split,
        "mode": mode.value,
        "layout": layout.value,
        "seq": seq,
        "scene_attr": scene_attr,
        "model_paths": {lb: str(p) for lb, p in specs if p is not None},
    }
    try:
        summary = ins.run_inspection(
            track(entries, description=f"inspecting {len(entries)} images", console=console),
            predictors,
            opts,
            settings,
            out_dir=out_dir,
            save_frames=save_frames,
            video_out=video_out,
            fps=fps,
            interactive=interactive,
            meta=meta,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    _print_inspect_summary(summary, out_dir)


def _print_inspect_summary(summary: dict[str, Any], out_dir: Path) -> None:
    table = Table(
        title=f"{summary['n_selected']} / {summary['n_scanned']} frames selected "
        f"(filters: {summary['filters']['filter_case']}, size={summary['filters']['size']})"
    )
    for c in ("model", "TP", "FP", "FN", "CLS_ERR", "P", "R", "F1", "ms"):
        table.add_column(c, justify="left" if c == "model" else "right")
    for label, m in summary["models"].items():
        table.add_row(
            label,
            str(m["tp"]),
            str(m["fp"]),
            str(m["fn"]),
            str(m["cls_err"]),
            f"{m['precision']:.3f}",
            f"{m['recall']:.3f}",
            f"{m['f1']:.3f}",
            f"{m['mean_ms']:.1f}",
        )
    console.print(table)
    if "diff" in summary:
        d = summary["diff"]
        console.print(f"gained {d['gained']} | lost {d['lost']} | net {d['net']:+d}")
    console.print(f"outputs -> {out_dir} (summary.json)")
    if summary.get("video"):
        console.print(f"video -> {summary['video']}")


# --------------------------------------------------------------------------- live-compare
@app.command("live-compare")
def live_compare(
    model: Annotated[Path, typer.Option(help="Primary / tuned model (.pt or .onnx)")],
    source: Annotated[
        str | None,
        typer.Option(
            help="Video path, camera index ('0') or stream URL; optional if --dataset-dir + --seq"
        ),
    ] = None,
    baseline_model: Annotated[
        Path | None, typer.Option(help="Baseline model (.pt/.onnx) for side-by-side & diff")
    ] = None,
    pretrained_model: Annotated[
        Path | None,
        typer.Option(help="Optional pretrained model (e.g. yolo11s.pt), classes auto-remapped"),
    ] = None,
    dataset_dir: Annotated[
        Path | None, typer.Option(help="Prepared YOLO dataset dir (enables GT/TP/FP/FN overlay)")
    ] = None,
    seq: Annotated[
        str | None, typer.Option(help="Sequence prefix (e.g. M1301 or M0401) for GT sync/stream")
    ] = None,
    split: Annotated[
        str, typer.Option(help="Dataset split for --seq: auto | test | val | train")
    ] = "auto",
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("configs/default.yaml"),
    mode: Annotated[Mode, typer.Option(help="Initial tiling mode")] = Mode.adaptive,
    view: Annotated[Layout, typer.Option(help="side-by-side | diff")] = Layout.side_by_side,
    conf: Annotated[float, typer.Option(help="Initial confidence threshold")] = 0.40,
    iou: Annotated[float, typer.Option(help="IoU threshold for GT & diff matching")] = 0.50,
    fps: Annotated[
        float, typer.Option(help="Target playback FPS (0 = auto from source / sequence stride)")
    ] = 0.0,
    loop: Annotated[
        bool, typer.Option("--loop/--no-loop", help="Loop file or sequence playback continuously")
    ] = True,
    realtime: Annotated[
        bool,
        typer.Option(
            "--realtime/--paced",
            help="Drop-oldest realtime pacing vs. process every frame at target FPS",
        ),
    ] = False,
    with_tracking: Annotated[
        bool,
        typer.Option(
            "--with-tracking/--no-tracking", help="Attach GMC + ByteTrack tracker per panel"
        ),
    ] = False,
    max_width: Annotated[
        int, typer.Option(help="Auto-scale multi-panel window width to fit screen")
    ] = 1600,
    out_dir: Annotated[Path, typer.Option(help="Directory for snapshots / recordings")] = Path(
        "runs/live_compare"
    ),
    video_out: Annotated[
        Path | None, typer.Option(help="Record the live comparison HUD stream to this video path")
    ] = None,
    headless_frames: Annotated[
        int | None, typer.Option(help="Run N frames without cv2.imshow (testing / recording)")
    ] = None,
    device: Annotated[
        str | None, typer.Option(help="PyTorch device for .pt models ('0', 'cpu')")
    ] = None,
    verbose: Verbose = False,
) -> None:
    """Real-time side-by-side or diff video comparison with interactive HUD controls."""
    _setup_logging(verbose)
    from aero_track.viz import inspector as ins
    from aero_track.viz import live_compare as lc

    if source is None and (dataset_dir is None or not seq):
        raise typer.BadParameter("provide --source OR both --dataset-dir and --seq")
    if view == Layout.diff and baseline_model is None:
        raise typer.BadParameter("--view diff requires --baseline-model")
    for p in (model, baseline_model, pretrained_model):
        if p is not None and not p.is_file():
            raise typer.BadParameter(f"model not found: {p}")

    entries: list[Any] = []
    dataset_names: list[str] | None = None
    seq_default_fps = 6.0
    if dataset_dir is not None:
        ev = _repo_module("training.evaluate")
        if (dataset_dir / "dataset.yaml").is_file():
            dataset_names = ev.class_names_from_dataset(dataset_dir)
        if seq:
            try:
                resolved_split = lc.resolve_sequence_split(dataset_dir, seq, split)
            except FileNotFoundError as exc:
                raise typer.BadParameter(str(exc)) from exc
            entries = ev.load_yolo_split(
                dataset_dir, resolved_split, path_filter=ins.make_sequence_filter(seq)
            )
            if not entries:
                raise typer.BadParameter(
                    f"no images match --seq {seq!r} in {dataset_dir}/images/{resolved_split}"
                )
            seq_default_fps = lc.infer_sequence_fps(dataset_dir)
            console.print(
                f"sequence [bold]{seq}[/bold] ({resolved_split}): "
                f"{len(entries)} frames with GT (default {seq_default_fps:.1f} FPS)"
            )

    overrides: dict[str, Any] = {
        "model": {"path": str(model), "conf_threshold": min(conf, lc.DETECTOR_CONF_FLOOR)},
        "tiling": {"mode": mode.value},
    }
    if dataset_names:
        overrides["model"]["class_names"] = dataset_names
    cfg = load_config(config, overrides)

    specs: list[tuple[str, Path]] = []
    if pretrained_model is not None:
        specs.append((ins.PRETRAINED, pretrained_model))
    if baseline_model is not None:
        specs.append((ins.BASELINE, baseline_model))
    specs.append((ins.PRIMARY, model))

    runners, names = lc.load_comparison_runners(
        cfg,
        specs,
        dataset_names=dataset_names,
        device=device,
        with_tracking=with_tracking,
    )
    try:
        frame_source = lc.FrameSource(
            source=source,
            entries=entries or None,
            target_fps=fps,
            loop=loop,
            realtime=realtime,
            sequence_default_fps=seq_default_fps,
        )
    except (RuntimeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    opts = lc.LiveCompareOptions(
        view=view,
        tiling_mode=mode.value,
        conf=conf,
        iou=iou,
        fps=fps,
        loop=loop,
        realtime=realtime,
        with_tracking=with_tracking,
        max_width=max_width,
        out_dir=out_dir,
        video_out=video_out,
        headless_frames=headless_frames,
    )
    summary = lc.run_live_compare(frame_source, runners, names, opts)
    _print_live_summary(summary)


def _print_live_summary(summary: dict[str, Any]) -> None:
    has_gt = any("gt_metrics" in m for m in summary["models"].values())
    table = Table(
        title=f"live-compare session: {summary['frames_processed']} frames "
        f"({summary['session_fps']:.1f} FPS, {summary['dropped_frames']} dropped)"
    )
    cols = ["model", "avg FPS", "mean ms", "p95 ms", "dets"]
    if has_gt:
        cols.extend(["TP", "FP", "FN", "CLS", "P", "R", "F1"])
    for c in cols:
        table.add_column(c, justify="left" if c == "model" else "right")
    for label, m in summary["models"].items():
        row = [
            label,
            f"{m['avg_fps']:.1f}",
            f"{m['mean_ms']:.1f}",
            f"{m['p95_ms']:.1f}",
            str(m["total_detections"]),
        ]
        if has_gt:
            g = m["gt_metrics"]
            row.extend(
                [
                    str(g["tp"]),
                    str(g["fp"]),
                    str(g["fn"]),
                    str(g["cls_err"]),
                    f"{g['precision']:.3f}",
                    f"{g['recall']:.3f}",
                    f"{g['f1']:.3f}",
                ]
            )
        table.add_row(*row)
    console.print(table)
    if summary.get("snapshots_saved"):
        console.print(f"snapshots saved: {summary['snapshots_saved']}")
    if summary.get("video_out"):
        console.print(f"recorded video -> {summary['video_out']}")


if __name__ == "__main__":
    app()
