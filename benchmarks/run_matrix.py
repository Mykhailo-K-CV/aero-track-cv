"""Benchmark matrix: {Full-Frame, Static Tiling, Adaptive Tiling} x {PyTorch, ONNX FP32/FP16/INT8}.

Every cell runs the *whole* pipeline (GMC -> tiling/detect/fuse -> track -> geometry) over the same
frames, so the numbers are end-to-end per-frame latencies, with per-stage detail. Optionally each
cell is also scored with COCO metrics on a prepared YOLO split (``--eval-dir``) - the accuracy side
of the tiling trade-off (adaptive tiling is evaluated as its keyframe grid, i.e. = static).

    python -m benchmarks.run_matrix --config configs/default.yaml --source clip.mp4 \
        --model pytorch=weights/best.pt --model fp32=models/m.onnx \
        --model fp16=models/m_fp16.onnx --model int8=models/m_int8.onnx
"""

from __future__ import annotations

import json
import logging
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from aero_track.detection.engine import build_engine, make_predictor
from aero_track.detection.onnx_detector import OnnxDetector
from aero_track.domain.config import AppConfig, load_config
from aero_track.domain.interfaces import Detector
from aero_track.domain.types import FramePacket
from aero_track.runtime.capture import iter_offline
from aero_track.runtime.pipeline import Pipeline

log = logging.getLogger(__name__)
STRATEGIES = ("full", "static", "adaptive")


@dataclass(slots=True)
class BenchRow:
    backend: str
    strategy: str
    frames: int = 0
    tiles_mean: float = 0.0
    dets_mean: float = 0.0
    mean_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    fps: float = 0.0
    detect_mean_ms: float = 0.0
    detect_p95_ms: float = 0.0
    map50: float | None = None
    map50_95: float | None = None
    ap_small: float | None = None
    error: str | None = None


def load_packets(source: str | Path, max_frames: int) -> list[FramePacket]:
    packets: list[FramePacket] = []
    for p in iter_offline(str(source)):
        packets.append(p)
        if len(packets) >= max_frames:
            break
    if not packets:
        raise RuntimeError(f"no frames read from {source}")
    return packets


def make_detector(cfg: AppConfig, path: Path) -> Detector:
    model_cfg = cfg.model.model_copy(update={"path": path})
    if path.suffix.lower() == ".onnx":
        return OnnxDetector(model_cfg)
    if path.suffix.lower() == ".pt":
        from aero_track.detection.torch_detector import TorchDetector

        return TorchDetector(model_cfg)
    raise ValueError(f"unsupported model type: {path}")


def with_strategy(cfg: AppConfig, strategy: str) -> AppConfig:
    return cfg.model_copy(update={"tiling": cfg.tiling.model_copy(update={"mode": strategy})})


def bench_cell(
    cfg: AppConfig,
    detector: Detector,
    backend: str,
    strategy: str,
    packets: list[FramePacket],
    warmup: int,
) -> BenchRow:
    cell_cfg = with_strategy(cfg, strategy)
    pipe = Pipeline(cell_cfg, detector)
    tiles = dets = 0
    n = 0
    for i, p in enumerate(packets):
        res = pipe.process(FramePacket(p.frame_id, p.image, p.capture_ts_ns))
        if i + 1 == warmup:
            pipe.profiler.reset()
        elif i >= warmup:
            tiles += res.record.n_tiles
            dets += res.record.n_detections
            n += 1
    st = pipe.profiler.summary()
    total, det = st["total"], st.get("detect")
    return BenchRow(
        backend,
        strategy,
        n,
        tiles / max(n, 1),
        dets / max(n, 1),
        total.mean_ms,
        total.p50_ms,
        total.p95_ms,
        total.p99_ms,
        pipe.profiler.processing_fps,
        det.mean_ms if det else 0.0,
        det.p95_ms if det else 0.0,
    )


def run_matrix(
    cfg: AppConfig,
    packets: list[FramePacket],
    backends: dict[str, Path],
    strategies: list[str] | tuple[str, ...] = STRATEGIES,
    warmup: int = 5,
    eval_dir: Path | None = None,
    eval_split: str = "val",
    eval_limit: int | None = None,
) -> list[BenchRow]:
    warmup = min(warmup, max(len(packets) - 1, 0))
    rows: list[BenchRow] = []
    for label, path in backends.items():
        try:
            detector = make_detector(cfg, path)
        except (
            Exception
        ) as exc:  # backend unavailable (missing extra / file) must not abort the matrix
            log.warning("backend %s unavailable: %s", label, exc)
            rows += [BenchRow(label, s, error=f"{type(exc).__name__}: {exc}") for s in strategies]
            continue
        for strategy in strategies:
            try:
                row = bench_cell(cfg, detector, label, strategy, packets, warmup)
                if eval_dir is not None and strategy != "adaptive":
                    from training.evaluate import class_names_from_dataset, evaluate_split

                    eng = build_engine(with_strategy(cfg, strategy), detector)
                    res = evaluate_split(
                        make_predictor(eng),
                        eval_dir,
                        eval_split,
                        class_names_from_dataset(eval_dir),
                        eval_limit,
                    )
                    row.map50 = res.metrics["mAP50"]
                    row.map50_95 = res.metrics["mAP50_95"]
                    row.ap_small = res.metrics.get("AP_small")
            except Exception as exc:
                log.debug(traceback.format_exc())
                row = BenchRow(label, strategy, error=f"{type(exc).__name__}: {exc}")
            rows.append(row)
    return rows


def _fmt(v: float | None, spec: str = ".1f") -> str:
    return "-" if v is None else format(v, spec)


def rows_to_table(rows: list[BenchRow]) -> Table:
    t = Table(title="aero-track-cv benchmark matrix", show_lines=False)
    for col in (
        "backend",
        "strategy",
        "tiles",
        "dets",
        "mean ms",
        "p95 ms",
        "det mean",
        "det p95",
        "FPS",
        "mAP50",
        "mAP50:95",
        "AP_s",
        "note",
    ):
        t.add_column(col, justify="left" if col in ("backend", "strategy", "note") else "right")
    for r in rows:
        t.add_row(
            r.backend,
            r.strategy,
            _fmt(r.tiles_mean),
            _fmt(r.dets_mean),
            _fmt(r.mean_ms),
            _fmt(r.p95_ms),
            _fmt(r.detect_mean_ms),
            _fmt(r.detect_p95_ms),
            _fmt(r.fps),
            _fmt(r.map50, ".3f"),
            _fmt(r.map50_95, ".3f"),
            _fmt(r.ap_small, ".3f"),
            (r.error or "")[:60],
        )
    return t


def rows_to_markdown(rows: list[BenchRow]) -> str:
    head = (
        "| backend | strategy | tiles | dets | mean ms | p50 | p95 | p99"
        " | FPS | mAP50 | mAP50:95 | AP_small |"
    )
    sep = "|" + "---|" * 12
    lines = [head, sep]
    for r in rows:
        lines.append(
            f"| {r.backend} | {r.strategy} | {_fmt(r.tiles_mean)} | {_fmt(r.dets_mean)} "
            f"| {_fmt(r.mean_ms)} | {_fmt(r.p50_ms)} | {_fmt(r.p95_ms)} | {_fmt(r.p99_ms)} "
            f"| {_fmt(r.fps)} | {_fmt(r.map50, '.3f')} | {_fmt(r.map50_95, '.3f')} "
            f"| {_fmt(r.ap_small, '.3f')} |" + (f" {r.error}" if r.error else "")
        )
    return "\n".join(lines)


def parse_models(specs: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for s in specs:
        if "=" not in s:
            raise typer.BadParameter(f"--model expects LABEL=PATH, got {s!r}")
        label, path = s.split("=", 1)
        out[label.strip()] = Path(path.strip())
    return out


def run_benchmark(
    config: Path,
    source: Path,
    models: list[str],
    strategies: list[str],
    frames: int,
    warmup: int,
    out: Path | None,
    eval_dir: Path | None,
    eval_split: str,
    eval_limit: int | None,
) -> list[BenchRow]:
    cfg = load_config(config)
    backends: dict[str, Path] = (
        parse_models(models) if models else {str(cfg.model.precision): cfg.model.path}
    )
    for s in strategies:
        if s not in STRATEGIES:
            raise typer.BadParameter(f"unknown strategy {s!r}; choose from {STRATEGIES}")
    rows = run_matrix(
        cfg,
        load_packets(source, frames),
        backends,
        strategies,
        warmup,
        eval_dir,
        eval_split,
        eval_limit,
    )
    Console().print(rows_to_table(rows))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")
        out.with_suffix(".md").write_text(rows_to_markdown(rows) + "\n", encoding="utf-8")
    return rows


app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    config: Annotated[Path, typer.Option(help="App config YAML")] = Path("configs/default.yaml"),
    source: Annotated[Path, typer.Option(help="Video file used for timing")] = Path("clip.mp4"),
    model: Annotated[
        list[str] | None, typer.Option(help="LABEL=PATH (.onnx or .pt), repeatable")
    ] = None,
    strategy: Annotated[
        list[str] | None, typer.Option(help="full | static | adaptive (repeatable)")
    ] = None,
    frames: Annotated[int, typer.Option(help="Max frames to benchmark")] = 120,
    warmup: Annotated[int, typer.Option(help="Frames excluded from stats")] = 5,
    out: Annotated[Path | None, typer.Option(help="Write JSON (+ .md) results here")] = None,
    eval_dir: Annotated[
        Path | None, typer.Option(help="Prepared YOLO dataset for mAP columns")
    ] = None,
    eval_split: str = "val",
    eval_limit: Annotated[int | None, typer.Option(help="Max eval images")] = None,
) -> None:
    if strategy is None:
        strategy = []
    if model is None:
        model = []
    run_benchmark(
        config,
        source,
        model,
        strategy or list(STRATEGIES),
        frames,
        warmup,
        out,
        eval_dir,
        eval_split,
        eval_limit,
    )


if __name__ == "__main__":
    app()
