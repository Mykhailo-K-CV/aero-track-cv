"""Reproducible Ultralytics training orchestrator with aerial Albumentations integration.

Supports two experiment modes:
* ``baseline`` - standard Ultralytics defaults (custom aerial Albumentations disabled).
* ``tuned``    - replaces Ultralytics's train-split Albumentations hook with
  :func:`training.augmentations.build_train_transform` (MotionBlur, BrightnessContrast,
  RandomGamma, GaussNoise, ImageCompression, ``BboxParams(min_visibility=0.3, min_area=16)``)
  while keeping the validation split completely unaugmented.

Windows safety: :class:`AerialAlbumentationsTransform` is a top-level picklable class that
lazily instantiates the Albumentations pipeline inside each worker process.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import albumentations as A
import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator
from rich.console import Console
from rich.table import Table

from aero_track.domain.config import deep_merge
from training.augmentations import augment, build_train_transform

log = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# --------------------------------------------------------------------------- config
class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    mode: Literal["baseline", "tuned"] = "baseline"
    model: str = "yolo11s.pt"
    data_yaml: Path = Path("data/processed/visdrone/dataset.yaml")
    imgsz: PositiveInt = 640
    epochs: PositiveInt = 100
    batch: int = Field(16, ge=-1)
    workers: int = Field(4, ge=0)
    device: str = "0"
    seed: int = Field(42, ge=0)
    patience: int = Field(30, ge=0)
    project: Path = Path("runs/train")
    name: str | None = None
    weights_dir: Path = Path("weights")
    aug_p_scale: float = Field(1.0, gt=0.0, le=2.0)
    extra_args: dict[str, Any] = Field(default_factory=dict)

    @field_validator("batch")
    @classmethod
    def _batch_nonzero(cls, v: int) -> int:
        if v == 0:
            raise ValueError("batch must be a positive integer or -1 (AutoBatch)")
        return v

    @property
    def exp_name(self) -> str:
        if self.name:
            return self.name
        return f"{Path(self.model).stem}_{self.mode}"


def load_train_config(path: str | Path, overrides: dict[str, Any] | None = None) -> TrainConfig:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"{cfg_path}: top level must be a mapping")
    if overrides:
        raw = deep_merge(raw, overrides)
    return TrainConfig.model_validate(raw)


# --------------------------------------------------------------------------- preflight checks
@dataclass(slots=True)
class DatasetCheck:
    data_yaml: str
    num_classes: int
    class_names: list[str]
    train_images: int
    val_images: int
    train_boxes: int
    val_boxes: int
    classes_seen: list[int]


@dataclass(slots=True)
class DeviceInfo:
    requested: str
    torch_version: str | None
    ultralytics_version: str | None
    cuda_available: bool
    cuda_version: str | None = None
    gpu_count: int = 0
    gpu_name: str | None = None
    vram_gb: float | None = None


@dataclass(slots=True)
class PreflightReport:
    dataset: DatasetCheck
    device: DeviceInfo

    def to_dict(self) -> dict[str, Any]:
        return {"dataset": asdict(self.dataset), "device": asdict(self.device)}


def _parse_names(raw_names: Any) -> list[str]:
    if isinstance(raw_names, dict):
        return [str(raw_names[k]) for k in sorted(raw_names, key=int)]
    if isinstance(raw_names, list):
        return [str(n) for n in raw_names]
    raise ValueError(f"dataset.yaml 'names' must be a list or mapping, got {type(raw_names)}")


def _resolve_split_dirs(base: Path, entry: Any, split_name: str) -> list[Path]:
    if entry is None:
        raise ValueError(f"dataset.yaml is missing required '{split_name}' entry")
    items = entry if isinstance(entry, list) else [entry]
    dirs: list[Path] = []
    for item in items:
        p = Path(str(item))
        dirs.append(p if p.is_absolute() else (base / p))
    return dirs


def _images_to_labels_dir(img_dir: Path) -> Path:
    parts = list(img_dir.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            parts[idx] = "labels"
            return Path(*parts)
    return img_dir.parent / "labels"


def _scan_split(
    split_dirs: list[Path], num_classes: int, split_name: str
) -> tuple[int, int, set[int]]:
    n_images = 0
    n_boxes = 0
    seen: set[int] = set()
    for img_dir in split_dirs:
        if not img_dir.is_dir():
            raise FileNotFoundError(f"{split_name} image directory does not exist: {img_dir}")
        imgs = [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
        if not imgs:
            raise ValueError(f"{split_name} image directory is empty: {img_dir}")
        n_images += len(imgs)
        lbl_dir = _images_to_labels_dir(img_dir)
        if not lbl_dir.is_dir():
            raise FileNotFoundError(
                f"{split_name} labels directory does not exist: {lbl_dir} "
                f"(expected beside {img_dir})"
            )
        for img in imgs:
            lbl = lbl_dir / f"{img.stem}.txt"
            if not lbl.is_file():
                continue
            for lineno, raw_line in enumerate(
                lbl.read_text(encoding="utf-8").splitlines(), start=1
            ):
                toks = raw_line.strip().split()
                if not toks:
                    continue
                if len(toks) < 5:
                    raise ValueError(
                        f"Malformed YOLO label at {lbl}:{lineno} (expected >= 5 columns)"
                    )
                cls_f = float(toks[0])
                cls_id = int(cls_f)
                if cls_id != cls_f or not (0 <= cls_id < num_classes):
                    raise ValueError(
                        f"Class ID {toks[0]} at {lbl}:{lineno} is outside [0, {num_classes - 1}] "
                        f"defined by dataset.yaml 'names' ({num_classes} classes)"
                    )
                seen.add(cls_id)
                n_boxes += 1
    return n_images, n_boxes, seen


def validate_dataset(data_yaml: Path) -> DatasetCheck:
    """Verify dataset YAML, non-empty train/val image dirs, and label class IDs."""
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found: {data_yaml}\n"
            "Run `aero-track prepare-data ...` to build data/processed/<dataset>/dataset.yaml."
        )
    with data_yaml.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"{data_yaml}: expected a YAML mapping")
    if "names" not in raw:
        raise ValueError(f"{data_yaml}: missing required 'names' field")
    names = _parse_names(raw["names"])
    if not names:
        raise ValueError(f"{data_yaml}: 'names' cannot be empty")
    if "nc" in raw and int(raw["nc"]) != len(names):
        raise ValueError(f"{data_yaml}: nc={raw['nc']} does not match len(names)={len(names)}")

    base = data_yaml.parent
    if raw.get("path"):
        p = Path(str(raw["path"]))
        base = p if p.is_absolute() else (data_yaml.parent / p)

    train_dirs = _resolve_split_dirs(base, raw.get("train"), "train")
    val_dirs = _resolve_split_dirs(base, raw.get("val"), "val")
    n_train, train_boxes, train_seen = _scan_split(train_dirs, len(names), "train")
    n_val, val_boxes, val_seen = _scan_split(val_dirs, len(names), "val")
    if train_boxes == 0:
        raise ValueError(
            f"Train split under {train_dirs[0]} contains {n_train} images but 0 labeled boxes."
        )
    return DatasetCheck(
        data_yaml=str(data_yaml),
        num_classes=len(names),
        class_names=names,
        train_images=n_train,
        val_images=n_val,
        train_boxes=train_boxes,
        val_boxes=val_boxes,
        classes_seen=sorted(train_seen | val_seen),
    )


_CUDA_INSTALL_HINT = (
    "Install CUDA-enabled PyTorch + Ultralytics in .venv:\n"
    "  .\\.venv\\Scripts\\python.exe -m pip install --force-reinstall torch torchvision "
    "--index-url https://download.pytorch.org/whl/cu124\n"
    '  .\\.venv\\Scripts\\python.exe -m pip install -e ".[train]"\n'
    "Or pass `--device cpu` explicitly if you intend to train on CPU."
)


def check_cuda_environment(device: str) -> DeviceInfo:
    """Inspect PyTorch/CUDA/Ultralytics availability; fail fast if GPU requested without CUDA."""
    wants_cpu = device.strip().lower() == "cpu"
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            f"PyTorch is not installed in the active environment (requested device={device!r}).\n"
            + _CUDA_INSTALL_HINT
        ) from exc

    try:
        import ultralytics

        ultra_ver: str | None = getattr(ultralytics, "__version__", "unknown")
    except ImportError:
        ultra_ver = None

    cuda_ok = bool(torch.cuda.is_available())
    if not cuda_ok and not wants_cpu:
        raise RuntimeError(
            f"CUDA is not available (torch={torch.__version__}, requested device={device!r}).\n"
            + _CUDA_INSTALL_HINT
        )
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        return DeviceInfo(
            requested=device,
            torch_version=str(torch.__version__),
            ultralytics_version=ultra_ver,
            cuda_available=True,
            cuda_version=str(torch.version.cuda),
            gpu_count=int(torch.cuda.device_count()),
            gpu_name=str(torch.cuda.get_device_name(0)),
            vram_gb=round(props.total_memory / (1024**3), 2),
        )
    return DeviceInfo(
        requested=device,
        torch_version=str(torch.__version__),
        ultralytics_version=ultra_ver,
        cuda_available=False,
    )


def preflight_check(cfg: TrainConfig, console: Console | None = None) -> PreflightReport:
    """Validate dataset integrity and PyTorch/CUDA readiness before starting training."""
    ds = validate_dataset(cfg.data_yaml)
    dev = check_cuda_environment(cfg.device)
    report = PreflightReport(dataset=ds, device=dev)
    if console is not None:
        _print_preflight(report, cfg, console)
    return report


def _print_preflight(report: PreflightReport, cfg: TrainConfig, console: Console) -> None:
    ds, dev = report.dataset, report.device
    table = Table(title=f"Pre-flight check ({cfg.mode} | {cfg.exp_name})")
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_row("Dataset YAML", ds.data_yaml)
    table.add_row("Train split", f"{ds.train_images} images, {ds.train_boxes} boxes")
    table.add_row("Val split", f"{ds.val_images} images, {ds.val_boxes} boxes")
    table.add_row("Classes", f"{ds.num_classes} declared, {len(ds.classes_seen)} seen in labels")
    if dev.cuda_available:
        gpu_desc = f"{dev.gpu_name} ({dev.vram_gb:.2f} GB VRAM, CUDA {dev.cuda_version})"
    else:
        gpu_desc = f"CPU mode (torch {dev.torch_version})"
    table.add_row("Device", gpu_desc)
    table.add_row("Ultralytics", dev.ultralytics_version or "NOT INSTALLED")
    aug_desc = (
        f"Custom aerial Albumentations (p_scale={cfg.aug_p_scale})"
        if cfg.mode == "tuned"
        else "Ultralytics defaults (custom aerial Albumentations disabled)"
    )
    table.add_row("Augmentations", aug_desc)
    console.print(table)


# --------------------------------------------------------------------------- Albumentations hook
def _sanitize_yolo_boxes(
    boxes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Clamp YOLO (cx, cy, w, h) boxes strictly inside [0, 1] so Albumentations never rejects
    float-rounded coordinates coming from Ultralytics mosaic/perspective transforms."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(b) == 0:
        return b, np.zeros(0, dtype=bool)
    x1 = np.clip(b[:, 0] - b[:, 2] / 2.0, 0.0, 1.0)
    y1 = np.clip(b[:, 1] - b[:, 3] / 2.0, 0.0, 1.0)
    x2 = np.clip(b[:, 0] + b[:, 2] / 2.0, 0.0, 1.0)
    y2 = np.clip(b[:, 1] + b[:, 3] / 2.0, 0.0, 1.0)
    w = x2 - x1
    h = y2 - y1
    valid = (w > 1e-6) & (h > 1e-6)
    out = np.stack([(x1 + x2) / 2.0, (y1 + y2) / 2.0, w, h], axis=1)
    return out[valid], valid


class AerialAlbumentationsTransform:
    """Top-level, Windows-picklable Ultralytics transform running ``training/augmentations.py``.

    Lazily instantiates ``build_train_transform`` per worker process so ``multiprocessing``
    with Windows ``spawn`` never tries to pickle Albumentations internals.
    """

    def __init__(self, p_scale: float = 1.0, seed: int | None = None) -> None:
        self.p_scale = p_scale
        self.seed = seed
        self._tf: A.Compose | None = None
        self.calls = 0

    def __getstate__(self) -> dict[str, Any]:
        return {"p_scale": self.p_scale, "seed": self.seed}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.p_scale = float(state["p_scale"])
        self.seed = state["seed"]
        self._tf = None
        self.calls = 0

    @property
    def transform(self) -> A.Compose:
        if self._tf is None:
            self._tf = build_train_transform(seed=self.seed, p_scale=self.p_scale)
        return self._tf

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        img = np.asarray(labels["img"], dtype=np.uint8)
        h, w = img.shape[:2]
        cls = np.asarray(labels["cls"])
        cls_2d = cls.ndim == 2
        cls_dtype = cls.dtype
        cls_flat = cls.reshape(-1)

        instances = labels.get("instances")
        if instances is not None:
            orig_fmt = str(instances._bboxes.format)
            orig_norm = bool(instances.normalized)
            if len(instances.bboxes):
                instances.convert_bbox(format="xywh")
                if not instances.normalized:
                    instances.normalize(w, h)
                clean_boxes, keep = _sanitize_yolo_boxes(instances.bboxes)
                cls_flat = cls_flat[keep]
            else:
                clean_boxes = np.zeros((0, 4), dtype=np.float64)
            new_img, new_boxes, new_cls = augment(self.transform, img, clean_boxes, cls_flat)
            new_h, new_w = new_img.shape[:2]
            labels["img"] = new_img
            labels["cls"] = (
                new_cls.reshape(-1, 1).astype(cls_dtype) if cls_2d else new_cls.astype(cls_dtype)
            )
            instances.update(bboxes=new_boxes.astype(np.float32))
            instances.normalized = True
            instances._bboxes.format = "xywh"
            if len(new_boxes):
                instances.convert_bbox(format=orig_fmt)
                if not orig_norm:
                    instances.denormalize(new_w, new_h)
            elif not orig_norm:
                instances.normalized = False
                instances._bboxes.format = orig_fmt
        else:
            raw_boxes = np.asarray(labels.get("bboxes", np.zeros((0, 4))), dtype=np.float64)
            clean_boxes, keep = _sanitize_yolo_boxes(raw_boxes)
            new_img, new_boxes, new_cls = augment(
                self.transform, img, clean_boxes, cls_flat[keep] if len(keep) else cls_flat
            )
            labels["img"] = new_img
            labels["bboxes"] = new_boxes.astype(np.float32)
            labels["cls"] = (
                new_cls.reshape(-1, 1).astype(cls_dtype) if cls_2d else new_cls.astype(cls_dtype)
            )
        self.calls += 1
        return labels


def inject_aerial_transforms(compose: Any, aerial_tf: AerialAlbumentationsTransform) -> bool:
    """Replace Ultralytics's built-in ``Albumentations`` step with ``aerial_tf`` in-place.

    Walks nested ``Compose`` objects recursively. If no ``Albumentations`` step is found,
    inserts ``aerial_tf`` right before ``Format`` (or appends it at the end).
    """
    replaced = False
    transforms = getattr(compose, "transforms", None)
    if not isinstance(transforms, list):
        raise TypeError("Expected a Compose-like object with a '.transforms' list")

    def _replace(items: list[Any]) -> bool:
        hit = False
        for i, step in enumerate(items):
            if type(step).__name__ == "Albumentations":
                items[i] = aerial_tf
                hit = True
            elif isinstance(getattr(step, "transforms", None), list) and _replace(step.transforms):
                hit = True
        return hit

    replaced = _replace(transforms)
    if not replaced:
        fmt_idx = next(
            (i for i, step in enumerate(transforms) if type(step).__name__ == "Format"),
            len(transforms),
        )
        transforms.insert(fmt_idx, aerial_tf)
    return True


def build_ultralytics_overrides(cfg: TrainConfig) -> dict[str, Any]:
    """Construct the Ultralytics ``DetectionTrainer`` overrides dict from ``TrainConfig``."""
    overrides: dict[str, Any] = {
        "model": cfg.model,
        "data": str(cfg.data_yaml),
        "imgsz": cfg.imgsz,
        "epochs": cfg.epochs,
        "batch": cfg.batch,
        "workers": cfg.workers,
        "device": cfg.device,
        "seed": cfg.seed,
        "patience": cfg.patience,
        "project": str(cfg.project),
        "name": cfg.exp_name,
        "exist_ok": False,
        **cfg.extra_args,
    }
    return overrides


def _build_tuned_trainer(cfg: TrainConfig) -> Any:
    """Create a ``DetectionTrainer`` subclass that wires ``training/augmentations.py`` on train."""
    from ultralytics.models.yolo.detect import DetectionTrainer

    aug_p_scale = cfg.aug_p_scale
    aug_seed = cfg.seed

    class AerialDetectionTrainer(DetectionTrainer):  # type: ignore[misc]
        def build_dataset(
            self, img_path: str, mode: str = "train", batch: int | None = None
        ) -> Any:
            dataset = super().build_dataset(img_path, mode=mode, batch=batch)
            if mode == "train":
                aerial_tf = AerialAlbumentationsTransform(p_scale=aug_p_scale, seed=aug_seed)
                inject_aerial_transforms(dataset.transforms, aerial_tf)
                log.info(
                    "Injected AerialAlbumentationsTransform (p_scale=%.2f) into train dataset",
                    aug_p_scale,
                )
            return dataset

    return AerialDetectionTrainer(overrides=build_ultralytics_overrides(cfg))


# --------------------------------------------------------------------------- artifacts & runner
def _git_commit() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=3,
        )
        return res.stdout.strip() or None
    except Exception:
        return None


def save_training_artifacts(
    cfg: TrainConfig,
    report: PreflightReport,
    save_dir: Path,
    best_pt: Path | None,
    metrics: dict[str, Any],
) -> tuple[Path | None, Path]:
    """Copy ``best.pt`` to ``weights/<exp_name>_best.pt`` and write ``run_summary.json``."""
    copied_best: Path | None = None
    if best_pt is not None and best_pt.is_file():
        cfg.weights_dir.mkdir(parents=True, exist_ok=True)
        copied_best = cfg.weights_dir / f"{cfg.exp_name}_best.pt"
        shutil.copy2(best_pt, copied_best)

    summary = {
        "exp_name": cfg.exp_name,
        "mode": cfg.mode,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(),
        "config": json.loads(cfg.model_dump_json()),
        "device_info": asdict(report.device),
        "dataset": asdict(report.dataset),
        "save_dir": str(save_dir),
        "best_weights": str(copied_best) if copied_best else None,
        "metrics": {
            k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in metrics.items()
        },
    }
    save_dir.mkdir(parents=True, exist_ok=True)
    summary_path = save_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return copied_best, summary_path


def run_training(
    cfg: TrainConfig, *, check_only: bool = False, console: Console | None = None
) -> dict[str, Any]:
    """Execute pre-flight checks and (unless ``check_only``) launch baseline or tuned training."""
    out_console = console or Console()
    report = preflight_check(cfg, console=out_console)
    if check_only:
        return {"check_only": True, "preflight": report.to_dict()}

    try:
        from ultralytics.models.yolo.detect import DetectionTrainer
    except ImportError as exc:
        raise RuntimeError(
            'Ultralytics is required for training: pip install -e ".[train]"'
        ) from exc

    if cfg.mode == "tuned":
        trainer = _build_tuned_trainer(cfg)
    else:
        trainer = DetectionTrainer(overrides=build_ultralytics_overrides(cfg))

    trainer.train()

    save_dir = Path(getattr(trainer, "save_dir", cfg.project / cfg.exp_name))
    best_attr = getattr(trainer, "best", None)
    best_pt = Path(best_attr) if best_attr else (save_dir / "weights" / "best.pt")
    raw_metrics = getattr(trainer, "metrics", None) or {}
    copied_best, summary_path = save_training_artifacts(
        cfg, report, save_dir, best_pt if best_pt.is_file() else None, dict(raw_metrics)
    )
    out_console.print(f"[green]Best weights:[/green] {copied_best}")
    out_console.print(f"[green]Run summary:[/green]  {summary_path}")
    return {
        "check_only": False,
        "exp_name": cfg.exp_name,
        "mode": cfg.mode,
        "best_weights": str(copied_best) if copied_best else None,
        "summary_path": str(summary_path),
    }


if __name__ == "__main__":  # Windows-safe multiprocessing guard
    import typer

    def _main(
        config: Path = Path("configs/train.yaml"),
        check_only: bool = False,
    ) -> None:
        run_training(load_train_config(config), check_only=check_only)

    typer.run(_main)
