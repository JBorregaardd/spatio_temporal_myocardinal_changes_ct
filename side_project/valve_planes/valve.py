"""Train and test the valve open/closed classifier with GloViTa, from this repo.

Settings live in ``valve_config.yaml`` next to this file; the paths in the repo-root ``.env``:

    VALVE_DATA_DIR    data folder holding crops/<valve>/ and blinded_key.csv
    GLOVITA_DIR       clone of MIC-DKFZ/image_classification with its own .venv and pretrained checkpoints
    VALVE_PLANES_DIR  optional: folder with the labelling PNGs of valve_planes.py (default <VALVE_DATA_DIR>/valve_planes)

GloViTa is run with the Python of its own ``.venv`` directly, not through ``uv run``, so its CUDA build of torch is
never re-synced away and an active conda environment does not matter. Examples:

    uv run side_project/valve_planes/valve.py check
    uv run side_project/valve_planes/valve.py smoke mitral
    uv run side_project/valve_planes/valve.py train mitral --lr 1e-5 --note "lower lr"
    uv run side_project/valve_planes/valve.py train mitral --label-smoothing 0.1 --layer-decay 0.75 --undecay-norm
    uv run side_project/valve_planes/valve.py logs mitral
    uv run side_project/valve_planes/valve.py runs
    uv run side_project/valve_planes/valve.py test mitral          # ensemble of the fold models on the test set
    uv run side_project/valve_planes/valve.py errors mitral
    uv run side_project/valve_planes/valve.py plots mitral
    uv run side_project/valve_planes/valve.py review mitral        # scans where the model and labels.csv disagree
    uv run side_project/valve_planes/valve.py oof mitral           # loss and errors per phase, out of fold
    uv run side_project/valve_planes/valve.py attention mitral     # where the fold models look (after oof)
    uv run side_project/valve_planes/valve.py classify --images <ct folder> --segmentations <seg folder> \
        --run CGPS10_ED                         # both valves of a new dataset; IMAGE_FOLDER etc. from .env by default
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import re
import shlex
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import typer
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
CONFIG_PATH = HERE / "valve_config.yaml"
RESULTS_DIR = HERE / "results"
LABEL_NAMES = {0: "closed", 1: "open"}
SPLITS = ("train", "val", "test")
SCANS_PER_WORKER = 25
INFER_ENTRY = "import sys; from glovita.cli.infer import main; sys.exit(main())"
INFER_BATCH_SIZE = 8
CFA_PHASE_PREFIX = "CFA_"
TORCH_CHECK = (
    "import json, torch; print(json.dumps({'version': torch.__version__, 'cuda': torch.cuda.is_available(), "
    "'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))"
)

console = Console()
app = typer.Typer(
    help="Train and test the valve open/closed classifier with GloViTa.", no_args_is_help=True, add_completion=False
)


class Valve(str, Enum):
    """Valves with an exported crop dataset."""

    mitral = "mitral"
    aortic = "aortic"


class Encoder(str, Enum):
    """Pretrained nnFoundation encoders (keys of ``encoders`` in ``valve_config.yaml``)."""

    vit = "vit"
    cnn = "cnn"


@dataclass(frozen=True)
class Paths:
    """Locations of the data and the GloViTa clone."""

    data_dir: Path
    glovita_dir: Path
    planes_dir: Path
    results_dir: Path = RESULTS_DIR

    def classify_results(self, run: str) -> Path:
        """Return the folder of the tables and plots of a classify run.

        Args:
            run: Name of the classify run.

        Returns:
            Path of ``<results_dir>/classify/<run>``.
        """
        return self.results_dir / "classify" / run

    def crops(self, valve: str) -> Path:
        """Return the GloViTa dataset folder of one valve.

        Args:
            valve: Valve name.

        Returns:
            Path of ``<data_dir>/crops/<valve>``.
        """
        return self.data_dir / "crops" / valve

    @property
    def python(self) -> Path:
        """Python executable of GloViTa's ``.venv``."""
        if os.name == "nt":
            return self.glovita_dir / ".venv" / "Scripts" / "python.exe"
        return self.glovita_dir / ".venv" / "bin" / "python"

    @property
    def experiments_dir(self) -> Path:
        """Folder GloViTa writes its runs to."""
        return self.glovita_dir / "experiments"

    @property
    def logs_dir(self) -> Path:
        """Folder the logs of background training runs are written to."""
        return self.glovita_dir / "valve_logs"


@dataclass(frozen=True)
class Run:
    """One GloViTa training run (one fold folder holding ``resolved_config.json``)."""

    path: Path
    valve: str
    resolved: dict[str, Any]

    @property
    def name(self) -> str:
        """Run folder name, starting with the start time (``YYYYmmdd_HHMMSS``)."""
        return self.path.parent.name

    @property
    def short_name(self) -> str:
        """Start time and unique id of the run, e.g. ``20261104_124730_04f53122``."""
        return short_run_name(self.name)

    @property
    def group_dir(self) -> Path:
        """Run folder holding the fold folders, as expected by ``glovita_infer --exp_dir``."""
        return self.path.parent

    @property
    def trained(self) -> bool:
        """Whether the fold has a best checkpoint."""
        return (self.path / "checkpoints" / "best.pt").exists()


@dataclass(frozen=True)
class Experiment:
    """One GloViTa run folder with its fold runs: ``cv_folds`` folds with cross-validation, otherwise one."""

    path: Path
    valve: str
    folds: tuple[Run, ...]

    @property
    def name(self) -> str:
        """Run folder name, starting with the start time (``YYYYmmdd_HHMMSS``)."""
        return self.path.name

    @property
    def short_name(self) -> str:
        """Start time and unique id of the run, e.g. ``20261104_124730_04f53122``."""
        return short_run_name(self.name)

    @property
    def resolved(self) -> dict[str, Any]:
        """Resolved GloViTa config of the first fold (the settings are the same for all folds)."""
        return self.folds[0].resolved

    @property
    def n_folds(self) -> int:
        """Number of folds the run trains (``training.cv_folds``)."""
        return int(self.resolved.get("training", {}).get("cv_folds") or 1)

    @property
    def trained_folds(self) -> list[Run]:
        """Folds with a best checkpoint."""
        return [run for run in self.folds if run.trained]

    def output(self, filename: str) -> Path:
        """Return where a test output of the run lives, in the run folder.

        Runs tested before cross-validation was added keep their outputs in the fold folder; those are found too.

        Args:
            filename: File name, e.g. ``test_metrics.json``.

        Returns:
            The path, which may not exist yet.
        """
        path = self.path / filename
        legacy = self.folds[0].path / filename
        return legacy if not path.exists() and len(self.folds) == 1 and legacy.exists() else path


def short_run_name(name: str) -> str:
    """Shorten a GloViTa run folder name to its start time and unique id.

    Args:
        name: Run folder name, e.g. ``20261104_124730_nnfoundationencoder_..._04f53122``.

    Returns:
        E.g. ``20261104_124730_04f53122``; short names are returned unchanged.
    """
    return f"{name[:15]}_{name[-8:]}" if len(name) > 24 else name


def load_paths() -> Paths:
    """Read ``VALVE_DATA_DIR`` and ``GLOVITA_DIR`` from the repo-root ``.env`` or the environment.

    Returns:
        The data and GloViTa locations.

    Raises:
        typer.Exit: If a variable is missing.
    """
    load_dotenv(REPO_ROOT / ".env")
    values = {name: os.environ.get(name) for name in ("VALVE_DATA_DIR", "GLOVITA_DIR")}
    missing = [name for name, value in values.items() if not value]
    if missing:
        console.print(f"[red]Set {', '.join(missing)} in {REPO_ROOT / '.env'} (see .env.example).[/red]")
        raise typer.Exit(1)
    data_dir = Path(values["VALVE_DATA_DIR"]).expanduser()
    planes_dir = os.environ.get("VALVE_PLANES_DIR")
    results_dir = os.environ.get("VALVE_RESULTS_DIR")
    return Paths(
        data_dir=data_dir,
        glovita_dir=Path(values["GLOVITA_DIR"]).expanduser(),
        planes_dir=Path(planes_dir).expanduser() if planes_dir else data_dir / "valve_planes",
        results_dir=Path(results_dir).expanduser() if results_dir else RESULTS_DIR,
    )


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Read ``valve_config.yaml``.

    Args:
        path: Config file.

    Returns:
        The parsed config.
    """
    with open(path) as file:
        return yaml.safe_load(file)


def train_settings(config: dict[str, Any], smoke: bool, overrides: dict[str, Any]) -> dict[str, Any]:
    """Merge the train settings, the smoke-test overrides and the command line overrides.

    Args:
        config: Parsed ``valve_config.yaml``.
        smoke: Apply the ``smoke`` section on top of ``train``.
        overrides: Command line values; ``None`` values are ignored.

    Returns:
        The settings of this run.
    """
    settings = dict(config["train"])
    if smoke:
        settings.update(config.get("smoke", {}))
    settings.update({key: value for key, value in overrides.items() if value is not None})
    return settings


def build_train_args(config: dict[str, Any], settings: dict[str, Any], crops_dir: Path) -> list[str]:
    """Build the ``train_glovita.py`` arguments of one run.

    Args:
        config: Parsed ``valve_config.yaml``.
        settings: Merged settings from ``train_settings``.
        crops_dir: GloViTa dataset folder of the valve.

    Returns:
        The arguments, starting with ``--mirror_axes``.
    """
    args = ["--mirror_axes", *map(str, config["mirror_axes"])]
    if settings.get("layer_decay"):
        args += ["--layer_decay", str(float(settings["layer_decay"]))]
    if settings.get("freeze_blocks"):
        args += ["--freeze_blocks", str(int(settings["freeze_blocks"]))]
    args += ["--task.metrics", *config["metrics"]]
    if settings.get("label_smoothing"):
        args += ["--task.label_smoothing", str(float(settings["label_smoothing"]))]
    if settings.get("undecay_norm"):
        args += ["--optimizer.undecay_norm"]
    args += [
        "--optimizer.name", "AdamW",
        "--optimizer.lr", str(float(settings["lr"])),
        "--optimizer.weight_decay", str(float(settings["weight_decay"])),
        "--optimizer.warmup_epochs", str(settings["warmup_epochs"]),
        "--training.epochs", str(settings["epochs"]),
        "--training.precision", str(settings["precision"]),
        "--training.seed", str(settings["seed"]),
        "--training.cv_folds", str(settings.get("cv_folds") or 1),
        "--training.best_checkpoint_metric", str(settings["best_checkpoint_metric"]),
    ]  # fmt: skip
    for key in ("train_steps_per_epoch", "val_steps_per_epoch"):
        if settings.get(key):
            args += [f"--training.{key}", str(settings[key])]
    args += ["--dataloading.batch_size", str(settings["batch_size"])]
    args += ["--dataloading.num_workers", str(settings["num_workers"])]
    if settings.get("note"):
        args += ["--add_log.note", str(settings["note"])]
    args += ["data:generic3d_dataset_config", "--data.data_root_dir", str(crops_dir)]
    args += ["model.encoder:nnfoundation_encoder_config"]
    args += ["--model.encoder.checkpoint_path", config["encoders"][settings["encoder"]]]
    args += ["--model.encoder.input_channels", "1", "--model.encoder.input_shape", *map(str, config["input_shape"])]
    if settings.get("drop_path") is not None:
        args += ["--model.encoder.drop_path_rate", str(float(settings["drop_path"]))]
    args += ["model.head:classification_head_config"]
    args += ["--model.head.dropout", str(float(settings.get("head_dropout") or 0.0)), "logger:no_logger_config"]
    if settings.get("linear_probe"):
        args += ["peft:linear_probing_config"]
    return args


def vit_only_settings(settings: dict[str, Any]) -> list[str]:
    """Return the ViT-only settings that are set although the encoder is not the ViT.

    Args:
        settings: Merged settings from ``train_settings``.

    Returns:
        Names among ``drop_path``, ``layer_decay`` and ``freeze_blocks``; empty for the ViT.
    """
    if settings["encoder"] == Encoder.vit.value:
        return []
    return [name for name in ("drop_path", "layer_decay", "freeze_blocks") if settings.get(name)]


def valve_of(data_root_dir: str) -> str:
    """Return the valve of a run from its dataset folder, written on Linux or Windows.

    Args:
        data_root_dir: ``data.data_root_dir`` of the run.

    Returns:
        The last path component, e.g. ``mitral``.
    """
    return re.split(r"[\\/]", data_root_dir.rstrip("\\/"))[-1]


def find_runs(experiments_dir: Path, valve: Optional[str] = None) -> list[Run]:
    """Find all GloViTa runs, oldest first.

    Args:
        experiments_dir: GloViTa experiments folder.
        valve: Only return runs of this valve.

    Returns:
        The runs, sorted by start time.
    """
    runs = []
    for config_path in experiments_dir.rglob("resolved_config.json"):
        resolved = json.loads(config_path.read_text())
        run_valve = valve_of(str(resolved.get("data", {}).get("data_root_dir", "")))
        if valve is None or run_valve == valve:
            runs.append(Run(path=config_path.parent, valve=run_valve, resolved=resolved))
    return sorted(runs, key=lambda run: (run.name, run.path.name))


def find_experiments(experiments_dir: Path, valve: Optional[str] = None) -> list[Experiment]:
    """Group the runs of ``find_runs`` by run folder, oldest first.

    Args:
        experiments_dir: GloViTa experiments folder.
        valve: Only return runs of this valve.

    Returns:
        One experiment per run folder, its folds in fold order.
    """
    grouped: dict[Path, list[Run]] = {}
    for run in find_runs(experiments_dir, valve):
        grouped.setdefault(run.group_dir, []).append(run)
    return [Experiment(path=path, valve=folds[0].valve, folds=tuple(folds)) for path, folds in grouped.items()]


def select_experiment(paths: Paths, valve: str, name: Optional[str]) -> Experiment:
    """Return the run called ``name`` (or the latest run of the valve) with at least one trained fold.

    Args:
        paths: Data and GloViTa locations.
        valve: Valve name.
        name: Run folder name or a unique part of it; ``None`` for the latest run.

    Returns:
        The selected run.

    Raises:
        typer.Exit: If no run matches.
    """
    experiments = [
        experiment for experiment in find_experiments(paths.experiments_dir, valve) if experiment.trained_folds
    ]
    if name is not None:
        experiments = [experiment for experiment in experiments if name in experiment.name]
    if not experiments:
        console.print(f"[red]No {valve} run with a best checkpoint{f' matching {name!r}' if name else ''}.[/red]")
        raise typer.Exit(1)
    return experiments[-1]


def read_json(path: Path) -> Optional[dict[str, Any]]:
    """Read a JSON file if it exists.

    Args:
        path: JSON file.

    Returns:
        The content, or ``None`` if the file does not exist.
    """
    return json.loads(path.read_text()) if path.exists() else None


def regularisation_summary(resolved: dict[str, Any]) -> str:
    """Summarise the settings against overfitting of a run from its resolved GloViTa config.

    Args:
        resolved: ``resolved_config.json`` of a fold.

    Returns:
        E.g. ``wd 0.05, undecay norm, head dropout 0.1, ls 0.1, drop path 0.3, layer decay 0.75, freeze 12``; settings
        that are off are left out.
    """
    optimizer, task = resolved.get("optimizer", {}), resolved.get("task", {})
    model, add_log = resolved.get("model", {}), resolved.get("add_log") or {}
    parts = [f"wd {optimizer['weight_decay']:g}"] if optimizer.get("weight_decay") is not None else []
    if optimizer.get("undecay_norm"):
        parts.append("undecay norm")
    if model.get("head", {}).get("dropout"):
        parts.append(f"head dropout {model['head']['dropout']:g}")
    if task.get("label_smoothing"):
        parts.append(f"ls {task['label_smoothing']:g}")
    if model.get("encoder", {}).get("drop_path_rate") is not None:
        parts.append(f"drop path {model['encoder']['drop_path_rate']:g}")
    if add_log.get("layer_decay"):
        parts.append(f"layer decay {add_log['layer_decay']:g}")
    if add_log.get("freeze_blocks"):
        parts.append(f"freeze {add_log['freeze_blocks']}")
    return ", ".join(parts)


def summarize_run(run: Run) -> dict[str, Any]:
    """Collect the settings and validation results of one fold run.

    Args:
        run: The fold run.

    Returns:
        Dict with the run name, settings, progress and validation metrics of the fold.
    """
    resolved = run.resolved
    checkpoint = str(resolved.get("model", {}).get("encoder", {}).get("checkpoint_path", ""))
    encoder = "vit" if "ViT" in checkpoint else "cnn" if "CNN" in checkpoint else checkpoint
    history = read_json(run.path / "metrics.json") or {"val": []}
    best_metric = resolved.get("training", {}).get("best_checkpoint_metric") or "val_AUROC"
    val_rows = [row for row in history.get("val", []) if best_metric in row]
    best = max(val_rows, key=lambda row: row[best_metric], default=None)
    final = read_json(run.path / "final_val_metrics.json")
    return {
        "run": run.short_name,
        "valve": run.valve,
        "encoder": encoder,
        "peft": resolved.get("peft", {}).get("method", ""),
        "lr": resolved.get("optimizer", {}).get("lr"),
        "settings": regularisation_summary(resolved),
        "epochs": f"{len(history.get('val', []))}/{resolved.get('training', {}).get('epochs', '?')}",
        "status": "done" if final else "running or stopped",
        "best_metric": best_metric.removeprefix("val_"),
        "best_val": best[best_metric] if best else None,
        "best_epoch": best["epoch"] if best else None,
        "final_val": final,
        "note": (resolved.get("add_log") or {}).get("note", ""),
    }


def mean_and_spread(values: list[float]) -> tuple[Optional[float], Optional[float]]:
    """Return the mean and sample standard deviation of the values (0 for one value, ``None`` for none)."""
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def run_results_dir(results_dir: Path, experiment: Experiment) -> Path:
    """Return the folder of the tables and plots of a trained run, outside the GloViTa run folder.

    Args:
        results_dir: Results folder of the side project.
        experiment: The run.

    Returns:
        Path of ``<results_dir>/runs/<valve>/<run folder name>``.
    """
    return results_dir / "runs" / experiment.valve / experiment.name


def run_result(results_dir: Path, experiment: Experiment, filename: str) -> Path:
    """Return where a table of a run lives: in the results folder, else where older versions wrote it.

    Args:
        results_dir: Results folder of the side project.
        experiment: The run.
        filename: File name, e.g. ``test_metrics.json``.

    Returns:
        The existing file in the results folder or the GloViTa run folder, else the results folder path.
    """
    path = run_results_dir(results_dir, experiment) / filename
    legacy = experiment.output(filename)
    return legacy if not path.exists() and legacy.exists() else path


def summarize_experiment(experiment: Experiment, results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Collect the settings and results of a run over its folds for the ``runs`` table.

    The validation metrics are averaged over the folds that finished; each fold is scored on its own validation
    patients with its best checkpoint, so together they are the cross-validation estimate.

    Args:
        experiment: The run.
        results_dir: Results folder of the side project, holding the test metrics.

    Returns:
        Dict with the run name, settings, progress, the per-fold best validation values with their mean and spread,
        the mean final validation F1 and balanced accuracy, and the test metrics.
    """
    folds = [summarize_run(run) for run in experiment.folds]
    first = folds[0]
    best_values = [fold["best_val"] for fold in folds if fold["best_val"] is not None]
    finals = [fold["final_val"] for fold in folds if fold["final_val"]]
    best_mean, best_spread = mean_and_spread(best_values)
    return {
        "run": experiment.short_name,
        "valve": experiment.valve,
        "encoder": first["encoder"],
        "peft": first["peft"],
        "lr": first["lr"],
        "settings": first["settings"],
        "n_folds": experiment.n_folds,
        "folds_done": len(finals),
        "epochs": folds[-1]["epochs"],
        "status": "done" if len(finals) >= experiment.n_folds else "running or stopped",
        "best_metric": first["best_metric"],
        "best_vals": best_values,
        "best_epochs": [fold["best_epoch"] for fold in folds],
        "best_val_mean": best_mean,
        "best_val_spread": best_spread,
        "final_val_f1": mean_and_spread([final["final_val_F1"] for final in finals if "final_val_F1" in final])[0],
        "final_val_balanced_accuracy": mean_and_spread(
            [final["final_val_Balanced_Accuracy"] for final in finals if "final_val_Balanced_Accuracy" in final]
        )[0],
        "test": read_json(run_result(results_dir, experiment, "test_metrics.json")),
        "note": first["note"],
    }


def compute_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute the test metrics from per-scan predictions.

    Args:
        rows: Rows with integer ``label`` and ``pred`` and float ``p_open``.

    Returns:
        Number of scans, accuracy, balanced accuracy, macro F1, AUROC (``None`` with only one class) and the
        confusion matrix as ``{"true closed": {"pred closed": n, ...}, ...}``.
    """
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

    labels = [row["label"] for row in rows]
    preds = [row["pred"] for row in rows]
    counts = Counter(zip(labels, preds))
    return {
        "n": len(rows),
        "accuracy": accuracy_score(labels, preds),
        "balanced_accuracy": balanced_accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "auroc": roc_auc_score(labels, [row["p_open"] for row in rows]) if len(set(labels)) == 2 else None,
        "confusion": {
            f"true {LABEL_NAMES[true]}": {f"pred {LABEL_NAMES[pred]}": counts[(true, pred)] for pred in LABEL_NAMES}
            for true in LABEL_NAMES
        },
    }


def read_predictions(path: Path) -> list[dict[str, Any]]:
    """Read the CSV written by ``predictions_to_csv.py``.

    Args:
        path: Predictions CSV.

    Returns:
        Rows with ``case_id``, integer ``label`` and ``pred`` and float ``p_open``.
    """
    with open(path, newline="") as file:
        return [
            {
                "case_id": row["case_id"],
                "label": int(row["label"]),
                "pred": int(row["pred"]),
                "p_open": float(row["p_open"]),
            }
            for row in csv.DictReader(file)
        ]


def read_splits(crops_dir: Path) -> list[dict[str, list[str]]]:
    """Read the folds of ``splits.json``; a single ``{"train", "val", "test"}`` split is returned as one fold.

    Args:
        crops_dir: GloViTa dataset folder with ``splits.json``.

    Returns:
        One ``{split: [scan ids]}`` dict per fold.
    """
    splits = json.loads((crops_dir / "splits.json").read_text())
    return splits if isinstance(splits, list) else [splits]


def split_counts(crops_dir: Path, fold: int = 0) -> dict[str, Counter]:
    """Count the closed and open scans per split of one fold of a valve dataset.

    Args:
        crops_dir: GloViTa dataset folder with ``labels.json`` and ``splits.json``.
        fold: Fold index.

    Returns:
        ``{split: Counter({label: count})}``.
    """
    labels = json.loads((crops_dir / "labels.json").read_text())
    splits = read_splits(crops_dir)[fold]
    return {split: Counter(labels[case_id] for case_id in splits.get(split, [])) for split in SPLITS}


def format_metric(value: Optional[float]) -> str:
    """Format a metric with three decimals, or ``-`` when missing.

    Args:
        value: Metric value.

    Returns:
        The formatted value.
    """
    return "-" if value is None else f"{value:.3f}"


def print_metrics(title: str, metrics: dict[str, Any]) -> None:
    """Print metrics and the confusion matrix from ``compute_metrics``.

    Args:
        title: Heading.
        metrics: Output of ``compute_metrics``.
    """
    console.print(f"\n[bold]{title}[/bold] ({metrics['n']} scans)")
    for key in ("accuracy", "balanced_accuracy", "f1_macro", "auroc"):
        console.print(f"  {key:<18} {format_metric(metrics[key])}")
    table = Table("", *[f"pred {name}" for name in LABEL_NAMES.values()])
    for true, row in metrics["confusion"].items():
        table.add_row(true, *[str(count) for count in row.values()])
    console.print(table)


def require(path: Path, hint: str) -> None:
    """Stop with a message if a required file or folder is missing.

    Args:
        path: Required path.
        hint: What to do about it.

    Raises:
        typer.Exit: If the path does not exist.
    """
    if not path.exists():
        console.print(f"[red]Missing {path}[/red]\n  {hint}")
        raise typer.Exit(1)


def infer_command(
    paths: Paths,
    experiment_dir: Path,
    pred_path: Path,
    dataset_dir: Path,
    batch_size: int,
    loader_workers: Optional[int] = None,
    progress: bool = False,
    fold: Optional[str] = None,
) -> list[str]:
    """Build the ``glovita_infer`` command that applies the ensemble of the fold models of a run to a dataset.

    GloViTa's inference runs in fp32 with its default batch size of 32 unless told otherwise; a 3D ViT then needs
    more GPU memory for attention than a 32 GB GPU has, so the batch size is always passed. It does not change the
    predictions apart from rounding.

    Args:
        paths: Data and GloViTa locations.
        experiment_dir: Run folder holding the fold folders.
        pred_path: ``.pt`` file the predictions are written to.
        dataset_dir: GloViTa dataset folder whose test split is predicted.
        batch_size: Scans per batch (``dataloading.eval_batch_size``).
        loader_workers: Data loader processes (``dataloading.num_workers``); ``None`` keeps GloViTa's default.
        progress: Run through ``infer_glovita.py``, which prints a progress line after every batch.
        fold: Apply only this fold's model (its folder name, e.g. ``"0"``) instead of the ensemble.

    Returns:
        The command and its arguments.
    """
    entry = [str(HERE / "infer_glovita.py")] if progress else ["-c", INFER_ENTRY]
    command = [
        str(paths.python), *entry,
        "--exp_dir", str(experiment_dir), "--checkpoint", "best", "--metrics", "acc", "f1",
        "--pred_output", str(pred_path), "--dataloading.eval_batch_size", str(batch_size),
    ]  # fmt: skip
    if fold is not None:
        command += ["--fold", fold]
    if loader_workers is not None:
        command += ["--dataloading.num_workers", str(loader_workers)]
    return command + ["data:generic3d_dataset_config", "--data.data_root_dir", str(dataset_dir)]


def launch(command: list[str], cwd: Path, log_path: Optional[Path]) -> int:
    """Run a command in the foreground, or start it in the background with its output in ``log_path``.

    Args:
        command: Command and arguments.
        cwd: Working directory.
        log_path: Log file for a background run; ``None`` runs in the foreground.

    Returns:
        The exit code (foreground) or the process id (background).
    """
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if log_path is None:
        return subprocess.run(command, cwd=cwd, env=env).returncode
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w")
    log_file.write(f"$ cd {cwd}\n$ {shlex.join(command)}\n\n")
    log_file.flush()
    detach: dict[str, Any] = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    process = subprocess.Popen(
        command, cwd=cwd, env=env, stdout=log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **detach
    )
    return process.pid


def start_training(valve: Valve, smoke: bool, foreground: bool, dry_run: bool, overrides: dict[str, Any]) -> None:
    """Build the training command of one run and run it.

    Args:
        valve: Valve to train on.
        smoke: Use the smoke-test settings.
        foreground: Run in this terminal instead of in the background.
        dry_run: Only print the command.
        overrides: Command line overrides of the train settings.

    Raises:
        typer.Exit: If a required file is missing or a foreground run fails.
    """
    paths = load_paths()
    config = load_config()
    settings = train_settings(config, smoke, overrides)
    vit_only = vit_only_settings(settings)
    if vit_only:
        console.print(f"[red]{', '.join(vit_only)} only work(s) with the ViT encoder, not {settings['encoder']}.[/red]")
        raise typer.Exit(1)
    crops_dir = paths.crops(valve.value)
    command = [str(paths.python), str(HERE / "train_glovita.py"), *build_train_args(config, settings, crops_dir)]
    if dry_run:
        console.print(f"cd {paths.glovita_dir}\n{shlex.join(command)}", soft_wrap=True)
        return
    require(paths.python, "Set up GloViTa first (REMOTE_TRAINING.md, step 3).")
    require(crops_dir / "dataset.json", "Export the crops first (REMOTE_TRAINING.md, step 2).")
    require(paths.glovita_dir / config["encoders"][settings["encoder"]], "Download the pretrained weights (step 3).")
    n_folds, n_split_folds = int(settings.get("cv_folds") or 1), len(read_splits(crops_dir))
    if n_folds > n_split_folds:
        console.print(
            f"[red]cv_folds is {n_folds} but {crops_dir / 'splits.json'} has {n_split_folds} fold(s).[/red]\n"
            f"  Export the crops again with `export_crops.py ... --folds {n_folds}` (REMOTE_TRAINING.md, step 2)."
        )
        raise typer.Exit(1)
    if foreground:
        code = launch(command, paths.glovita_dir, None)
        if code:
            raise typer.Exit(code)
        return
    log_path = paths.logs_dir / f"train_{valve.value}_{datetime.now():%Y%m%d_%H%M%S}.log"
    pid = launch(command, paths.glovita_dir, log_path)
    console.print(f"Started {valve.value} training in the background (pid {pid}).\nLog: {log_path}")
    console.print(f"Follow it with:  uv run side_project/valve_planes/valve.py logs {valve.value}")


@app.command()
def train(
    valve: Valve = typer.Argument(..., help="Valve to train on."),
    lr: Optional[float] = typer.Option(None, help="Learning rate."),
    epochs: Optional[int] = typer.Option(None, help="Number of epochs."),
    head_dropout: Optional[float] = typer.Option(
        None, min=0.0, max=0.99, help="Dropout before the classifier in the classification head."
    ),
    weight_decay: Optional[float] = typer.Option(None, min=0.0, help="AdamW weight decay."),
    undecay_norm: Optional[bool] = typer.Option(
        None,
        "--undecay-norm/--decay-norm",
        help="Leave norms, biases, layer scales and the position embedding out of weight decay.",
    ),
    label_smoothing: Optional[float] = typer.Option(
        None, min=0.0, max=0.99, help="Label smoothing, e.g. 0.1 (targets 0.05/0.95); val loss is then not comparable."
    ),
    drop_path: Optional[float] = typer.Option(
        None, min=0.0, max=0.99, help="Stochastic depth rate of the ViT (default: the checkpoint's value)."
    ),
    layer_decay: Optional[float] = typer.Option(
        None, min=0.01, max=1.0, help="Learning rate factor per ViT block towards the input, e.g. 0.75."
    ),
    freeze_blocks: Optional[int] = typer.Option(
        None, min=0, help="Freeze the patch embedding and the first N ViT blocks."
    ),
    folds: Optional[int] = typer.Option(None, min=1, help="Cross-validation folds to train (cv_folds)."),
    batch_size: Optional[int] = typer.Option(None, help="Batch size."),
    encoder: Optional[Encoder] = typer.Option(None, help="Pretrained encoder."),
    linear_probe: Optional[bool] = typer.Option(
        None, "--linear-probe/--full-finetune", help="Train only the head, or all weights."
    ),
    precision: Optional[str] = typer.Option(None, help="bf16, fp16 or no."),
    note: Optional[str] = typer.Option(None, help="Short note saved with the run and shown by `runs`."),
    foreground: bool = typer.Option(False, help="Run in this terminal instead of in the background."),
    dry_run: bool = typer.Option(False, help="Only print the GloViTa command."),
) -> None:
    """Train a classifier for one valve with the settings in valve_config.yaml (in the background by default)."""
    overrides = {
        "lr": lr,
        "epochs": epochs,
        "head_dropout": head_dropout,
        "weight_decay": weight_decay,
        "undecay_norm": undecay_norm,
        "label_smoothing": label_smoothing,
        "drop_path": drop_path,
        "layer_decay": layer_decay,
        "freeze_blocks": freeze_blocks,
        "cv_folds": folds,
        "batch_size": batch_size,
        "encoder": encoder.value if encoder else None,
        "linear_probe": linear_probe,
        "precision": precision,
        "note": note,
    }
    start_training(valve, smoke=False, foreground=foreground, dry_run=dry_run, overrides=overrides)


@app.command()
def smoke(
    valve: Valve = typer.Argument(Valve.mitral, help="Valve to train on."),
    precision: Optional[str] = typer.Option(None, help="bf16, fp16 or no."),
    dry_run: bool = typer.Option(False, help="Only print the GloViTa command."),
) -> None:
    """Run a short training (the `smoke` settings) in this terminal to check that everything works."""
    overrides = {"precision": precision, "note": "smoke test"}
    start_training(valve, smoke=True, foreground=True, dry_run=dry_run, overrides=overrides)


@app.command()
def logs(
    valve: Valve = typer.Argument(..., help="Valve of the training run."),
    lines: int = typer.Option(40, help="Number of earlier lines to show."),
    follow: bool = typer.Option(True, help="Keep printing new lines (stop with Ctrl+C)."),
) -> None:
    """Show the log of the latest background training run of a valve."""
    paths = load_paths()
    log_paths = sorted(paths.logs_dir.glob(f"train_{valve.value}_*.log"))
    if not log_paths:
        console.print(f"[red]No {valve.value} training logs in {paths.logs_dir}.[/red]")
        raise typer.Exit(1)
    log_path = log_paths[-1]
    console.print(f"[dim]{log_path}[/dim]")
    with open(log_path) as file:
        sys.stdout.write("".join(file.readlines()[-lines:]))
        if not follow:
            return
        try:
            while True:
                line = file.readline()
                if line:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                else:
                    time.sleep(1)
        except KeyboardInterrupt:
            pass


@app.command()
def runs(valve: Optional[Valve] = typer.Argument(None, help="Only show runs of this valve.")) -> None:
    """List all training runs with their settings, validation metrics (mean ± SD over the folds) and test metrics."""
    paths = load_paths()
    experiments = find_experiments(paths.experiments_dir, valve.value if valve else None)
    if not experiments:
        console.print(f"No runs in {paths.experiments_dir}.")
        return
    table = Table("run", "valve", "encoder", "peft", "lr", "settings", "folds", "epochs", "best val")
    table.add_column("final val F1 / bal acc")
    table.add_column("test F1 / AUROC")
    table.add_column("note")
    for summary in (summarize_experiment(experiment, paths.results_dir) for experiment in experiments):
        test = summary["test"] or {}
        best = f"{summary['best_metric']} {format_metric(summary['best_val_mean'])}"
        if summary["n_folds"] > 1 and summary["best_val_spread"] is not None:
            best += f" ± {summary['best_val_spread']:.3f}"
        elif summary["best_epochs"][0] is not None:
            best += f" (epoch {summary['best_epochs'][0]})"
        table.add_row(
            summary["run"],
            summary["valve"],
            summary["encoder"],
            summary["peft"],
            f"{summary['lr']:g}" if summary["lr"] is not None else "-",
            summary["settings"],
            f"{summary['folds_done']}/{summary['n_folds']}",
            summary["epochs"],
            best,
            f"{format_metric(summary['final_val_f1'])} / {format_metric(summary['final_val_balanced_accuracy'])}",
            f"{format_metric(test.get('f1_macro'))} / {format_metric(test.get('auroc'))}" if test else "-",
            str(summary["note"]),
        )
    console.print(table)


@app.command()
def test(
    valve: Valve = typer.Argument(..., help="Valve of the run."),
    run: Optional[str] = typer.Option(None, help="Run folder name or a unique part of it; default: the latest run."),
    force: bool = typer.Option(False, help="Evaluate again even if the run was already tested."),
    batch_size: int = typer.Option(INFER_BATCH_SIZE, min=1, help="Scans per batch; lower it if the GPU runs out."),
) -> None:
    """Evaluate a run on the test split, once the settings are final.

    With cross-validation the best checkpoints of all folds are applied and their probabilities averaged.
    """
    paths = load_paths()
    selected = select_experiment(paths, valve.value, run)
    trained = selected.trained_folds
    if len(trained) < selected.n_folds:
        console.print(
            f"[red]Only {len(trained)} of {selected.n_folds} folds of {selected.name} have a best checkpoint.[/red]\n"
            "  Wait until training has finished."
        )
        raise typer.Exit(1)
    metrics_path = run_result(paths.results_dir, selected, "test_metrics.json")
    console.print(f"Run: {selected.name}")
    if len(trained) > 1:
        console.print(f"Ensemble of {len(trained)} fold models (mean of their predicted probabilities)")
    if metrics_path.exists() and not force:
        print_metrics("Test results (already evaluated; --force to run again)", json.loads(metrics_path.read_text()))
        return
    out_dir = run_results_dir(paths.results_dir, selected)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = selected.output("test_predictions.pt")
    csv_path, metrics_path = out_dir / "test_predictions.csv", out_dir / "test_metrics.json"
    infer = infer_command(paths, selected.path, pred_path, paths.crops(valve.value), batch_size)
    if launch(infer, paths.glovita_dir, None):
        raise typer.Exit(1)
    if launch([str(paths.python), str(HERE / "predictions_to_csv.py"), str(pred_path), str(csv_path)], HERE, None):
        raise typer.Exit(1)
    metrics = compute_metrics(read_predictions(csv_path))
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print_metrics("Test results", metrics)
    console.print(f"\nPer-scan predictions: {csv_path}\nMisclassified scans:  valve.py errors {valve.value}")


@app.command()
def errors(
    valve: Valve = typer.Argument(..., help="Valve of the run."),
    run: Optional[str] = typer.Option(None, help="Run folder name or a unique part of it; default: the latest run."),
    show_all: bool = typer.Option(False, "--all", help="List every test scan, not only the misclassified ones."),
    show_phase: bool = typer.Option(
        False, help="Unblind: add patient and phase from blinded_key.csv and the metrics per phase."
    ),
) -> None:
    """List the misclassified test scans of a run, sorted by predicted probability of open."""
    paths = load_paths()
    selected = select_experiment(paths, valve.value, run)
    csv_path = run_result(paths.results_dir, selected, "test_predictions.csv")
    require(csv_path, f"Run `valve.py test {valve.value}` first.")
    rows = sorted(read_predictions(csv_path), key=lambda row: row["p_open"])
    key = load_blinded_key(paths) if show_phase else {}
    columns = ["scan", "true", "pred", "P(open)"] + (["patient", "phase"] if show_phase else [])
    table = Table(*columns, title=f"{valve.value} test, run {selected.short_name}")
    for row in rows:
        wrong = row["label"] != row["pred"]
        if not (wrong or show_all):
            continue
        cells = [row["case_id"], LABEL_NAMES[row["label"]], LABEL_NAMES[row["pred"]], f"{row['p_open']:.3f}"]
        if show_phase:
            info = key.get(row["case_id"], {})
            cells += [info.get("patient_id", "?"), info.get("phase", "?")]
        table.add_row(*cells, style="red" if wrong else None)
    console.print(table)
    console.print(f"{sum(row['label'] != row['pred'] for row in rows)} of {len(rows)} test scans misclassified.")
    if show_phase:
        for phase in sorted({key.get(row["case_id"], {}).get("phase", "?") for row in rows}):
            phase_rows = [row for row in rows if key.get(row["case_id"], {}).get("phase", "?") == phase]
            print_metrics(f"Phase {phase}", compute_metrics(phase_rows))


def load_blinded_key(paths: Paths) -> dict[str, dict[str, str]]:
    """Read ``blinded_key.csv`` (scan id to patient id and phase).

    Args:
        paths: Data and GloViTa locations.

    Returns:
        ``{scan_id: {"scan_id", "patient_id", "phase"}}``.

    Raises:
        typer.Exit: If the key does not exist.
    """
    key_path = paths.data_dir / "blinded_key.csv"
    require(key_path, "The blinded key is needed to show the phase.")
    with open(key_path, newline="") as file:
        return {row["scan_id"]: row for row in csv.DictReader(file)}


def gallery_rows(rows: list[dict[str, Any]], show_all: bool, reference: bool) -> list[tuple[str, dict[str, Any]]]:
    """Choose the test scans for the gallery, sorted by predicted probability of open.

    Args:
        rows: Per-scan predictions from ``read_predictions``.
        show_all: Include every test scan instead of only the misclassified ones.
        reference: Add the most confidently correct closed and open scan for comparison.

    Returns:
        ``(kind, row)`` pairs with kind ``misclassified``, ``correct`` or ``reference``.
    """
    chosen = [
        ("misclassified" if row["label"] != row["pred"] else "correct", row)
        for row in rows
        if show_all or row["label"] != row["pred"]
    ]
    if reference and not show_all:
        correct = [row for row in rows if row["label"] == row["pred"]]
        closed = [row for row in correct if row["label"] == 0]
        opened = [row for row in correct if row["label"] == 1]
        if closed:
            chosen.insert(0, ("reference", min(closed, key=lambda row: row["p_open"])))
        if opened:
            chosen.append(("reference", max(opened, key=lambda row: row["p_open"])))
    return chosen


@app.command()
def plots(
    valve: Valve = typer.Argument(..., help="Valve of the run."),
    run: Optional[str] = typer.Option(None, help="Run folder name or a unique part of it; default: the latest run."),
    show_all: bool = typer.Option(False, "--all", help="Gallery of every test scan, not only the misclassified ones."),
    reference: bool = typer.Option(True, help="Add the most confidently correct closed and open scan to the gallery."),
    show_phase: bool = typer.Option(False, help="Unblind: add patient and phase from blinded_key.csv to the gallery."),
) -> None:
    """Plot the training curves and, after `test`, the confusion matrix and a gallery of the misclassified scans."""
    import blosc2
    import numpy as np
    from PIL import Image

    import valve_plots as figures

    paths = load_paths()
    selected = select_experiment(paths, valve.value, run)
    summary = summarize_experiment(selected, paths.results_dir)
    out_dir = run_results_dir(paths.results_dir, selected) / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = f"{summary['encoder']} {summary['peft'].replace('_', ' ')}, lr {summary['lr']:g}, run {summary['run']}"
    if summary["note"]:
        settings += f" ({summary['note']})"
    console.print(f"{valve.value.capitalize()} valve, {settings}")
    written = []

    best_metric = selected.resolved.get("training", {}).get("best_checkpoint_metric") or "val_AUROC"
    cross_validated = selected.n_folds > 1
    for fold in selected.folds:
        history = read_json(fold.path / "metrics.json")
        if history is None:
            continue
        curves_path = out_dir / f"{valve.value}_training_curves.png"
        if cross_validated:
            curves_path = out_dir / f"{valve.value}_training_curves_fold{fold.path.name}.png"
        figures.plot_training_curves(history, best_metric, curves_path)
        written.append(curves_path)

    csv_path = run_result(paths.results_dir, selected, "test_predictions.csv")
    if not csv_path.exists():
        console.print(
            f"[yellow]No test predictions yet; run `valve.py test {valve.value}` for the other plots.[/yellow]"
        )
    else:
        rows = sorted(read_predictions(csv_path), key=lambda row: row["p_open"])
        confusion_path = out_dir / f"{valve.value}_confusion_matrix.png"
        metrics = compute_metrics(rows)
        figures.plot_confusion_matrix(metrics, confusion_path)
        values = [("F1", "f1_macro"), ("balanced accuracy", "balanced_accuracy"), ("AUROC", "auroc")]
        console.print(
            f"Test: {', '.join(f'{name} {metrics[key]:.3f}' for name, key in values if metrics.get(key) is not None)}"
            f" ({metrics['n']} scans)"
        )
        written.append(confusion_path)

        key = load_blinded_key(paths) if show_phase else {}
        entries = []
        for kind, row in gallery_rows(rows, show_all, reference):
            case_id = row["case_id"]
            text = f"{case_id} · manual label {LABEL_NAMES[row['label']]} · predicted {LABEL_NAMES[row['pred']]}"
            text += f" · P(open) {row['p_open']:.2f}"
            if case_id in key:
                text += f" · patient {key[case_id]['patient_id']}, {key[case_id]['phase']}"
            views = []
            for view in ("en_face", "long_axis_a", "long_axis_b"):
                png = paths.planes_dir / f"{case_id}_{valve.value}_{view}.png"
                views.append(np.asarray(Image.open(png)) if png.exists() else None)
            crop_path = paths.crops(valve.value) / "images" / f"{case_id}.b2nd"
            crop_slices = figures.crop_mid_slices(blosc2.open(str(crop_path))[:]) if crop_path.exists() else []
            flag, color = {
                "misclassified": ("misclassified", figures.CRITICAL),
                "correct": ("correct", figures.GOOD),
                "reference": ("reference", figures.INK_MUTED),
            }[kind]
            entries.append(figures.GalleryEntry(text, flag, color, views, crop_slices))
        if entries and (show_all or any(kind == "misclassified" for kind, _ in gallery_rows(rows, False, False))):
            gallery_path = out_dir / f"{valve.value}_{'test' if show_all else 'misclassified'}_scans.png"
            n_wrong = sum(row["label"] != row["pred"] for row in rows)
            console.print(f"{n_wrong} of {len(rows)} test scans misclassified")
            if not any(view is not None for entry in entries for view in entry.views):
                console.print(f"[yellow]No labelling PNGs found in {paths.planes_dir} (set VALVE_PLANES_DIR).[/yellow]")
            figures.plot_scan_gallery(entries, gallery_path)
            written.append(gallery_path)
        else:
            console.print("No misclassified test scans, so no gallery.")
    console.print("Plots written:\n" + "\n".join(f"  {path}" for path in written))


def read_manual_labels(path: Path, valve: str) -> dict[str, int]:
    """Read the open/closed labels of one valve from the ``labels.csv`` of ``label_valves.py``.

    Args:
        path: Labels CSV (``patient_id,aortic,mitral,updated``).
        valve: Valve column to read.

    Returns:
        Scan id to label code (0 = closed, 1 = open); unclear and missing labels are left out.
    """
    codes = {name: code for code, name in LABEL_NAMES.items()}
    with open(path, newline="") as file:
        return {row["patient_id"]: codes[row[valve]] for row in csv.DictReader(file) if row.get(valve) in codes}


def write_review_dataset(review_dir: Path, crops_dir: Path, labels: dict[str, int]) -> list[str]:
    """Write a GloViTa dataset whose test split holds every labelled scan with a crop.

    The images folder is a symlink to the crops of the valve, so no crop is copied.

    Args:
        review_dir: Dataset folder to write.
        crops_dir: Exported crop dataset of the valve.
        labels: Scan id to label code, from ``read_manual_labels``.

    Returns:
        The scan ids of the test split.
    """
    scans = sorted(scan for scan in labels if (crops_dir / "images" / f"{scan}.b2nd").exists())
    review_dir.mkdir(parents=True, exist_ok=True)
    images = review_dir / "images"
    if not images.exists():
        os.symlink(crops_dir.resolve() / "images", images, target_is_directory=True)
    (review_dir / "dataset.json").write_text((crops_dir / "dataset.json").read_text())
    (review_dir / "labels.json").write_text(json.dumps({scan: labels[scan] for scan in scans}, indent=2))
    (review_dir / "splits.json").write_text(json.dumps({"train": scans, "val": scans, "test": scans}, indent=2))
    return scans


def find_disagreements(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the scans whose prediction differs from the manual label, the most confident disagreement first.

    Args:
        rows: Per-scan predictions from ``read_predictions``.

    Returns:
        The disagreeing rows, sorted by distance of P(open) from 0.5, largest first.
    """
    return sorted((row for row in rows if row["label"] != row["pred"]), key=lambda row: -abs(row["p_open"] - 0.5))


@app.command()
def review(
    valve: Valve = typer.Argument(..., help="Valve of the run."),
    run: Optional[str] = typer.Option(None, help="Run folder name or a unique part of it; default: the latest run."),
    batch_size: int = typer.Option(INFER_BATCH_SIZE, min=1, help="Scans per batch; lower it if the GPU runs out."),
) -> None:
    """List every labelled scan where the run disagrees with labels.csv, to check the labels.

    All splits are predicted by the ensemble of the fold models, so training scans are included (the model has seen
    them; this is for finding wrong labels, not for measuring performance). The scan ids are written to a text file
    for ``label_valves.py --only``.
    """
    paths = load_paths()
    selected = select_experiment(paths, valve.value, run)
    if len(selected.trained_folds) < selected.n_folds:
        console.print(
            f"[red]Only {len(selected.trained_folds)} of {selected.n_folds} folds have a best checkpoint.[/red]"
        )
        raise typer.Exit(1)
    labels_csv = paths.planes_dir / "labels.csv"
    require(labels_csv, "Set VALVE_PLANES_DIR to the folder with the labels.csv of label_valves.py.")
    crops_dir = paths.crops(valve.value)
    require(crops_dir / "dataset.json", "Export the crops first (export_crops.py).")
    review_dir = paths.data_dir / "review" / valve.value
    scans = write_review_dataset(review_dir, crops_dir, read_manual_labels(labels_csv, valve.value))
    console.print(f"Run: {selected.name}\nPredicting {len(scans)} labelled {valve.value} scans")

    out_dir = run_results_dir(paths.results_dir, selected) / "review"
    out_dir.mkdir(parents=True, exist_ok=True)
    (selected.path / "review").mkdir(exist_ok=True)
    pred_path, csv_path = selected.path / "review" / "all_predictions.pt", out_dir / "all_predictions.csv"
    infer = infer_command(paths, selected.path, pred_path, review_dir, batch_size)
    if launch(infer, paths.glovita_dir, None):
        raise typer.Exit(1)
    if launch([str(paths.python), str(HERE / "predictions_to_csv.py"), str(pred_path), str(csv_path)], HERE, None):
        raise typer.Exit(1)

    rows = read_predictions(csv_path)
    wrong = find_disagreements(rows)
    with open(out_dir / "disagreements.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case_id", "manual", "predicted", "p_open"])
        for row in wrong:
            writer.writerow(
                [row["case_id"], LABEL_NAMES[row["label"]], LABEL_NAMES[row["pred"]], f"{row['p_open']:.3f}"]
            )
    ids_path = out_dir / f"{valve.value}_to_relabel.txt"
    ids_path.write_text("".join(f"{row['case_id']}\n" for row in wrong))

    table = Table("scan", "manual", "predicted", "P(open)", title=f"{valve.value}: model and labels.csv disagree")
    for row in wrong:
        table.add_row(row["case_id"], LABEL_NAMES[row["label"]], LABEL_NAMES[row["pred"]], f"{row['p_open']:.3f}")
    console.print(table)
    console.print(f"{len(wrong)} of {len(rows)} scans disagree. Scan ids: {ids_path}")
    console.print(f"Relabel: uv run side_project/valve_planes/label_valves.py {paths.planes_dir} --only {ids_path}")


def circular_offset(phase_pct: float, reference_pct: float) -> float:
    """Signed distance in % of the R-R interval from a reference phase, wrapped to [-50, 50).

    Args:
        phase_pct: Phase in % of the R-R interval.
        reference_pct: Reference phase, e.g. the patient's ED.

    Returns:
        E.g. 5 for ED + 5 %, -10 for 95 % with ED at 5 %.
    """
    return (phase_pct - reference_pct + 50) % 100 - 50


def read_cardiac_cycle(path: Path) -> dict[str, tuple[float, float]]:
    """Read the ED and ES phase of every CFA-2 patient from ``patient_curves.csv`` of ``cfa/volume_curves.py``.

    Args:
        path: ``patient_curves.csv`` with ``patient_id``, ``ed_phase_pct`` and ``es_phase_pct``.

    Returns:
        Patient id to (ED phase, ES phase) in % of the R-R interval; empty if the file does not exist.
    """
    if not path.exists():
        return {}
    with open(path, newline="") as file:
        return {
            row["patient_id"]: (float(row["ed_phase_pct"]), float(row["es_phase_pct"]))
            for row in csv.DictReader(file)
            if row.get("ed_phase_pct") and row.get("es_phase_pct")
        }


def phase_group(phase: str, patient_id: str, cycle: dict[str, tuple[float, float]]) -> str:
    """Name the phase group of a scan: the key's phase for CGPS scans, the offset from ED or ES for CFA-2 scans.

    Args:
        phase: Phase from ``blinded_key.csv``, e.g. ``ED`` or ``CFA_35``.
        patient_id: Patient id from ``blinded_key.csv``.
        cycle: Output of ``read_cardiac_cycle``.

    Returns:
        E.g. ``ED``, ``CFA ED+5`` or ``CFA ES-5`` (the nearer of ED and ES); the key's phase if the patient has no
        volume curve.
    """
    if not phase.startswith(CFA_PHASE_PREFIX) or patient_id not in cycle:
        return phase
    pct = float(phase.removeprefix(CFA_PHASE_PREFIX))
    offsets = dict(zip(("ED", "ES"), (circular_offset(pct, reference) for reference in cycle[patient_id])))
    anchor = min(offsets, key=lambda name: abs(offsets[name]))
    return f"CFA {anchor}" if offsets[anchor] == 0 else f"CFA {anchor}{offsets[anchor]:+.0f}"


def phase_group_order(group: str) -> tuple[int, str, float]:
    """Sort key of the phase groups: CGPS phases first, then CFA-2 around ED, then around ES, each by offset."""
    match = re.fullmatch(r"CFA (ED|ES)([+-]\d+)?", group)
    if match:
        return 1, match.group(1), float(match.group(2) or 0)
    return (2 if group.startswith(CFA_PHASE_PREFIX) else 0), group, 0.0


def scan_loss(label: int, p_open: float) -> float:
    """Cross-entropy of one scan from its predicted probability of open (clipped at 1e-7)."""
    p_true = p_open if label == 1 else 1 - p_open
    return -math.log(max(p_true, 1e-7))


def out_of_fold_rows(
    fold_rows: dict[str, list[dict[str, Any]]],
    key: dict[str, dict[str, str]],
    cycle: dict[str, tuple[float, float]],
) -> list[dict[str, Any]]:
    """Combine the per-fold validation predictions with patient, phase group and loss.

    Args:
        fold_rows: Fold name to the rows of ``read_predictions`` of its validation scans.
        key: Output of ``load_blinded_key``; scans missing from it get patient and phase ``?``.
        cycle: Output of ``read_cardiac_cycle``.

    Returns:
        One row per scan with ``fold``, ``patient_id``, ``phase``, ``group`` and ``loss`` added.
    """
    rows = []
    for fold, predictions in fold_rows.items():
        for row in predictions:
            info = key.get(row["case_id"], {})
            patient, phase = info.get("patient_id", "?"), info.get("phase", "?")
            rows.append(
                {
                    **row,
                    "fold": fold,
                    "patient_id": patient,
                    "phase": phase,
                    "group": phase_group(phase, patient, cycle),
                    "loss": scan_loss(row["label"], row["p_open"]),
                }
            )
    return rows


def summarize_by_group(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarise out-of-fold predictions per phase group, plus a final ``all`` row.

    Args:
        rows: Output of ``out_of_fold_rows``.

    Returns:
        Per group: ``group``, ``n``, ``closed``, ``open``, ``errors``, ``error_rate``, ``mean_loss``, ``loss_share``
        (share of the summed loss of all scans) and ``balanced_accuracy`` (mean recall over the classes present).
    """
    total_loss = sum(row["loss"] for row in rows) or 1.0
    groups = sorted({row["group"] for row in rows}, key=phase_group_order)
    summaries = []
    for group, members in [(group, [row for row in rows if row["group"] == group]) for group in groups] + [
        ("all", rows)
    ]:
        recalls = [
            statistics.mean(row["pred"] == label for row in members if row["label"] == label)
            for label in sorted({row["label"] for row in members})
        ]
        errors = sum(row["pred"] != row["label"] for row in members)
        group_loss = sum(row["loss"] for row in members)
        summaries.append(
            {
                "group": group,
                "n": len(members),
                "closed": sum(row["label"] == 0 for row in members),
                "open": sum(row["label"] == 1 for row in members),
                "errors": errors,
                "error_rate": errors / len(members),
                "mean_loss": group_loss / len(members),
                "loss_share": group_loss / total_loss,
                "balanced_accuracy": statistics.mean(recalls),
            }
        )
    return summaries


def write_rows(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    """Write dict rows to a CSV with the given columns, rounding floats to 4 decimals."""
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([f"{row[name]:.4f}" if isinstance(row[name], float) else row[name] for name in columns])


def splits_changed_after_run(crops_dir: Path, experiment: Experiment) -> bool:
    """Whether ``splits.json`` was written after the run started, so it may not be the split the run trained on.

    Args:
        crops_dir: GloViTa dataset folder of the valve.
        experiment: The run; its folder name starts with the start time ``YYYYmmdd_HHMMSS``.

    Returns:
        True if the split file is newer than the run's start; False if it is older or the start time is unknown.
    """
    try:
        started = datetime.strptime(experiment.name[:15], "%Y%m%d_%H%M%S")
    except ValueError:
        return False
    return datetime.fromtimestamp((crops_dir / "splits.json").stat().st_mtime) > started


@app.command()
def oof(
    valve: Valve = typer.Argument(..., help="Valve of the run."),
    run: Optional[str] = typer.Option(None, help="Run folder name or a unique part of it; default: the latest run."),
    batch_size: int = typer.Option(INFER_BATCH_SIZE, min=1, help="Scans per batch; lower it if the GPU runs out."),
    curves: Optional[Path] = typer.Option(
        None, help="patient_curves.csv of cfa/volume_curves.py; default <PROJECT_ROOT>/df/cfa/patient_curves.csv."
    ),
    force: bool = typer.Option(False, help="Predict again even if a fold was already done."),
) -> None:
    """Out-of-fold check: every fold's best model predicts its own validation patients; loss and errors per phase.

    Each validation scan is predicted by the one model that did not train on it, so together the folds show where the
    validation loss of the cross-validation comes from: CGPS ED/ES or the CFA-2 phases around ED and ES (grouped by
    their offset from the patient's ED or ES). Many errors at the transitions point to ambiguous labels rather than
    overfitting. Needs the splits.json the run was trained with.
    """
    paths = load_paths()
    selected = select_experiment(paths, valve.value, run)
    if selected.n_folds < 2:
        console.print(
            f"[red]{selected.name} has no cross-validation folds, so it has no out-of-fold predictions.[/red]"
        )
        raise typer.Exit(1)
    if len(selected.trained_folds) < selected.n_folds:
        console.print(
            f"[red]Only {len(selected.trained_folds)} of {selected.n_folds} folds have a best checkpoint.[/red]"
        )
        raise typer.Exit(1)
    crops_dir = paths.crops(valve.value)
    require(crops_dir / "splits.json", "Export the crops first (export_crops.py).")
    splits = read_splits(crops_dir)
    labels = json.loads((crops_dir / "labels.json").read_text())
    if splits_changed_after_run(crops_dir, selected):
        console.print(
            "[yellow]splits.json was written after this run started. The results are only valid if the export kept "
            "the same split (same labels, seed and --folds).[/yellow]"
        )
    console.print(f"Run: {selected.name}")

    out_dir = run_results_dir(paths.results_dir, selected) / "oof"
    out_dir.mkdir(parents=True, exist_ok=True)
    fold_rows = {}
    for fold_run in selected.folds:
        fold = fold_run.path.name
        csv_path = out_dir / f"fold{fold}_predictions.csv"
        if force or not csv_path.exists():
            dataset_dir = paths.data_dir / "oof" / valve.value / f"fold{fold}"
            val_labels = {scan: labels[scan] for scan in splits[int(fold)]["val"] if scan in labels}
            scans = write_review_dataset(dataset_dir, crops_dir, val_labels)
            console.print(f"Fold {fold}: predicting its {len(scans)} validation scans")
            pred_path = selected.path / "oof" / f"fold{fold}_predictions.pt"
            infer = infer_command(paths, selected.path, pred_path, dataset_dir, batch_size, fold=fold)
            if launch(infer, paths.glovita_dir, None):
                raise typer.Exit(1)
            to_csv = [str(paths.python), str(HERE / "predictions_to_csv.py"), str(pred_path), str(csv_path)]
            if launch(to_csv, HERE, None):
                raise typer.Exit(1)
        fold_rows[fold] = read_predictions(csv_path)

    key = load_blinded_key(paths) if (paths.data_dir / "blinded_key.csv").exists() else {}
    curves_path = curves or Path(os.environ.get("PROJECT_ROOT") or REPO_ROOT) / "df" / "cfa" / "patient_curves.csv"
    cycle = read_cardiac_cycle(curves_path)
    rows = out_of_fold_rows(fold_rows, key, cycle)
    if not key:
        console.print("[yellow]No blinded_key.csv, so no phases; only the totals are shown.[/yellow]")
    if any(row["phase"].startswith(CFA_PHASE_PREFIX) and row["group"] == row["phase"] for row in rows):
        console.print(
            f"[yellow]Some CFA-2 patients have no ED/ES in {curves_path}; their phase is kept as is.[/yellow]"
        )
    summaries = summarize_by_group(rows)
    scan_columns = ["case_id", "fold", "patient_id", "phase", "group", "label", "pred", "p_open", "loss"]
    write_rows(out_dir / "oof_predictions.csv", sorted(rows, key=lambda row: -row["loss"]), scan_columns)
    group_columns = list(summaries[0])
    write_rows(out_dir / "oof_by_phase.csv", summaries, group_columns)

    table = Table(
        "phase", "scans", "closed / open", "errors", "error rate", "mean loss", "share of loss", "bal. acc",
        title=f"{valve.value}: out-of-fold validation, run {selected.short_name}",
    )  # fmt: skip
    for summary in summaries:
        table.add_row(
            summary["group"],
            str(summary["n"]),
            f"{summary['closed']} / {summary['open']}",
            str(summary["errors"]),
            f"{summary['error_rate']:.1%}",
            f"{summary['mean_loss']:.3f}",
            f"{summary['loss_share']:.1%}",
            f"{summary['balanced_accuracy']:.3f}",
            style="bold" if summary["group"] == "all" else None,
        )
    console.print(table)
    console.print(
        "Loss: cross-entropy of the predicted probability, without label smoothing. bal. acc: mean recall of the "
        "classes present in the group."
    )
    console.print(f"Tables: {out_dir / 'oof_by_phase.csv'}\n        {out_dir / 'oof_predictions.csv'} (worst first)")


ATTENTION_METHODS = ("occlusion", "rollout", "gradient")


def choose_attention_scans(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Choose scans for the attention maps from the out-of-fold predictions.

    Args:
        rows: Rows of ``oof_predictions.csv`` with ``case_id``, ``fold``, ``label`` and ``pred``, and ``loss`` for
            the errors.
        n: Random correctly classified closed and open scans, and errors with the highest loss, each.
        seed: Seed of the random choice.

    Returns:
        The chosen rows: closed, then open, then errors.
    """
    rng = random.Random(seed)
    chosen = []
    for label in (0, 1):
        correct = sorted(
            (row for row in rows if row["label"] == label and row["pred"] == label), key=lambda row: row["case_id"]
        )
        chosen += rng.sample(correct, min(n, len(correct)))
    wrong = sorted((row for row in rows if row["label"] != row["pred"]), key=lambda row: -float(row["loss"]))
    return chosen + wrong[:n]


def fold_of_scans(splits: list[dict[str, list[str]]], scans: list[str]) -> dict[str, str]:
    """The fold whose model did not train on each scan: the fold that validates it, else fold 0 for test scans.

    Args:
        splits: Output of ``read_splits``.
        scans: Scan ids.

    Returns:
        Scan id to fold folder name.
    """
    validated_by = {scan: str(fold) for fold, split in enumerate(splits) for scan in split.get("val", [])}
    return {scan: validated_by.get(scan, "0") for scan in scans}


def read_scan_ids(value: str) -> list[str]:
    """Scan ids from a comma-separated list or a text file with one id per line.

    Args:
        value: The list or the file path.

    Returns:
        The ids.
    """
    path = Path(value)
    text = path.read_text() if path.is_file() else value.replace(",", "\n")
    return [line.strip() for line in text.splitlines() if line.strip()]


def scan_title(scan: str, key: dict[str, dict[str, str]]) -> str:
    """Scan id with patient and phase from the blinded key, when known.

    Args:
        scan: Scan id.
        key: Output of ``load_blinded_key``, or empty.

    Returns:
        E.g. ``"V0123 P045 ED"``.
    """
    info = key.get(scan, {})
    return " ".join(part for part in (scan, info.get("patient_id"), info.get("phase")) if part)


def print_attention_summary(path: Path, valve: str, methods: list[str]) -> None:
    """Print the median attribution statistics per method for the correct and the wrong scans.

    Args:
        path: ``attention_summary.csv`` of ``valve_attention.py``.
        valve: Valve name.
        methods: Methods that were computed.
    """
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    columns = ("valve_share", "valve_enrichment", "slab_enrichment", "com_offset_mm")
    table = Table(
        "method", "scans", "share at valve", "valve enrichment", "slab enrichment", "centre offset (mm)",
        title=f"{valve}: attribution at the valve (enrichment 1 = no preference)",
    )  # fmt: skip
    for method in methods:
        for name, members in (
            ("correct", [row for row in rows if row["label"] == row["pred"]]),
            ("wrong", [row for row in rows if row["label"] != row["pred"]]),
        ):
            values = [
                [float(row[f"{method}_{column}"]) for row in members if row.get(f"{method}_{column}") not in ("", None)]
                for column in columns
            ]
            if not values[0]:
                continue
            table.add_row(
                f"{method} ({name})", str(len(values[0])), *(f"{statistics.median(value):.2f}" for value in values)
            )
    console.print(table)
    console.print("Medians over the scans. Valve: within the slab and the radius around the valve axis.")


@app.command()
def attention(
    valve: Valve = typer.Argument(..., help="Valve of the run."),
    run: Optional[str] = typer.Option(None, help="Run folder name or a unique part of it; default: the latest run."),
    n: int = typer.Option(4, min=1, help="Correct closed, correct open and wrong scans each (from the oof table)."),
    scans: Optional[str] = typer.Option(None, help="Scan ids (comma-separated or a file) instead of choosing them."),
    methods: list[str] = typer.Option(list(ATTENTION_METHODS), "--method", help="occlusion, rollout and/or gradient."),
    patch: int = typer.Option(16, min=2, help="Edge of the occluding cube in voxels (0.5 mm)."),
    stride: int = typer.Option(8, min=1, help="Step between occluding cubes in voxels."),
    baseline: str = typer.Option("mean", help="Occlusion fill: mean (crop mean) or blur (removes only fine detail)."),
    slab_mm: float = typer.Option(4.0, help="Half thickness of the slab around the valve plane for the statistics."),
    radius_mm: float = typer.Option(15.0, help="Radius around the valve axis within the slab that counts as valve."),
    nifti: bool = typer.Option(False, help="Also save the crop and the maps as NIfTI for viewing in 3D Slicer."),
    batch_size: int = typer.Option(INFER_BATCH_SIZE, min=1, help="Occluded crops per forward pass."),
    seed: int = typer.Option(0, help="Seed of the random choice of correct scans."),
    replot: bool = typer.Option(False, help="Only redraw the figures of the last attention run from its saved maps."),
) -> None:
    """Attribution maps: where in the crop the fold models look, to check they use the valve and not a shortcut.

    Each scan is explained by the fold model that did not train on it (out of fold; test scans by fold 0), with
    occlusion sensitivity, attention rollout and gradient-weighted attention. Per scan a figure with the maps over the
    en-face and long-axis planes, a table with the share of the attribution at the valve, and the mean map per class
    are written to ``results/runs/<valve>/<run>/attention/``. Without ``--scans`` the scans are chosen from the
    ``oof`` table, so run ``valve.py oof`` first.
    """
    unknown = sorted(set(methods) - set(ATTENTION_METHODS))
    if unknown or baseline not in ("mean", "blur"):
        console.print(f"[red]Unknown method {unknown} or baseline {baseline!r}.[/red]")
        raise typer.Exit(1)
    paths = load_paths()
    selected = select_experiment(paths, valve.value, run)
    results_dir = run_results_dir(paths.results_dir, selected)
    if replot:
        out_dir = results_dir / "attention"
        require(out_dir / "attention_summary.csv", f"Run `valve.py attention {valve.value}` first.")
        command = [sys.executable, str(HERE / "valve_attention.py"), "--replot", str(out_dir), valve.value]
        if launch(command, HERE, None):
            raise typer.Exit(1)
        return
    crops_dir = paths.crops(valve.value)
    require(crops_dir / "splits.json", "Export the crops first (export_crops.py).")
    labels = json.loads((crops_dir / "labels.json").read_text())
    if scans is None:
        oof_csv = results_dir / "oof" / "oof_predictions.csv"
        require(oof_csv, f"Run `valve.py oof {valve.value}` first, or pass --scans.")
        with open(oof_csv, newline="") as file:
            oof_rows = [{**row, "label": int(row["label"]), "pred": int(row["pred"])} for row in csv.DictReader(file)]
        folds = {row["case_id"]: row["fold"] for row in choose_attention_scans(oof_rows, n, seed)}
    else:
        ids = read_scan_ids(scans)
        missing = [scan for scan in ids if scan not in labels]
        if missing:
            console.print(f"[red]No labelled crop for {', '.join(missing)}.[/red]")
            raise typer.Exit(1)
        folds = fold_of_scans(read_splits(crops_dir), ids)
    available = {fold_run.path.name for fold_run in selected.trained_folds}
    absent = sorted({fold for fold in folds.values() if fold not in available})
    if absent:
        console.print(f"[red]Fold(s) {', '.join(absent)} of {selected.name} have no best checkpoint.[/red]")
        raise typer.Exit(1)

    key = load_blinded_key(paths) if (paths.data_dir / "blinded_key.csv").exists() else {}
    dataset_dir = paths.data_dir / "attention" / valve.value
    write_review_dataset(dataset_dir, crops_dir, {scan: labels[scan] for scan in folds})
    out_dir = run_results_dir(paths.results_dir, selected) / "attention"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_dir": str(selected.path), "dataset_dir": str(dataset_dir), "methods": methods, "patch": patch,
        "stride": stride, "baseline": baseline, "batch_size": batch_size, "slab_mm": slab_mm, "radius_mm": radius_mm,
        "voxel_mm": 0.5, "nifti": nifti, "valve": valve.value, "title": f"{valve.value}, run {selected.short_name}",
        "scans": [
            {"case_id": scan, "fold": fold, "label": labels[scan], "title": scan_title(scan, key)}
            for scan, fold in folds.items()
        ],
    }  # fmt: skip
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    console.print(f"Run: {selected.name}\nMaps of {len(folds)} {valve.value} scans: {', '.join(methods)}")
    command = [str(paths.python), str(HERE / "valve_attention.py"), str(manifest_path), str(out_dir)]
    if launch(command, paths.glovita_dir, None):
        raise typer.Exit(1)

    print_attention_summary(out_dir / "attention_summary.csv", valve.value, methods)
    console.print(f"Figures: {out_dir / 'scans'}\n         {out_dir / f'{valve.value}_mean_maps.png'}")
    console.print(f"Table:   {out_dir / 'attention_summary.csv'}")


def input_folder(value: Optional[str], env_name: str, option: str) -> Path:
    """Return a folder given on the command line, or else from ``.env``.

    Args:
        value: Command line value, or ``None``.
        env_name: Variable in ``.env`` or the environment to fall back on, e.g. ``IMAGE_FOLDER``.
        option: Name of the command line option, for the error message.

    Returns:
        The folder.

    Raises:
        typer.Exit: If neither is given or the folder does not exist.
    """
    value = value or os.environ.get(env_name)
    if not value:
        console.print(f"[red]No input: pass {option} or set {env_name} in {REPO_ROOT / '.env'}.[/red]")
        raise typer.Exit(1)
    folder = Path(value).expanduser().absolute()
    if not folder.is_dir():
        console.print(f"[red]{option} folder does not exist: {folder}[/red]")
        raise typer.Exit(1)
    return folder


def write_inference_dataset(dataset_dir: Path, scan_ids: list[str]) -> None:
    """Write the GloViTa dataset files of unlabelled crops, with every scan in the test split.

    GloViTa needs a label per scan, so every scan gets the placeholder label 0; it is not used.

    Args:
        dataset_dir: Dataset folder of one valve, holding ``images/<id>.b2nd``.
        scan_ids: Scans with a crop.
    """
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "dataset.json").write_text(json.dumps({"num_classes": 2, "subtask": "multiclass"}, indent=2))
    (dataset_dir / "labels.json").write_text(json.dumps({scan: 0 for scan in scan_ids}, indent=2))
    (dataset_dir / "splits.json").write_text(json.dumps({"train": scan_ids, "val": scan_ids, "test": scan_ids}))


def run_crop_pool(
    arguments: dict[str, tuple[Any, ...]],
    workers: int,
    running_dir: Path,
    finish: Callable[[str, Optional[str]], None],
) -> tuple[list[str], list[str]]:
    """Prepare scans with ``prepare_inference_scan`` in a process pool, until done or until a worker process dies.

    A worker killed by the system (e.g. out of memory) or by a crash in a library breaks the whole pool; the scans it
    held are found from the marker files of ``run_marked``.

    Args:
        arguments: Scan id to the arguments of ``prepare_inference_scan``.
        workers: Number of worker processes.
        running_dir: Folder for the marker files of the running scans; emptied first.
        finish: Called with the scan id and the error, or ``None``, of every scan that was finished.

    Returns:
        The scans left unfinished because the pool broke, and those of them that were running when it broke (one of
        which killed it); both empty if the pool finished.
    """
    import shutil
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool

    from export_crops import prepare_inference_scan, run_marked, single_threaded_worker

    shutil.rmtree(running_dir, ignore_errors=True)
    running_dir.mkdir(parents=True)
    unfinished = []
    with ProcessPoolExecutor(max_workers=workers, initializer=single_threaded_worker) as pool:
        futures = {
            pool.submit(run_marked, str(running_dir), prepare_inference_scan, *args): scan
            for scan, args in arguments.items()
        }
        for future in as_completed(futures):
            try:
                error = future.result()
            except BrokenProcessPool:
                unfinished.append(futures[future])
                continue
            finish(futures[future], error)
    running = {path.name for path in running_dir.iterdir()}
    shutil.rmtree(running_dir, ignore_errors=True)
    return sorted(unfinished), sorted(running & set(unfinished))


def export_inference_crops(
    scans: dict[str, str],
    segmentations: dict[str, str],
    out_dir: Path,
    valves: list[str],
    workers: int,
    results_dir: Optional[Path] = None,
) -> dict[str, list[str]]:
    """Locate the valve planes and export the crops of the valves for unlabelled scans, in parallel processes.

    Each worker handles one scan: it reads the CT once, locates both valves and writes the crop of every valve.
    Scans whose crops all exist are skipped. The scans go to a new pool in batches of ``SCANS_PER_WORKER`` per
    worker, so the workers are replaced regularly and memory they leak is freed (``max_tasks_per_child`` would do
    this, but makes the pool hang in Python 3.12). When a worker process dies (out of memory or a crash in a library), the
    scans that were running are retried one at a time in their own process and the rest in a new pool; a scan that
    still kills its process counts as failed. Failures are written to ``<results_dir>/failed.csv``.

    Args:
        scans: Scan id to CT path.
        segmentations: Scan id to the path of its TotalSegmentator segmentation.
        out_dir: Output folder; planes go to ``valve_planes/``, crops to ``crops/<valve>/``.
        valves: Valve names.
        workers: Number of worker processes; 1 runs in this process.
        results_dir: Folder for ``failed.csv``; default ``out_dir``.

    Returns:
        Valve name to the sorted scan ids with a crop of that valve.
    """
    from rich.progress import Progress

    from export_crops import prepare_inference_scan

    planes_dir, crops_root = out_dir / "valve_planes", out_dir / "crops"

    def has_crop(scan_id: str, valve: str) -> bool:
        return (crops_root / valve / "images" / f"{scan_id}.b2nd").exists()

    todo = [scan for scan in scans if not all(has_crop(scan, valve) for valve in valves)]
    console.print(f"{len(scans) - len(todo)} scans already done; preparing {len(todo)} scans with {workers} workers")
    failed: dict[str, str] = {}
    with Progress(console=console) as progress:
        task = progress.add_task("Valve planes and crops", total=len(todo))

        def finish(scan_id: str, error: Optional[str]) -> None:
            if error:
                failed[scan_id] = error
                progress.console.print(f"[yellow]{scan_id}: failed - {error}[/yellow]")
            progress.advance(task)

        common = (str(planes_dir), str(crops_root), valves)
        arguments = {scan: (scan, scans[scan], segmentations[scan], *common) for scan in todo}
        if workers <= 1:
            for scan, args in arguments.items():
                finish(scan, prepare_inference_scan(*args))
        else:
            running_dir = out_dir / "running"
            pending = arguments
            batch_size = workers * SCANS_PER_WORKER
            while pending:
                batch = dict(list(pending.items())[:batch_size])
                rest = dict(list(pending.items())[batch_size:])
                unfinished, suspects = run_crop_pool(batch, workers, running_dir, finish)
                if unfinished and not suspects:
                    for scan in unfinished:
                        finish(scan, "the worker pool broke before the scan was started")
                    unfinished = []
                if suspects:
                    progress.console.print(
                        f"[yellow]A worker process died (out of memory?) while preparing {', '.join(suspects)}; "
                        "retrying them one at a time.[/yellow]"
                    )
                for scan in suspects:
                    if run_crop_pool({scan: batch[scan]}, 1, running_dir, finish)[0]:
                        finish(scan, "the worker process died (out of memory or a crash in a library)")
                pending = {scan: batch[scan] for scan in unfinished if scan not in suspects} | rest
    if failed:
        failed_dir = results_dir or out_dir
        failed_dir.mkdir(parents=True, exist_ok=True)
        with open(failed_dir / "failed.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["scan_id", "error"])
            writer.writerows(sorted(failed.items()))
    exported = {valve: sorted(scan for scan in scans if has_crop(scan, valve)) for valve in valves}
    for valve, scan_ids in exported.items():
        write_inference_dataset(crops_root / valve, scan_ids)
    return exported


def infer_valve(
    paths: Paths,
    experiment: Experiment,
    dataset_dir: Path,
    out_dir: Path,
    valve: str,
    batch_size: int,
    loader_workers: int,
    report: Optional[Callable[[int, int, int], None]] = None,
) -> Optional[Path]:
    """Apply the ensemble of the fold models of a run to an unlabelled crop dataset, logging to a file.

    The inference runs through ``infer_glovita.py``; its progress lines go to ``report`` and all other output to the
    log.

    Args:
        paths: Data and GloViTa locations.
        experiment: Trained run.
        dataset_dir: GloViTa dataset folder of the crops.
        out_dir: Folder for ``<valve>_predictions.pt``, ``<valve>_predictions_raw.csv`` and ``<valve>_inference.log``.
        valve: Valve name.
        batch_size: Scans per batch.
        loader_workers: GloViTa data loader processes (``dataloading.num_workers``).
        report: Called with (fold pass, batches done, batches per pass) after every batch.

    Returns:
        The predictions CSV, or ``None`` if a step failed (see the log).
    """
    from infer_glovita import parse_progress_line

    pred_path, csv_path = out_dir / f"{valve}_predictions.pt", out_dir / f"{valve}_predictions_raw.csv"
    infer = infer_command(paths, experiment.path, pred_path, dataset_dir, batch_size, loader_workers, progress=True)
    to_csv = [str(paths.python), str(HERE / "predictions_to_csv.py"), str(pred_path), str(csv_path)]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with open(out_dir / f"{valve}_inference.log", "w") as log:
        for command, cwd in ((infer, paths.glovita_dir), (to_csv, HERE)):
            log.write(f"$ cd {cwd}\n$ {shlex.join(command)}\n\n")
            log.flush()
            process = subprocess.Popen(
                command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
            )
            for line in process.stdout:
                progress = parse_progress_line(line)
                if progress is None:
                    log.write(line)
                    log.flush()
                elif report is not None:
                    report(*progress)
            if process.wait():
                return None
    return csv_path


def run_inference(
    paths: Paths,
    models: dict[str, Experiment],
    out_dir: Path,
    parallel: bool,
    batch_size: int,
    loader_workers: int,
) -> dict[str, list[dict[str, Any]]]:
    """Run ``infer_valve`` for every valve, at the same time when ``parallel``, with a progress bar per valve.

    Each fold model goes through all scans, so a bar covers the batches of all folds.

    Args:
        paths: Data and GloViTa locations.
        models: Valve name to trained run.
        out_dir: Output folder holding ``crops/<valve>/``.
        parallel: Run the valves at the same time (on the same GPU) instead of one after the other.
        batch_size: Scans per batch.
        loader_workers: GloViTa data loader processes per valve.

    Returns:
        Valve name to per-scan predictions from ``read_predictions``.

    Raises:
        typer.Exit: If the inference of a valve failed.
    """
    from concurrent.futures import ThreadPoolExecutor

    from rich.progress import Progress

    console.print(
        f"Predicting {', '.join(models)} {'in parallel' if parallel else 'one after the other'}, "
        f"batches of {batch_size} (logs: {out_dir}/<valve>_inference.log; their metrics use placeholder labels)"
    )
    with Progress(console=console) as progress, ThreadPoolExecutor(len(models) if parallel else 1) as pool:
        tasks = {valve: progress.add_task(f"{valve}: waiting", total=None) for valve in models}

        def reporter(valve: str, n_folds: int) -> Callable[[int, int, int], None]:
            def report(pass_index: int, batch: int, batches: int) -> None:
                progress.update(
                    tasks[valve],
                    description=f"{valve}: fold {pass_index + 1}/{n_folds}",
                    total=n_folds * batches,
                    completed=pass_index * batches + batch,
                )

            return report

        futures = {
            valve: pool.submit(
                infer_valve,
                paths,
                model,
                out_dir / "crops" / valve,
                out_dir,
                valve,
                batch_size,
                loader_workers,
                reporter(valve, len(model.trained_folds)),
            )
            for valve, model in models.items()
        }
        results = {valve: future.result() for valve, future in futures.items()}
    for valve, csv_path in results.items():
        if csv_path is None:
            log_lines = (out_dir / f"{valve}_inference.log").read_text().splitlines()
            console.print(f"[red]{valve} inference failed:[/red]\n" + "\n".join(log_lines[-15:]))
    if any(csv_path is None for csv_path in results.values()):
        raise typer.Exit(1)
    return {valve: read_predictions(csv_path) for valve, csv_path in results.items()}


def select_scans(scans: dict[str, str], ids: list[str]) -> tuple[dict[str, str], list[str]]:
    """Keep the scans whose id is one of ``ids`` or starts with one of them followed by ``_`` (a patient's phases).

    Args:
        scans: Scan id to CT path, as found in the images folder.
        ids: Scan or patient ids.

    Returns:
        The selected scans in their original order, and the ids that matched no scan.
    """
    matches = {wanted: [scan for scan in scans if scan == wanted or scan.startswith(f"{wanted}_")] for wanted in ids}
    chosen = {scan for found in matches.values() for scan in found}
    return {scan: path for scan, path in scans.items() if scan in chosen}, [
        w for w, found in matches.items() if not found
    ]


def classification_rows(
    scans: dict[str, str],
    predictions: dict[str, list[dict[str, Any]]],
    segmentations: Optional[dict[str, str]] = None,
) -> list[dict[str, Any]]:
    """Combine the scans and the predictions of every valve into one row per scan.

    Args:
        scans: Scan id to CT path, from ``valve_planes.find_scans``.
        predictions: Valve name to per-scan predictions from ``read_predictions``; their labels are placeholders.
        segmentations: Scan id to the segmentation the valve planes were located in; adds a ``segmentation`` column.

    Returns:
        Rows with ``scan_id``, per valve ``<valve>`` (``open``, ``closed`` or ``failed`` when no crop could be made)
        and ``<valve>_p_open``, ``image`` and, with ``segmentations``, ``segmentation``.
    """
    by_valve = {valve: {row["case_id"]: row for row in rows} for valve, rows in predictions.items()}
    rows = []
    for scan_id, image in scans.items():
        row: dict[str, Any] = {"scan_id": scan_id}
        for valve, by_scan in by_valve.items():
            prediction = by_scan.get(scan_id)
            row[valve] = LABEL_NAMES[prediction["pred"]] if prediction else "failed"
            row[f"{valve}_p_open"] = f"{prediction['p_open']:.4f}" if prediction else ""
        row["image"] = image
        if segmentations is not None:
            row["segmentation"] = segmentations.get(scan_id, "")
        rows.append(row)
    return rows


def print_classification_counts(rows: list[dict[str, Any]], valves: list[str], run_name: str) -> None:
    """Print how many scans each valve was closed and open in, and with two valves their combinations.

    Args:
        rows: Rows from ``classification_rows``.
        valves: Valve names.
        run_name: Name of the classification run, for the titles.
    """
    states = ["closed", "open"]
    if any(row[valve] == "failed" for row in rows for valve in valves):
        states.append("failed")
    table = Table("valve", *states, "total", title=f"{run_name}: scans per prediction")
    for valve in valves:
        counts = Counter(row[valve] for row in rows)
        cells = [f"{counts[state]} ({100 * counts[state] / len(rows):.1f}%)" for state in states]
        table.add_row(valve, *cells, str(len(rows)))
    console.print(table)
    if len(valves) == 2:
        first, second = valves
        pairs = Counter((row[first], row[second]) for row in rows)
        crosstab = Table(f"{first} \\ {second}", *states, title=f"{run_name}: {first} and {second} together")
        for state in states:
            crosstab.add_row(state, *[str(pairs[(state, other)]) for other in states])
        console.print(crosstab)


def pipeline_scans(dataset: str) -> tuple[dict[str, str], dict[str, str], dict[str, str], Path, Path]:
    """The scans the LVM thickness pipeline measured for the links table, with the exact image and segmentation used.

    Reads ``df/CGPS1_CGPS10_links.csv`` of ``PROJECT_ROOT`` (``main_pipeline.py``, after ``clean_links.py``) and, for
    every patient id in the ``dataset`` column, the ``done.json`` in ``output/<dataset>_<mm>mm/<id>/``, which records
    the CT image and the segmentation the pipeline used. A link is skipped when a ``<dataset>_status`` column of the
    table is not ``done``, without a ``done.json``, when it records another scan than ``<dataset>_scan``, no
    segmentation or files that no longer exist.

    Args:
        dataset: Column of the links table, ``CGPS1`` or ``CGPS10``.

    Returns:
        Patient id to image, patient id to segmentation, skipped patient id to the reason, the links table and the
        run folder.

    Raises:
        typer.Exit: If the links table or its ``dataset`` column is missing.
    """
    for folder in ("LVM_thickness", "comparative_analysis"):
        if str(REPO_ROOT / folder) not in sys.path:
            sys.path.append(str(REPO_ROOT / folder))
    from compare import LINKS_FILE
    from pipeline import AORTA_EXCLUSION_MM, DONE_MARKER, nifti_stem, run_output_dir

    root = os.environ.get("PROJECT_ROOT") or str(REPO_ROOT)
    links_path = Path(root) / "df" / LINKS_FILE
    require(links_path, "Run LVM_thickness/main_pipeline.py and comparative_analysis/clean_links.py first.")
    with open(links_path, newline="") as file:
        links = list(csv.DictReader(file))
    if not links or dataset not in links[0]:
        columns = ", ".join(links[0]) if links else "none"
        console.print(f"[red]No column {dataset!r} in {links_path} (columns: {columns}).[/red]")
        raise typer.Exit(1)
    run_dir = Path(run_output_dir(root, dataset, AORTA_EXCLUSION_MM))
    scans: dict[str, str] = {}
    segmentations: dict[str, str] = {}
    skipped: dict[str, str] = {}
    for row in links:
        patient_id = (row.get(dataset) or "").strip()
        if not patient_id or patient_id in scans or patient_id in skipped:
            continue
        not_done = [f"{key} {value}" for key, value in row.items() if key.endswith("_status") and value != "done"]
        marker = run_dir / patient_id / DONE_MARKER
        if not_done:
            skipped[patient_id] = f"link not complete ({', '.join(not_done)})"
            continue
        if not marker.is_file():
            skipped[patient_id] = f"no {DONE_MARKER} in {marker.parent}"
            continue
        recorded = json.loads(marker.read_text())
        image, segmentation = recorded.get("image"), recorded.get("segmentation")
        scan = (row.get(f"{dataset}_scan") or "").strip()
        if not image or not segmentation:
            skipped[patient_id] = f"{DONE_MARKER} records no image or segmentation; rerun the pipeline"
        elif scan and nifti_stem(os.path.basename(image)) != scan:
            skipped[patient_id] = f"{DONE_MARKER} is from {os.path.basename(image)}, the link is {scan}"
        elif not os.path.isfile(image) or not os.path.isfile(segmentation):
            skipped[patient_id] = f"image or segmentation no longer exists: {image}, {segmentation}"
        else:
            scans[patient_id], segmentations[patient_id] = image, segmentation
    return scans, segmentations, skipped, links_path, run_dir


@app.command()
def classify(
    valves: Optional[list[Valve]] = typer.Argument(None, help="Valves to classify; default both."),
    images: Optional[str] = typer.Option(None, help="Folder with the CT scans; default IMAGE_FOLDER in .env."),
    segmentations: Optional[str] = typer.Option(
        None, help="Folder with the TotalSegmentator heartchambers_highres segmentations; default SEGMENTATION_FOLDER."
    ),
    image_pattern: Optional[str] = typer.Option(
        None, help="CT file name pattern, {id} marks the scan id; default IMAGE_PATTERN in .env, else {id}.img.nii.gz."
    ),
    segmentation_pattern: Optional[str] = typer.Option(
        None, help="Segmentation file name pattern; default SEGMENTATION_PATTERN in .env, else {id}.heart.nii.gz."
    ),
    run: Optional[str] = typer.Option(
        None,
        "--run",
        help="Name of this classification, used for the CSV, e.g. CGPS10_ED; default the --env-prefix, else the "
        "images folder.",
    ),
    env_prefix: Optional[str] = typer.Option(
        None,
        help="Read the defaults from <PREFIX>_IMAGE_FOLDER, <PREFIX>_IMAGE_PATTERN, <PREFIX>_SEGMENTATION_FOLDER and "
        "<PREFIX>_SEGMENTATION_PATTERN in .env instead, e.g. CFA for the multiphase CFA-2 scans.",
    ),
    aortic_model: Optional[str] = typer.Option(
        None, help="Trained aortic run folder name or a unique part of it; default: the latest aortic run."
    ),
    mitral_model: Optional[str] = typer.Option(
        None, help="Trained mitral run folder name or a unique part of it; default: the latest mitral run."
    ),
    output: Optional[str] = typer.Option(
        None, help="Working folder for the planes, crops and predictions; default <VALVE_DATA_DIR>/classify/<run>."
    ),
    limit: int = typer.Option(0, help="Only classify the first N scans (0 classifies all)."),
    scans_option: Optional[str] = typer.Option(
        None,
        "--scans",
        help="Only these scan ids, or every scan of a patient id (<id>_*, e.g. CFA-2_0012); comma-separated or a "
        "file with one per line. Without --run the run is named <default run>_scans.",
    ),
    workers: int = typer.Option(
        min(8, os.cpu_count() or 1), min=1, help="Parallel processes for the valve planes and crops (~1 GB RAM each)."
    ),
    parallel_inference: bool = typer.Option(
        True, "--parallel-inference/--sequential-inference", help="Run the GloViTa inference of the valves at once."
    ),
    batch_size: int = typer.Option(
        INFER_BATCH_SIZE, min=1, help="Scans per inference batch; lower it if the GPU runs out of memory."
    ),
    loader_workers: int = typer.Option(4, min=0, help="GloViTa data loader processes per valve during inference."),
    pipeline: Optional[str] = typer.Option(
        None,
        "--pipeline",
        help="Classify the linked scans of this dataset (CGPS1 or CGPS10) in df/CGPS1_CGPS10_links.csv, each from the "
        "image and segmentation its LVM thickness run recorded in done.json, instead of an images folder; the run is "
        "named <dataset>_linked.",
    ),
) -> None:
    """Classify the aortic and mitral valve as open or closed in every scan of a dataset with trained runs.

    Per scan the valve planes are located from the segmentation and the crops of both valves exported, in parallel
    processes; then the ensemble of the fold models of each valve's run is applied. Writes ``<run>.csv`` with one row
    per scan and a column per valve, its summary and ``failed.csv`` to ``results/classify/<run>/`` of the side
    project (``VALVE_RESULTS_DIR``). Planes, crops and predictions are kept in the working folder in the data folder,
    so a rerun skips the scans already done.
    """
    import valve_planes

    paths = load_paths()
    chosen = {valve.value for valve in valves} if valves else {valve.value for valve in Valve}
    valve_names = [valve.value for valve in Valve if valve.value in chosen]
    scans_suffix = "_scans" if scans_option else ""
    skipped: dict[str, str] = {}
    if pipeline:
        if images or segmentations or image_pattern or segmentation_pattern or env_prefix:
            console.print(
                "[red]--pipeline takes the images and segmentations from the pipeline runs; leave out "
                "--images, --segmentations, their patterns and --env-prefix.[/red]"
            )
            raise typer.Exit(1)
        scans, segmentation_paths, skipped, links_path, pipeline_dir = pipeline_scans(pipeline)
        source = {"links": str(links_path), "pipeline_run": str(pipeline_dir)}
        image_dir = links_path
        run_name = run or f"{pipeline}_linked{scans_suffix}"
    else:
        prefix = f"{env_prefix.upper()}_" if env_prefix else ""
        image_dir = input_folder(images, f"{prefix}IMAGE_FOLDER", "--images")
        segmentation_dir = input_folder(segmentations, f"{prefix}SEGMENTATION_FOLDER", "--segmentations")
        image_pattern = image_pattern or os.environ.get(f"{prefix}IMAGE_PATTERN") or "{id}.img.nii.gz"
        segmentation_pattern = (
            segmentation_pattern or os.environ.get(f"{prefix}SEGMENTATION_PATTERN") or "{id}.heart.nii.gz"
        )
        source = {
            "images": str(image_dir),
            "image_pattern": image_pattern,
            "segmentations": str(segmentation_dir),
            "segmentation_pattern": segmentation_pattern,
        }
        run_name = run or (env_prefix.upper() if env_prefix else image_dir.name) + scans_suffix
    out_dir = Path(output).expanduser() if output else paths.data_dir / "classify" / run_name
    model_names = {"aortic": aortic_model, "mitral": mitral_model}
    models = {valve: select_experiment(paths, valve, model_names[valve]) for valve in valve_names}
    for valve, model in models.items():
        if len(model.trained_folds) < model.n_folds:
            console.print(
                f"[red]Only {len(model.trained_folds)} of {model.n_folds} folds of the {valve} run {model.name} "
                "have a best checkpoint.[/red]"
            )
            raise typer.Exit(1)
    require(paths.python, "Set up GloViTa first (REMOTE_TRAINING.md, step 3).")

    if not pipeline:
        scans = valve_planes.find_scans(str(image_dir), image_pattern)
    if scans_option:
        scans, unmatched = select_scans(scans, read_scan_ids(scans_option))
        if unmatched:
            console.print(f"[yellow]No scan in {image_dir} for {', '.join(unmatched)}.[/yellow]")
    if limit > 0:
        scans = dict(list(scans.items())[:limit])
    results_dir = paths.classify_results(run_name)
    if skipped:
        results_dir.mkdir(parents=True, exist_ok=True)
        with open(results_dir / "skipped.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["scan_id", "reason"])
            writer.writerows(sorted(skipped.items()))
        console.print(f"[yellow]{len(skipped)} linked scans skipped; see {results_dir / 'skipped.csv'}.[/yellow]")
    if not scans:
        console.print(f"[red]No scans in {image_dir}{'' if pipeline else f' matching {image_pattern!r}'}.[/red]")
        raise typer.Exit(1)
    if pipeline:
        console.print(f"Run: {run_name}\nLinks: {links_path}, {len(scans)} {pipeline} scans")
        console.print(f"Images and segmentations: done.json in {pipeline_dir}")
    else:
        console.print(f"Run: {run_name}\nImages: {image_dir} ({image_pattern}), {len(scans)} scans")
        console.print(f"Segmentations: {segmentation_dir} ({segmentation_pattern})")
        segmentation_paths = {
            scan: valve_planes.resolve_segmentation(str(segmentation_dir), segmentation_pattern, scan) for scan in scans
        }
    console.print(f"Planes and crops: {out_dir}\nTables: {results_dir}")
    for valve, model in models.items():
        console.print(f"{valve.capitalize()} model: {model.name}")

    out_dir.mkdir(parents=True, exist_ok=True)
    exported = export_inference_crops(scans, segmentation_paths, out_dir, valve_names, workers, results_dir)
    empty = [valve for valve, scan_ids in exported.items() if not scan_ids]
    if empty:
        console.print(f"[red]No {' or '.join(empty)} crops could be made; see {results_dir / 'failed.csv'}.[/red]")
        raise typer.Exit(1)
    predictions = run_inference(paths, models, out_dir, parallel_inference, batch_size, loader_workers)

    rows = classification_rows(scans, predictions, segmentation_paths)
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{run_name}.csv"
    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "run": run_name,
        **source,
        "skipped": len(skipped),
        "models": {valve: str(model.path) for valve, model in models.items()},
        "counts": {valve: dict(Counter(row[valve] for row in rows)) for valve in valve_names},
        "created": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
    }
    (results_dir / f"{run_name}_summary.json").write_text(json.dumps(summary, indent=2))
    print_classification_counts(rows, valve_names, run_name)
    console.print(f"Classifications: {csv_path}")


@app.command()
def check() -> None:
    """Check the paths, GloViTa's environment and GPU, the pretrained weights and the crop datasets."""
    paths = load_paths()
    config = load_config()
    ok = True

    def report(passed: bool, message: str) -> None:
        nonlocal ok
        ok &= passed
        console.print(f"{'[green]OK  [/green]' if passed else '[red]FAIL[/red]'} {message}")

    report(paths.data_dir.is_dir(), f"VALVE_DATA_DIR  {paths.data_dir}")
    report(paths.glovita_dir.is_dir(), f"GLOVITA_DIR     {paths.glovita_dir}")
    report(paths.python.exists(), f"GloViTa Python  {paths.python}")
    if paths.python.exists():
        result = subprocess.run([str(paths.python), "-c", TORCH_CHECK], capture_output=True, text=True)
        if result.returncode == 0:
            torch_info = json.loads(result.stdout.strip().splitlines()[-1])
            report(torch_info["cuda"], f"torch {torch_info['version']}, CUDA GPU: {torch_info['device']}")
        else:
            report(False, f"torch cannot be imported:\n{result.stderr.strip().splitlines()[-1]}")
    for name, checkpoint in config["encoders"].items():
        report((paths.glovita_dir / checkpoint).exists(), f"{name} weights     {checkpoint}")
    for valve in Valve:
        crops_dir = paths.crops(valve.value)
        files = [crops_dir / name for name in ("dataset.json", "labels.json", "splits.json")]
        report(all(file.exists() for file in files), f"{valve.value} crops    {crops_dir}")
        if all(file.exists() for file in files):
            n_split_folds, n_folds = len(read_splits(crops_dir)), int(config["train"].get("cv_folds") or 1)
            report(n_split_folds >= n_folds, f"{valve.value} splits   {n_split_folds} fold(s), cv_folds {n_folds}")
            for fold in range(n_split_folds):
                counts = split_counts(crops_dir, fold)
                shown = SPLITS if fold == 0 else ("train", "val")
                summary = ", ".join(f"{split} {counts[split][0]} closed / {counts[split][1]} open" for split in shown)
                console.print(f"       fold {fold}: {summary}")
                if len(counts["val"]) < 2:
                    console.print(f"       [yellow]fold {fold} validates on one class only[/yellow]")
    if not ok:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
