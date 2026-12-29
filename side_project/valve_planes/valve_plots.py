"""Plots for the valve classifier runs: training curves, the test confusion matrix and a gallery of test scans.

Used by ``valve.py plots``. The figures follow the repository's plot style (``plot_style.py`` in ``<repo>/src``): no
titles, the style's fonts and sizes, the categorical ``PALETTE`` for the lines and ``SEQUENTIAL_CMAP`` for the
confusion matrix. The names below (``SERIES``, ``INK_MUTED``, ...) are kept for the other scripts of the side project.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from spatio_temporal_myocardinal_changes_ct.plot_style import (  # noqa: E402
    BACKGROUND,
    FLAGGED_COLOR,
    FONT_SIZE,
    GRID_COLOR,
    MUTED_COLOR,
    NORMAL_COLOR,
    PALETTE,
    SEQUENTIAL_CMAP,
    TEXT_COLOR,
    apply_style,
    light,  # noqa: F401
)

apply_style()

SURFACE = BACKGROUND
INK = TEXT_COLOR
INK_SECONDARY = TEXT_COLOR
INK_MUTED = MUTED_COLOR
GRID = GRID_COLOR
CRITICAL = FLAGGED_COLOR
GOOD = NORMAL_COLOR
SERIES = tuple(PALETTE[:3])
METRIC_NAMES = {"val_Balanced_Accuracy": "balanced accuracy", "val_AUROC": "AUROC", "val_F1": "F1 (macro)"}
VIEW_TITLES = ("en face", "long axis A (flow ↑)", "long axis B (flow ↑)")
CROP_WINDOW = (-0.75, 1.5)


@dataclass
class GalleryEntry:
    """One row of the scan gallery.

    Attributes:
        title: Text above the row (scan id, labels, probability).
        flag: Short status shown before the title, e.g. ``misclassified``; empty for none.
        flag_color: Colour of the status text.
        views: The labelling views, in ``VIEW_TITLES`` order; ``None`` for a missing PNG.
        crop_slices: Mid slices of the model input in the same orientation, or empty when the crop is not available.
    """

    title: str
    flag: str = ""
    flag_color: str = CRITICAL
    views: list[Optional[np.ndarray]] = field(default_factory=list)
    crop_slices: list[np.ndarray] = field(default_factory=list)


def plot_training_curves(history: dict[str, list[dict[str, Any]]], best_metric: str, out_path: Path) -> None:
    """Plot the loss and the validation metric that selects the checkpoint per epoch, with the best epoch marked.

    The two panels are side by side with one shared legend below them, so the legend takes no width from the curves.

    Args:
        history: Content of GloViTa's ``metrics.json`` (``{"train": [...], "val": [...]}``, one dict per epoch).
        best_metric: Validation metric that selects the best checkpoint, e.g. ``val_Balanced_Accuracy``.
        out_path: PNG file to write.
    """
    figure, (loss_axis, metric_axis) = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, layout="constrained")
    val_rows = history.get("val", [])
    best_rows = [row for row in val_rows if best_metric in row]
    curves = (
        (loss_axis, history.get("train", []), "train_loss", "Training", NORMAL_COLOR),
        (loss_axis, val_rows, "val_loss", "Validation", FLAGGED_COLOR),
        (metric_axis, best_rows, best_metric, "_nolegend_", FLAGGED_COLOR),
    )
    for axis, rows, key, name, color in curves:
        points = [(row["epoch"], row[key]) for row in rows if key in row]
        if points:
            axis.plot(*zip(*points), color=color, linewidth=2, label=name)
    if best_rows:
        epoch = max(best_rows, key=lambda row: row[best_metric])["epoch"]
        loss_axis.axvline(
            epoch, color=MUTED_COLOR, linewidth=1.5, linestyle="--", label=f"Best checkpoint (epoch {epoch})"
        )
        metric_axis.axvline(epoch, color=MUTED_COLOR, linewidth=1.5, linestyle="--")

    metric_name = METRIC_NAMES.get(best_metric, best_metric.removeprefix("val_").replace("_", " "))
    loss_axis.set_ylabel("Cross-entropy loss")
    loss_axis.set_ylim(bottom=0)
    metric_axis.set_ylabel(f"Validation {metric_name}")
    metric_axis.set_ylim(0, 1.02)
    for axis in (loss_axis, metric_axis):
        axis.set_xlabel("Epoch")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
        axis.grid(axis="y")
        axis.margins(x=0.02)
    handles, labels = loss_axis.get_legend_handles_labels()
    if handles:
        figure.legend(handles, labels, loc="outside lower center", ncols=len(handles))
    figure.savefig(out_path)
    plt.close(figure)


def plot_confusion_matrix(metrics: dict[str, Any], out_path: Path) -> None:
    """Plot the test confusion matrix with counts and the share of each true class.

    Args:
        metrics: Output of ``valve.compute_metrics`` (``confusion``, ``n`` and the metric values).
        out_path: PNG file to write.
    """
    true_names = list(metrics["confusion"])
    pred_names = list(metrics["confusion"][true_names[0]])
    counts = np.array([[metrics["confusion"][true][pred] for pred in pred_names] for true in true_names])
    shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)

    figure, axis = plt.subplots(figsize=(5.6, 5.6), layout="constrained")
    image = axis.imshow(shares, cmap=SEQUENTIAL_CMAP, vmin=0, vmax=1)
    for row in range(counts.shape[0]):
        for column in range(counts.shape[1]):
            color = BACKGROUND if shares[row, column] > 0.55 else TEXT_COLOR
            axis.text(column, row - 0.08, str(counts[row, column]), ha="center", va="center", fontsize=20,
                      fontweight="bold", color=color)  # fmt: skip
            axis.text(column, row + 0.2, f"{shares[row, column]:.0%} of true {true_names[row].split()[-1]}",
                      ha="center", va="center", fontsize=FONT_SIZE, color=color)  # fmt: skip
    axis.set_xticks(range(len(pred_names)), [name.split()[-1].capitalize() for name in pred_names])
    axis.set_yticks(range(len(true_names)), [name.split()[-1].capitalize() for name in true_names])
    axis.set_xlabel("Predicted state")
    axis.set_ylabel("True state (manual label)")
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_xticks(np.arange(-0.5, len(pred_names)), minor=True)
    axis.set_yticks(np.arange(-0.5, len(true_names)), minor=True)
    axis.grid(which="minor", color=BACKGROUND, linewidth=3)
    axis.tick_params(which="minor", length=0)
    colorbar = figure.colorbar(image, ax=axis, orientation="horizontal", shrink=0.8, aspect=30)
    colorbar.set_label("Share of the true state")
    figure.savefig(out_path)
    plt.close(figure)


def crop_mid_slices(crop: np.ndarray) -> list[np.ndarray]:
    """Return the three central slices of a crop, oriented like the labelling views.

    Args:
        crop: Crop of shape (1, u, v, normal) or (u, v, normal).

    Returns:
        En face (u across, v up), long axis A (u across, normal up) and long axis B (v across, normal up), each
        transposed so that it is shown with ``origin="lower"``.
    """
    volume = crop[0] if crop.ndim == 4 else crop
    mid_u, mid_v, mid_n = (size // 2 for size in volume.shape)
    return [volume[:, :, mid_n].T, volume[:, mid_v, :].T, volume[mid_u, :, :].T]


def plot_scan_gallery(entries: list[GalleryEntry], out_path: Path) -> None:
    """Plot one row per scan with the three labelling views and, when available, the model input.

    The view of each column is written above the first row; above every row are its status and description.

    Args:
        entries: Rows to plot.
        out_path: PNG file to write.
    """
    with_crops = any(entry.crop_slices for entry in entries)
    columns = 6 if with_crops else 3
    row_height, header_height = 2.9, 0.9
    height = row_height * len(entries) + header_height
    figure, axes = plt.subplots(len(entries), columns, figsize=(2.6 * columns + 0.4, height), squeeze=False)
    figure.subplots_adjust(
        left=0.02, right=0.98, top=1 - header_height / height, bottom=0.15 / height, wspace=0.06, hspace=0.45
    )
    renderer = figure.canvas.get_renderer()
    for row_index, entry in enumerate(entries):
        top = axes[row_index, 0].get_position().y1 + (0.62 if row_index == 0 else 0.1) / height
        flag = figure.text(0.02, top, entry.flag, color=entry.flag_color, fontweight="bold", va="bottom")
        offset = flag.get_window_extent(renderer).width / figure.bbox.width + (0.008 if entry.flag else 0)
        figure.text(0.02 + offset, top, entry.title, color=TEXT_COLOR, va="bottom")
        images = [(view, None, "upper") for view in entry.views]
        images += [(crop_slice, CROP_WINDOW, "lower") for crop_slice in entry.crop_slices]
        for column, axis in enumerate(axes[row_index]):
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if column < len(images) and images[column][0] is not None:
                image, window, origin = images[column]
                vmin, vmax = window if window else (None, None)
                axis.imshow(image, cmap="gray", vmin=vmin, vmax=vmax, origin=origin)
            else:
                axis.text(0.5, 0.5, "Not available", ha="center", va="center", color=MUTED_COLOR, fontsize=FONT_SIZE)
            if row_index == 0:
                prefix = "Labelling" if column < 3 else "Model input"
                axis.xaxis.set_label_position("top")
                axis.set_xlabel(f"{prefix}:\n{VIEW_TITLES[column % 3]}", fontsize=FONT_SIZE, labelpad=4)
    figure.savefig(out_path)
    plt.close(figure)
