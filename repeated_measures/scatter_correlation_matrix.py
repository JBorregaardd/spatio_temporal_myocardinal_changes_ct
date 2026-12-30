#################################################################################################################################################
# This script draws a scatter plot correlation matrix of the patient summary features of the subjects linked between CGPS1 and CGPS10:
# age, BSA, maximum and average wall thickness, MadWT, SLR, LV mass, LV blood pool volume and sphericity index. The lower triangle has the
# scatter plot of each pair of features (one point per subject, with the least-squares line), the diagonal the histogram of each feature
# and the upper triangle one dot per pair, whose area grows with the absolute Pearson correlation and whose colour gives its sign and size
# (DIVERGING_CMAP: blue negative, vermilion positive). Each correlation uses the subjects with both values (pairwise complete observations).
# It reads <PROJECT_ROOT>/df/repeated_measures/deltas.csv, made by repeated_measures/deltas.py, and makes one figure per set: the values at
# CGPS1, at CGPS10 and the change (CGPS10 - CGPS1). The figures are saved in
# <PROJECT_ROOT>/reports/figures/repeated_measures/scatter_correlation_<set>.png and r, p and n of every pair in
# <PROJECT_ROOT>/df/repeated_measures/scatter_correlation_<set>.csv.
# e.g. uv run repeated_measures/scatter_correlation_matrix.py   (or --sets CGPS10)
#################################################################################################################################################

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from scipy import stats  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVH"))
sys.path.insert(0, os.path.join(REPO_ROOT, "repeated_measures"))

from deltas import DELTAS_FILE  # noqa: E402
from lvh_classifier import LVH_FOLDER  # noqa: E402
from pipeline import load_environment  # noqa: E402
from spatio_temporal_myocardinal_changes_ct.plot_style import (  # noqa: E402
    DIVERGING_CMAP,
    FONT_SIZE,
    LABEL_SIZE,
    LEGEND_SIZE,
    MUTED_COLOR,
    PALETTE,
    TEXT_COLOR,
    apply_style,
    light,
)

FEATURES = {
    "age": "Age\n(years)",
    "bsa_m2": "BSA\n(m²)",
    "lvm_max_thickness_mm": "Max thickness\n(mm)",
    "lvm_average_thickness_mm": "Average\nthickness (mm)",
    "MadWT_mm": "MadWT\n(mm)",
    "SLR": "SLR",
    "lvm_g": "LV mass\n(g)",
    "lv_blood_pool_volume_ml": "LV blood pool\nvolume (mL)",
    "Sphericity_index": "Sphericity\nindex",
}
SETS = {"CGPS1": "{}_CGPS1", "CGPS10": "{}_CGPS10", "delta": "delta_{}"}
FIGURE_FOLDER = os.path.join("reports", "figures", "repeated_measures")
OUTPUT_NAME = "scatter_correlation"
PANEL_INCHES = 1.7
MAX_DOT_POINTS = 0.8 * PANEL_INCHES * 72


def set_values(table: pd.DataFrame, set_name: str, features: list[str]) -> pd.DataFrame:
    """The feature values of one set, one column per feature named without the set's prefix or suffix.

    Args:
        table: Table from ``repeated_measures/deltas.py``.
        set_name: ``CGPS1``, ``CGPS10`` or ``delta``.
        features: Feature names without prefix or suffix.

    Returns:
        One row per subject and one column per feature.
    """
    columns = {SETS[set_name].format(feature): feature for feature in features}
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise SystemExit(f"Columns {missing} not in the deltas table. Rerun repeated_measures/deltas.py.")
    return table[list(columns)].rename(columns=columns).apply(pd.to_numeric, errors="coerce")


def pairwise_pearson(values: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation, p-value and number of subjects of every pair of features (pairwise complete).

    Args:
        values: One row per subject and one column per feature.

    Returns:
        One row per pair (``feature_x`` before ``feature_y`` in the column order) with ``r``, ``p`` and ``n``.
    """
    rows = []
    columns = list(values.columns)
    for i, feature_x in enumerate(columns):
        for feature_y in columns[i + 1 :]:
            pair = values[[feature_x, feature_y]].dropna()
            r, p = np.nan, np.nan
            if len(pair) > 2 and pair[feature_x].nunique() > 1 and pair[feature_y].nunique() > 1:
                r, p = stats.pearsonr(pair[feature_x], pair[feature_y])
            rows.append({"feature_x": feature_x, "feature_y": feature_y, "r": r, "p": p, "n": len(pair)})
    return pd.DataFrame(rows)


def axis_limits(values: pd.Series, padding: float = 0.05) -> tuple[float, float]:
    """Axis range of a feature: its range with a margin on both sides.

    Args:
        values: Values of the feature.
        padding: Margin as a share of the range.

    Returns:
        The lower and upper limit.
    """
    low, high = values.min(), values.max()
    if not np.isfinite(low) or not np.isfinite(high):
        return 0.0, 1.0
    margin = (high - low) * padding or abs(low) * padding or 1.0
    return low - margin, high + margin


def round_ticks(limits: tuple[float, float]) -> np.ndarray:
    """At most four round tick values (multiples of 1, 2, 5 or 10) within the limits.

    Args:
        limits: Lower and upper axis limit.

    Returns:
        The tick values.
    """
    ticks = MaxNLocator(nbins=3, steps=[1, 2, 5, 10]).tick_values(*limits)
    return ticks[(ticks >= limits[0]) & (ticks <= limits[1])]


def correlation_figure(values: pd.DataFrame, correlations: pd.DataFrame, labels: dict[str, str]) -> plt.Figure:
    """Scatter plot correlation matrix: scatter plots below, histograms on and correlation dots above the diagonal.

    Args:
        values: One row per subject and one column per feature.
        correlations: Table from ``pairwise_pearson`` of the same values.
        labels: Axis label of each feature.

    Returns:
        The figure.
    """
    features = list(values.columns)
    n = len(features)
    lookup = {}
    for row in correlations.itertuples():
        lookup[(row.feature_x, row.feature_y)] = lookup[(row.feature_y, row.feature_x)] = row.r
    limits = {feature: axis_limits(values[feature]) for feature in features}
    ticks = {feature: round_ticks(limits[feature]) for feature in features}
    norm = Normalize(-1, 1)

    figure, axes = plt.subplots(n, n, figsize=(PANEL_INCHES * n, PANEL_INCHES * n), layout="constrained")
    for i, feature_y in enumerate(features):
        for j, feature_x in enumerate(features):
            ax = axes[i, j]
            if i < j:
                ax.set_axis_off()
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                r = lookup.get((feature_x, feature_y), np.nan)
                if np.isfinite(r):
                    ax.scatter(0.5, 0.5, s=abs(r) * MAX_DOT_POINTS**2, color=DIVERGING_CMAP(norm(r)), linewidths=0)
                    ax.text(
                        0.5,
                        0.5,
                        f"{r:.2f}".replace("-0.", "-.").replace("0.", "."),
                        ha="center",
                        va="center",
                        fontsize=FONT_SIZE,
                        color="white" if abs(r) >= 0.5 else TEXT_COLOR,
                    )
                continue
            if values[feature_x].notna().sum() == 0 or values[feature_y].notna().sum() == 0:
                ax.set_xticks([])
                ax.set_yticks([])
                if i == j:
                    ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=FONT_SIZE, transform=ax.transAxes)
                if i == n - 1:
                    ax.set_xlabel(labels[feature_x])
                if j == 0:
                    ax.set_ylabel(labels[feature_y])
                continue
            if i == j:
                data = values[feature_x].dropna()
                ax.hist(
                    data, bins=20, range=limits[feature_x], color=light(PALETTE[0]), edgecolor=PALETTE[0], linewidth=0.6
                )
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
            else:
                pair = values[[feature_x, feature_y]].dropna()
                ax.scatter(pair[feature_x], pair[feature_y], s=5, color=PALETTE[0], alpha=0.5, linewidths=0)
                if len(pair) > 2 and pair[feature_x].nunique() > 1:
                    slope, intercept = np.polyfit(pair[feature_x], pair[feature_y], 1)
                    line_x = np.array(limits[feature_x])
                    ax.plot(line_x, intercept + slope * line_x, color=MUTED_COLOR, linewidth=1.2)
                ax.set_ylim(limits[feature_y])
                ax.set_yticks(ticks[feature_y])
            ax.set_xlim(limits[feature_x])
            ax.set_xticks(ticks[feature_x])
            if i < n - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(labels[feature_x])
            if j > 0:
                ax.tick_params(labelleft=False)
            if j == 0:
                ax.set_ylabel(labels[feature_y])

    colorbar = figure.colorbar(
        ScalarMappable(norm, DIVERGING_CMAP), ax=axes, location="right", shrink=0.5, aspect=30, pad=0.02
    )
    colorbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    colorbar.set_label("Pearson correlation coefficient r", fontsize=LABEL_SIZE)
    colorbar.outline.set_visible(False)

    handles = [
        Line2D([], [], marker="o", linestyle="", color=PALETTE[0], alpha=0.5, markersize=5, label="Subject"),
        Line2D([], [], color=MUTED_COLOR, linewidth=1.2, label="Least-squares line"),
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            markerfacecolor=light(PALETTE[0]),
            markeredgecolor=PALETTE[0],
            markersize=10,
            label="Histogram",
        ),
    ]
    handles.append(
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=DIVERGING_CMAP(norm(0.5)),
            markersize=14,
            label="Pearson r (dot area ∝ |r|)",
        )
    )
    figure.legend(
        handles=handles,
        loc="outside lower center",
        ncol=len(handles),
        fontsize=LEGEND_SIZE,
        handletextpad=0.3,
        columnspacing=1.5,
    )
    return figure


if __name__ == "__main__":
    root, _ = load_environment()

    parser = argparse.ArgumentParser(description="Scatter plot correlation matrix of the patient summary features.")
    parser.add_argument(
        "--sets",
        nargs="+",
        choices=list(SETS),
        default=list(SETS),
        help="Values to correlate: at CGPS1, at CGPS10 and/or the change (default: all three).",
    )
    parser.add_argument(
        "--deltas", default=None, help=f"Deltas table (default: <PROJECT_ROOT>/{LVH_FOLDER}/{DELTAS_FILE})."
    )
    args = parser.parse_args()

    deltas_path = Path(args.deltas) if args.deltas else Path(root) / LVH_FOLDER / DELTAS_FILE
    if not deltas_path.is_file():
        raise SystemExit(f"Deltas not found: {deltas_path}\nRun repeated_measures/deltas.py first.")
    table = pd.read_csv(deltas_path)
    print(f"Read {len(table)} subjects from {deltas_path}")

    apply_style()
    table_folder = Path(root) / LVH_FOLDER
    figure_folder = Path(root) / FIGURE_FOLDER
    figure_folder.mkdir(parents=True, exist_ok=True)
    for set_name in args.sets:
        values = set_values(table, set_name, list(FEATURES))
        labels = FEATURES if set_name != "delta" else {key: f"Δ {label}" for key, label in FEATURES.items()}
        correlations = pairwise_pearson(values)
        print(f"\n{set_name}: subjects with a value per feature")
        print(values.notna().sum().to_string())

        table_path = table_folder / f"{OUTPUT_NAME}_{set_name}.csv"
        correlations.round(4).to_csv(table_path, index=False)
        print(f"Table saved to: {table_path}")

        figure = correlation_figure(values, correlations, labels)
        figure_path = figure_folder / f"{OUTPUT_NAME}_{set_name}.png"
        figure.savefig(figure_path)
        plt.close(figure)
        print(f"Figure saved to: {figure_path}")
