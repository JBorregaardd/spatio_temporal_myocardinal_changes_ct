#################################################################################################################################################
# This script draws a scatter plot correlation matrix of the patient summary features of the subjects linked between CGPS1 and CGPS10:
# age, BSA, maximum and average wall thickness, MadWT, SLR, LV mass, LV blood pool volume and sphericity index. The diagonal names each
# feature (short name and unit), the lower triangle has the scatter plot of each pair (one point per subject, with the least-squares
# line; no ticks, as the matrix is made at page width) and the upper triangle one dot per pair, whose area grows with the absolute Pearson
# correlation and whose colour gives its sign and size (DIVERGING_CMAP: blue negative, vermilion positive), with r written on it.
# Each correlation uses the subjects with both values (pairwise complete observations).
# It reads <PROJECT_ROOT>/df/repeated_measures/deltas.csv, made by repeated_measures/deltas.py, and makes one figure per set: the values at
# CGPS1, at CGPS10 and the change (CGPS10 - CGPS1). The figures are saved in
# <PROJECT_ROOT>/reports/figures/repeated_measures/scatter_correlation_<set>.png and r, p and n of every pair in
# <PROJECT_ROOT>/df/repeated_measures/scatter_correlation_<set>.csv.
# Short names: MaxWT and AvgWT maximum and average wall thickness, LVM LV mass, LVV LV blood pool volume, SI sphericity index.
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
from matplotlib.patches import Circle  # noqa: E402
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
    BACKGROUND,
    DIVERGING_CMAP,
    MUTED_COLOR,
    PAGE_WIDTH_INCHES,
    PALETTE,
    TEXT_COLOR,
    apply_style,
)

FEATURES = {
    "age": "Age\n(years)",
    "bsa_m2": "BSA\n(m²)",
    "lvm_max_thickness_mm": "MaxWT\n(mm)",
    "lvm_average_thickness_mm": "AvgWT\n(mm)",
    "MadWT_mm": "MadWT\n(mm)",
    "SLR": "SLR",
    "lvm_g": "LVM\n(g)",
    "lv_blood_pool_volume_ml": "LVV\n(mL)",
    "Sphericity_index": "SI",
}
SETS = {"CGPS1": "{}_CGPS1", "CGPS10": "{}_CGPS10", "delta": "delta_{}"}
FIGURE_FOLDER = os.path.join("reports", "figures", "repeated_measures")
OUTPUT_NAME = "scatter_correlation"
FIGURE_SIZE = (PAGE_WIDTH_INCHES, PAGE_WIDTH_INCHES)
MAX_DOT_RADIUS = 0.48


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


def correlation_label(r: float) -> str:
    """The correlation written on its dot, with two decimals and without the leading zero (e.g. -.17)."""
    return f"{r:.2f}".replace("0.", ".", 1)


def draw_dot(ax: plt.Axes, r: float, norm: Normalize) -> None:
    """Draw the correlation of a pair as a dot whose area grows with |r| and whose colour gives r, with r on it.

    Args:
        ax: Axis of the upper-triangle cell.
        r: Pearson correlation, or NaN when it could not be computed.
        norm: Colour normalisation from -1 to 1.
    """
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    if not np.isfinite(r):
        ax.text(0.5, 0.5, "–", ha="center", va="center")
        return
    ax.add_patch(Circle((0.5, 0.5), MAX_DOT_RADIUS * np.sqrt(abs(r)), color=DIVERGING_CMAP(norm(r)), linewidth=0))
    ax.text(0.5, 0.5, correlation_label(r), ha="center", va="center", color=BACKGROUND if abs(r) >= 0.5 else TEXT_COLOR)


def draw_scatter(ax: plt.Axes, values: pd.DataFrame, feature_x: str, feature_y: str) -> None:
    """Draw the scatter plot of a pair of features with its least-squares line, without ticks.

    Args:
        ax: Axis of the lower-triangle cell.
        values: One row per subject and one column per feature.
        feature_x: Feature on the x axis.
        feature_y: Feature on the y axis.
    """
    pair = values[[feature_x, feature_y]].dropna()
    limits_x = axis_limits(values[feature_x])
    ax.scatter(pair[feature_x], pair[feature_y], s=3, color=PALETTE[0], alpha=0.5, linewidths=0)
    if len(pair) > 2 and pair[feature_x].nunique() > 1:
        slope, intercept = np.polyfit(pair[feature_x], pair[feature_y], 1)
        line_x = np.array(limits_x)
        ax.plot(line_x, intercept + slope * line_x, color=MUTED_COLOR, linewidth=1)
    ax.set(xlim=limits_x, ylim=axis_limits(values[feature_y]), xticks=[], yticks=[])


def correlation_figure(values: pd.DataFrame, correlations: pd.DataFrame, labels: dict[str, str]) -> plt.Figure:
    """Scatter plot correlation matrix: names on, scatter plots below and correlation dots above the diagonal.

    Args:
        values: One row per subject and one column per feature.
        correlations: Table from ``pairwise_pearson`` of the same values.
        labels: Short name and unit of each feature, written on the diagonal.

    Returns:
        The figure, made at the page width so the style's font sizes are the printed sizes.
    """
    features = list(values.columns)
    n = len(features)
    lookup = {}
    for row in correlations.itertuples():
        lookup[(row.feature_x, row.feature_y)] = lookup[(row.feature_y, row.feature_x)] = row.r
    norm = Normalize(-1, 1)

    figure, axes = plt.subplots(n, n, figsize=FIGURE_SIZE, layout="constrained")
    figure.get_layout_engine().set(wspace=0, hspace=0, w_pad=0.01, h_pad=0.01)
    for i, feature_y in enumerate(features):
        for j, feature_x in enumerate(features):
            ax = axes[i, j]
            if i < j:
                draw_dot(ax, lookup.get((feature_x, feature_y), np.nan), norm)
            elif i == j:
                ax.set_axis_off()
                text = labels[feature_x] if values[feature_x].notna().any() else f"{labels[feature_x]}\nno data"
                ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, fontweight="bold")
            else:
                draw_scatter(ax, values, feature_x, feature_y)

    colorbar = figure.colorbar(
        ScalarMappable(norm, DIVERGING_CMAP), ax=axes, location="right", shrink=0.6, aspect=25, pad=0.02
    )
    colorbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    colorbar.set_label("Pearson correlation coefficient r")
    colorbar.outline.set_visible(False)

    handles = [
        Line2D([], [], marker="o", linestyle="", color=PALETTE[0], alpha=0.5, markersize=5, label="Subject"),
        Line2D([], [], color=MUTED_COLOR, linewidth=1, label="Least-squares line"),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=DIVERGING_CMAP(norm(0.5)),
            markersize=12,
            label="r (dot area ∝ |r|)",
        ),
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        ncol=len(handles),
        handletextpad=0.3,
        columnspacing=1,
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
        labels = FEATURES if set_name != "delta" else {key: f"Δ{label}" for key, label in FEATURES.items()}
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
