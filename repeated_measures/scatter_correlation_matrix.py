#################################################################################################################################################
# This script draws, for the subjects linked between CGPS1 and CGPS10, the change (CGPS10 - CGPS1) of LV mass, MadWT and LV blood pool
# volume against what might explain it: age at CGPS1, BSA (only measured at CGPS10) and the sphericity index, maximum, median and MadWT
# wall thickness at CGPS1. The figure is one grid of 3 x 6 scatter plots (rows: the changes; columns: the explanatory variables), one
# point per subject coloured by sex, with the least-squares line of all subjects, a line at no change and the Pearson r. The change of
# MadWT against its own CGPS1 value is left out, as measurement error alone makes that correlation negative (regression to the mean).
# It reads <PROJECT_ROOT>/df/repeated_measures/deltas.csv, made by repeated_measures/deltas.py, and saves the figure in
# <PROJECT_ROOT>/reports/figures/repeated_measures/scatter_correlation.png and r and n of every panel in
# <PROJECT_ROOT>/df/repeated_measures/scatter_correlation.csv.
# Short names: LVM LV mass, LVV LV blood pool volume, SI sphericity index, MaxWT, MedWT and MadWT maximum, median and median absolute
# deviation of the wall thickness.
# e.g. uv run repeated_measures/scatter_correlation_matrix.py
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVH"))
sys.path.insert(0, os.path.join(REPO_ROOT, "repeated_measures"))

from deltas import DELTAS_FILE  # noqa: E402
from lvh_classifier import LVH_FOLDER  # noqa: E402
from pipeline import load_environment  # noqa: E402
from spatio_temporal_myocardinal_changes_ct.plot_style import (  # noqa: E402
    FONT_SIZE,
    MUTED_COLOR,
    PAGE_WIDTH_INCHES,
    PALETTE,
    TEXT_COLOR,
    apply_style,
)

PREDICTORS = {
    "age_CGPS1": "Age\n(years)",
    "bsa_m2_CGPS10": "BSA\n(m²)",
    "Sphericity_index_CGPS1": "SI",
    "lvm_max_thickness_mm_CGPS1": "MaxWT\n(mm)",
    "lvm_median_thickness_mm_CGPS1": "MedWT\n(mm)",
    "MadWT_mm_CGPS1": "MadWT\n(mm)",
}
OUTCOMES = {
    "delta_lvm_g": "ΔLVM\n(g)",
    "delta_MadWT_mm": "ΔMadWT\n(mm)",
    "delta_lv_blood_pool_volume_ml": "ΔLVV\n(mL)",
}
OWN_BASELINE = {("MadWT_mm_CGPS1", "delta_MadWT_mm")}
SEX_GROUPS = {1: ("Women", PALETTE[0]), 0: ("Men", PALETTE[1])}
TEXT_ROOM = 0.3
FIGURE_FOLDER = os.path.join("reports", "figures", "repeated_measures")
OUTPUT_NAME = "scatter_correlation"
FIGURE_SIZE = (PAGE_WIDTH_INCHES, 4.2)


def correlations(table: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of every outcome with every predictor, except an outcome with its own baseline.

    Args:
        table: Table from ``repeated_measures/deltas.py``.

    Returns:
        One row per panel with ``predictor``, ``outcome``, ``r`` and ``n`` (subjects with both values).
    """
    rows = []
    for outcome in OUTCOMES:
        for predictor in PREDICTORS:
            if (predictor, outcome) in OWN_BASELINE:
                continue
            pair = table[[predictor, outcome]].apply(pd.to_numeric, errors="coerce").dropna()
            r = np.nan
            if len(pair) > 2 and pair[predictor].nunique() > 1 and pair[outcome].nunique() > 1:
                r = float(np.corrcoef(pair[predictor], pair[outcome])[0, 1])
            rows.append({"predictor": predictor, "outcome": outcome, "r": r, "n": len(pair)})
    return pd.DataFrame(rows)


def axis_limits(values: pd.Series, padding: float = 0.05, top: float | None = None) -> tuple[float, float]:
    """Axis range of a variable: its range with a margin on both sides.

    Args:
        values: Values of the variable.
        padding: Margin as a share of the range.
        top: Margin above the range as a share of it, to leave room for text (default: ``padding``).

    Returns:
        The lower and upper limit.
    """
    values = pd.to_numeric(values, errors="coerce")
    low, high = values.min(), values.max()
    if not np.isfinite(low) or not np.isfinite(high):
        return 0.0, 1.0
    span = (high - low) or abs(low) or 1.0
    return low - span * padding, high + span * (padding if top is None else top)


def correlation_label(r: float) -> str:
    """The correlation written in a panel, with two decimals and without the leading zero (e.g. ``r = −.31``)."""
    if not np.isfinite(r):
        return "r = –"
    return f"r = {round(r, 2) + 0.0:.2f}".replace("0.", ".", 1).replace("-", "−")


def draw_panel(ax: plt.Axes, table: pd.DataFrame, predictor: str, outcome: str, label: str) -> None:
    """Draw one outcome against one predictor: subjects by sex, least-squares line, no-change line and r.

    Args:
        ax: Axis of the panel.
        table: Table from ``repeated_measures/deltas.py``.
        predictor: Column on the x axis.
        outcome: Column on the y axis.
        label: Correlation text written in the upper left corner.
    """
    ax.axhline(0, color=MUTED_COLOR, linestyle="--", linewidth=0.8, zorder=1)
    pair = table[[predictor, outcome, "sex"]].apply(pd.to_numeric, errors="coerce").dropna(subset=[predictor, outcome])
    for code, (_, color) in SEX_GROUPS.items():
        group = pair[pair["sex"] == code]
        ax.scatter(group[predictor], group[outcome], s=5, color=color, alpha=0.6, linewidths=0, zorder=2)
    unknown = pair[~pair["sex"].isin(list(SEX_GROUPS))]
    ax.scatter(unknown[predictor], unknown[outcome], s=5, color=MUTED_COLOR, alpha=0.6, linewidths=0, zorder=2)
    if len(pair) > 2 and pair[predictor].nunique() > 1:
        slope, intercept = np.polyfit(pair[predictor], pair[outcome], 1)
        line_x = np.array(ax.get_xlim())
        ax.plot(line_x, intercept + slope * line_x, color=TEXT_COLOR, linewidth=1.2, zorder=3)
    ax.text(0.04, 0.97, label, transform=ax.transAxes, ha="left", va="top", fontsize=FONT_SIZE)


def correlation_figure(table: pd.DataFrame, correlation_table: pd.DataFrame) -> plt.Figure:
    """One grid of scatter plots: the outcomes in the rows and the predictors in the columns.

    Args:
        table: Table from ``repeated_measures/deltas.py``.
        correlation_table: Table from ``correlations``.

    Returns:
        The figure, made at the page width so the style's font sizes are the printed sizes.
    """
    lookup = {(row.predictor, row.outcome): row.r for row in correlation_table.itertuples()}
    figure, axes = plt.subplots(len(OUTCOMES), len(PREDICTORS), figsize=FIGURE_SIZE, layout="constrained")
    for i, (outcome, outcome_label) in enumerate(OUTCOMES.items()):
        for j, (predictor, predictor_label) in enumerate(PREDICTORS.items()):
            ax = axes[i, j]
            ax.set(xlim=axis_limits(table[predictor]), ylim=axis_limits(table[outcome], top=TEXT_ROOM))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=2, steps=[1, 2, 5, 10]))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
            if (predictor, outcome) in OWN_BASELINE:
                ax.text(0.5, 0.5, "Own\nbaseline", transform=ax.transAxes, ha="center", va="center")
            else:
                draw_panel(ax, table, predictor, outcome, correlation_label(lookup[(predictor, outcome)]))
            ax.tick_params(labelbottom=i == len(OUTCOMES) - 1, labelleft=j == 0)
            if i == len(OUTCOMES) - 1:
                ax.set_xlabel(predictor_label)
            if j == 0:
                ax.set_ylabel(outcome_label)

    handles = [
        Line2D([], [], marker="o", linestyle="", color=color, alpha=0.6, markersize=5, label=name)
        for name, color in SEX_GROUPS.values()
    ]
    if not pd.to_numeric(table["sex"], errors="coerce").isin(list(SEX_GROUPS)).all():
        handles.append(Line2D([], [], marker="o", linestyle="", color=MUTED_COLOR, markersize=5, label="Sex unknown"))
    handles += [
        Line2D([], [], color=TEXT_COLOR, linewidth=1.2, label="Least-squares line"),
        Line2D([], [], color=MUTED_COLOR, linestyle="--", linewidth=0.8, label="No change"),
    ]
    figure.legend(handles=handles, loc="outside lower center", ncol=len(handles), handletextpad=0.3, columnspacing=1)
    return figure


if __name__ == "__main__":
    root, _ = load_environment()

    parser = argparse.ArgumentParser(
        description="Change of LV mass, MadWT and LV volume against age, BSA and CGPS1 values."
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
    missing = [column for column in ["sex", *PREDICTORS, *OUTCOMES] if column not in table.columns]
    if missing:
        raise SystemExit(
            f"Columns {missing} not in the deltas table. Rerun measurements/main_statistics_df.py for both datasets "
            "and then repeated_measures/deltas.py."
        )

    apply_style()
    correlation_table = correlations(table)
    print(correlation_table.round(3).to_string(index=False))

    table_folder = Path(root) / LVH_FOLDER
    table_path = table_folder / f"{OUTPUT_NAME}.csv"
    correlation_table.round(4).to_csv(table_path, index=False)
    print(f"Table saved to: {table_path}")

    figure_folder = Path(root) / FIGURE_FOLDER
    figure_folder.mkdir(parents=True, exist_ok=True)
    figure = correlation_figure(table, correlation_table)
    figure_path = figure_folder / f"{OUTPUT_NAME}.png"
    figure.savefig(figure_path)
    plt.close(figure)
    print(f"Figure saved to: {figure_path}")
