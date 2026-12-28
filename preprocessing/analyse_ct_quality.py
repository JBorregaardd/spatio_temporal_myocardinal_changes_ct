"""
Analyse the output of ct_quality_checks.py and decide which scans to exclude.

A scan is excluded only if it has both limited RV contrast (k >= K_THRESHOLD) and low image quality
(CNR < CNR_THRESHOLD).
The script prints how many scans each criterion excludes and saves histograms of k and CNR and a k-vs-CNR scatter
plot with the thresholds, the scatter plot alone as a separate figure, and a table with the exclusion flags.

Inputs and outputs:
    <PROJECT_ROOT>/df/preprocessing/<dataset>_ct_quality_exclusion.csv
    <PROJECT_ROOT>/reports/figures/preprocessing/<dataset>_ct_quality.png
    <PROJECT_ROOT>/reports/figures/preprocessing/<dataset>_ct_quality_exclusion.png

Examples:
    uv run preprocessing/analyse_ct_quality.py --dataset ImageCAS_1-200 --k-threshold 5 --cnr-threshold 6
    uv run preprocessing/analyse_ct_quality.py --dataset ImageCAS_1-200 --k-threshold 1 --k-only
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator, MultipleLocator  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from pipeline import load_environment  # noqa: E402
from spatio_temporal_myocardinal_changes_ct.plot_style import (  # noqa: E402
    ALL_COLOR,
    FLAGGED_COLOR,
    FONT_SIZE,
    MUTED_COLOR,
    NORMAL_COLOR,
    TEXT_COLOR,
    apply_style,
    light,
)

K_THRESHOLD = 1
CNR_THRESHOLD = 5.0

THRESHOLD_LINE = {"color": MUTED_COLOR, "linestyle": "--", "linewidth": 1.5}


def add_exclusion_flags(
    results: pd.DataFrame, k_threshold: int, cnr_threshold: float, k_only: bool = False
) -> pd.DataFrame:
    """Add a boolean column per exclusion criterion and one for the combined decision.

    Args:
        results: Output table of ct_quality_checks.py.
        k_threshold: Scans with k >= this value have limited RV contrast.
        cnr_threshold: Scans with CNR below this value have low image quality.
        k_only: Exclude on limited RV contrast alone and ignore CNR.

    Returns:
        Table with ``patient_id``, ``k``, ``cnr`` and the columns ``low_rv_contrast``, ``low_cnr`` and ``excluded``.
    """
    flagged = results[["patient_id", "k", "cnr"]].copy()
    flagged["low_rv_contrast"] = flagged["k"] >= k_threshold
    flagged["low_cnr"] = flagged["cnr"] < cnr_threshold
    if k_only:
        flagged["excluded"] = flagged["low_rv_contrast"]
    else:
        flagged["excluded"] = flagged["low_rv_contrast"] & flagged["low_cnr"]
    return flagged


def exclusion_summary(flagged: pd.DataFrame, k_only: bool = False) -> pd.DataFrame:
    """Number and percentage of scans per exclusion group.

    Args:
        flagged: Table from ``add_exclusion_flags``.
        k_only: Whether scans were excluded on limited RV contrast alone.

    Returns:
        One row per group with the columns ``n`` and ``percent``.
    """
    if k_only:
        groups = {
            "Low RV contrast (excluded)": flagged["excluded"],
            "Kept in total": ~flagged["excluded"],
        }
    else:
        groups = {
            "Low RV contrast only (kept)": flagged["low_rv_contrast"] & ~flagged["low_cnr"],
            "Low CNR only (kept)": flagged["low_cnr"] & ~flagged["low_rv_contrast"],
            "Both (excluded)": flagged["excluded"],
            "Kept in total": ~flagged["excluded"],
        }
    counts = pd.Series({name: int(mask.sum()) for name, mask in groups.items()}, name="n")
    return pd.DataFrame({"n": counts, "percent": (100 * counts / len(flagged)).round(1)})


def legend_below(ax: plt.Axes) -> None:
    """Legend of one panel, centred below its x label so it covers no data."""
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17))


def draw_exclusion_scatter(ax: plt.Axes, flagged: pd.DataFrame, k_threshold: int, cnr_threshold: float) -> None:
    """Scatter plot of k against CNR per scan, coloured by the exclusion decision, with the thresholds marked.

    The threshold lines are labelled next to the lines and the legend sits in the upper right corner.

    Args:
        ax: Axis to draw on.
        flagged: Table from ``add_exclusion_flags``.
        k_threshold: k threshold used for exclusion.
        cnr_threshold: CNR threshold used for exclusion.
    """
    for excluded, color, label in ((False, NORMAL_COLOR, "Kept"), (True, FLAGGED_COLOR, "Excluded")):
        group = flagged[flagged["excluded"] == excluded]
        ax.scatter(group["k"], group["cnr"], s=24, color=color, alpha=0.6, linewidths=0,
                   label=f"{label} (n = {len(group)})")
    ax.axvline(k_threshold, **THRESHOLD_LINE)
    ax.axhline(cnr_threshold, **THRESHOLD_LINE)
    text = {"fontsize": FONT_SIZE, "color": TEXT_COLOR}
    ax.text(k_threshold, 0.99, f" k = {k_threshold}", transform=ax.get_xaxis_transform(), ha="left", va="top", **text)
    ax.text(0.99, cnr_threshold, f"CNR = {cnr_threshold:g}", transform=ax.get_yaxis_transform(), ha="right",
            va="bottom", **text)
    ax.set(xlabel="k (of 100 t-tests)", ylabel="Contrast-to-noise ratio (CNR)")
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_locator(MaxNLocator(steps=[1, 2, 5, 10], integer=True))
    ax.legend(loc="upper right")


def plot_exclusion(flagged: pd.DataFrame, k_threshold: int, cnr_threshold: float, out_path: str) -> None:
    """Save the k-vs-CNR exclusion scatter plot on its own.

    Args:
        flagged: Table from ``add_exclusion_flags``.
        k_threshold: k threshold used for exclusion.
        cnr_threshold: CNR threshold used for exclusion.
        out_path: Path of the saved figure.
    """
    fig, ax = plt.subplots(figsize=(4.5, 4.5), layout="constrained")
    draw_exclusion_scatter(ax, flagged, k_threshold, cnr_threshold)
    fig.savefig(out_path)
    plt.close(fig)


def plot_quality(flagged: pd.DataFrame, k_threshold: int, cnr_threshold: float, out_path: str) -> None:
    """Histograms of k and CNR and a k-vs-CNR scatter plot, with the thresholds marked.

    Args:
        flagged: Table from ``add_exclusion_flags``.
        k_threshold: k threshold used for exclusion.
        cnr_threshold: CNR threshold used for exclusion.
        out_path: Path of the saved figure.
    """
    fig, (ax_k, ax_cnr, ax_scatter) = plt.subplots(1, 3, figsize=(15, 6), layout="constrained")
    bars = {"facecolor": light(ALL_COLOR), "edgecolor": ALL_COLOR, "linewidth": 1}

    k_bins = np.concatenate([[0, 1], np.arange(6, 102, 5)])
    n_zero = int((flagged["k"] == 0).sum())
    ax_k.hist(flagged["k"], bins=k_bins, label=f"All scans (n = {len(flagged)}; k = 0: {n_zero})", **bars)
    ax_k.axvline(k_threshold, label=f"k threshold ({k_threshold})", **THRESHOLD_LINE)
    ax_k.set(xlabel="k (of 100 t-tests, no RV–myocardium difference)", ylabel="Number of scans")
    ax_k.xaxis.set_major_locator(MultipleLocator(20))

    cnr_bins = np.arange(np.floor(flagged["cnr"].min()) - 1, np.ceil(flagged["cnr"].max()) + 0.5, 0.5)
    ax_cnr.hist(flagged["cnr"], bins=cnr_bins, label=f"All scans (n = {len(flagged)})", **bars)
    ax_cnr.axvline(cnr_threshold, label=f"CNR threshold ({cnr_threshold:g})", **THRESHOLD_LINE)
    ax_cnr.set(xlabel="CNR (aorta core vs myocardium)", ylabel="Number of scans")
    ax_cnr.xaxis.set_major_locator(MaxNLocator(steps=[1, 2, 5, 10], integer=True))

    for ax in (ax_k, ax_cnr):
        legend_below(ax)
    draw_exclusion_scatter(ax_scatter, flagged, k_threshold, cnr_threshold)
    fig.savefig(out_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Analyse RV contrast and CNR and choose which scans to exclude.")
    parser.add_argument("--dataset", required=True, help="Dataset name used when running ct_quality_checks.py.")
    parser.add_argument("--k-threshold", type=int, default=K_THRESHOLD,
                        help=f"Exclude scans with k >= this value (default: {K_THRESHOLD}).")
    parser.add_argument("--cnr-threshold", type=float, default=CNR_THRESHOLD,
                        help=f"Exclude scans with CNR below this value (default: {CNR_THRESHOLD:g}).")
    parser.add_argument("--k-only", action="store_true",
                        help="Exclude on k >= --k-threshold alone and ignore CNR. Outputs get a '_k_only' suffix.")
    return parser.parse_args()


def main() -> None:
    """Print the analysis and save the figure and exclusion table."""
    apply_style()
    args = parse_args()
    root, _ = load_environment()
    table_dir = os.path.join(root, "df", "preprocessing")
    figure_dir = os.path.join(root, "reports", "figures", "preprocessing")
    os.makedirs(figure_dir, exist_ok=True)

    results = pd.read_csv(os.path.join(table_dir, f"{args.dataset}_ct_quality.csv"), dtype={"patient_id": str})
    failed = results["error"].notna()
    if failed.any():
        print(f"Skipping {failed.sum()} failed patients: {', '.join(results.loc[failed, 'patient_id'])}")
    results = results[~failed].reset_index(drop=True)

    flagged = add_exclusion_flags(results, args.k_threshold, args.cnr_threshold, args.k_only)
    if args.k_only:
        rule = f"k >= {args.k_threshold}"
    else:
        rule = f"k >= {args.k_threshold} and CNR < {args.cnr_threshold:g}"
    suffix = "_k_only" if args.k_only else ""

    print(f"\n{len(results)} scans in {args.dataset}\n")
    print(results[["k", "cnr"]].describe().round(2).to_string())
    print(f"\nScans with k = 0: {(results['k'] == 0).sum()}")
    print(f"Scans with k >= {args.k_threshold}: {flagged['low_rv_contrast'].sum()}")
    print(f"Scans with CNR < {args.cnr_threshold:g}: {flagged['low_cnr'].sum()}")
    print(f"Scans to exclude ({rule}): {flagged['excluded'].sum()} of {len(flagged)}")

    print(f"\nExclusion with {rule}:")
    print(exclusion_summary(flagged, args.k_only).to_string())
    if args.k_only:
        print(f"\nExcluded patient IDs: {', '.join(flagged.loc[flagged['excluded'], 'patient_id'])}")

    table_path = os.path.join(table_dir, f"{args.dataset}_ct_quality_exclusion{suffix}.csv")
    flagged.to_csv(table_path, index=False)
    figure_path = os.path.join(figure_dir, f"{args.dataset}_ct_quality{suffix}.png")
    plot_quality(flagged, args.k_threshold, args.cnr_threshold, figure_path)
    exclusion_figure_path = os.path.join(figure_dir, f"{args.dataset}_ct_quality_exclusion{suffix}.png")
    plot_exclusion(flagged, args.k_threshold, args.cnr_threshold, exclusion_figure_path)
    print(f"\nExclusion table: {table_path}\nFigures: {figure_path}, {exclusion_figure_path}")


if __name__ == "__main__":
    main()
