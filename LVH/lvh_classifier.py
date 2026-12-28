#################################################################################################################################################
# This script classifies each CGPS10 (10-year follow-up) patient as having left ventricular hypertrophy (LVH) or not from the LV mass index
# (LVMI): the LV myocardial mass divided by the body surface area, LVMI = lvm_g / bsa_m2 in g/m^2, from main_statistics_df.py. CGPS10 is
# used as only its metadata has the height and weight for the BSA. A patient has LVH when the LVMI is above the threshold of their sex, by
# default 115 g/m^2 for men and 95 g/m^2 for women (ASE/EACVI 2015, Lang et al.). Patients without an LVMI (no BSA) or sex get no class.
# The linked subjects get the class of their CGPS10 scan in spaghetti_plot.py, the bullseye scripts and LMM.R.
# It reads <run folder>/statistics/statistics_patient_summary.csv, e.g. output/CGPS10_0mm/statistics/..., written by
# main_statistics_df.py, and saves one row per patient in <PROJECT_ROOT>/df/repeated_measures/CGPS10_LVH.csv and the number of patients
# per sex with and without LVH and without a class in CGPS10_LVH_counts.csv in the same folder. The figure
# <PROJECT_ROOT>/reports/figures/LVH/CGPS10_LVH_histogram.png has the histogram of the LVMI of women and of men with their threshold and
# the number of patients on each side, and the number of patients per sex in each class, also those without a class.
# e.g. uv run LVH/lvh_classifier.py --threshold-men 115 --threshold-women 95
#################################################################################################################################################

import os
import sys
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "measurements"))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from main_all_df import SEX_CODES  # noqa: E402
from pipeline import AORTA_EXCLUSION_MM, load_environment, run_output_dir  # noqa: E402
from spatio_temporal_myocardinal_changes_ct.plot_style import (  # noqa: E402
    FLAGGED_COLOR,
    FONT_SIZE,
    MISSING_COLOR,
    MUTED_COLOR,
    NORMAL_COLOR,
    apply_style,
    light,
)

apply_style()

LVH_DATASET = "CGPS10"
LVMI_COLUMN = "LVMI"
THRESHOLDS_G_M2 = {"male": 115.0, "female": 95.0}
PATIENT_SUMMARY = os.path.join("statistics", "statistics_patient_summary.csv")
LVH_FOLDER = os.path.join("df", "repeated_measures")
LVH_FILE = f"{LVH_DATASET}_LVH.csv"
COUNTS_FILE = f"{LVH_DATASET}_LVH_counts.csv"
FIGURE_FOLDER = os.path.join("reports", "figures", "LVH")
FIGURE_FILE = f"{LVH_DATASET}_LVH_histogram.png"
BIN_WIDTH_G_M2 = 5.0
SEXES = ["female", "male"]
SEX_TITLES = {"female": "Women", "male": "Men", "unknown": "Unknown"}
CLASS_STYLES = {
    "no_lvh": ("No LVH", light(NORMAL_COLOR), NORMAL_COLOR),
    "lvh": ("LVH", light(FLAGGED_COLOR), FLAGGED_COLOR),
    "no_information": ("No information (no LVMI or sex)", MISSING_COLOR, MUTED_COLOR),
}


def classify_lvh(patients: pd.DataFrame, thresholds: dict[str, float] | None = None) -> pd.DataFrame:
    """Classify each patient as LVH when the LV mass index is above the threshold of their sex.

    Args:
        patients: One row per patient with ``patient_id``, ``sex`` (0 = man, 1 = woman) and ``LVMI``.
        thresholds: Sex (``male``, ``female``) to the LV mass index in g/m^2 it must be above for LVH
            (default: ``THRESHOLDS_G_M2``).

    Returns:
        One row per patient with ``patient_id``, ``sex``, ``LVMI`` and ``LVH`` (``True``/``False``, missing
        if the patient has no LV mass index or sex).
    """
    thresholds = THRESHOLDS_G_M2 if thresholds is None else thresholds
    table = patients[["patient_id", "sex", LVMI_COLUMN]].drop_duplicates("patient_id").reset_index(drop=True)
    threshold = table["sex"].map({SEX_CODES[sex]: value for sex, value in thresholds.items()})
    known = table[LVMI_COLUMN].notna() & threshold.notna()
    table["LVH"] = pd.Series(pd.NA, index=table.index, dtype="boolean")
    table.loc[known, "LVH"] = table.loc[known, LVMI_COLUMN] > threshold[known]
    return table


def lvh_counts(table: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    """Number of patients with and without LVH and without a class, per sex and overall.

    Args:
        table: Output of ``classify_lvh``.
        thresholds: Sex (``male``, ``female``) to its LVMI threshold in g/m^2.

    Returns:
        One row per ``sex`` (``female``, ``male``, ``unknown`` and ``all``) with ``threshold_g_m2``, ``n``,
        ``no_lvh``, ``lvh`` and ``no_information`` (no LVMI or sex).
    """
    groups = {sex: table[table["sex"] == SEX_CODES[sex]] for sex in SEXES}
    groups["unknown"] = table[~table["sex"].isin(list(SEX_CODES.values()))]
    groups["all"] = table
    rows = [
        {
            "sex": sex,
            "threshold_g_m2": thresholds.get(sex, np.nan),
            "n": len(group),
            "no_lvh": int((~group["LVH"]).sum()),
            "lvh": int(group["LVH"].sum()),
            "no_information": int(group["LVH"].isna().sum()),
        }
        for sex, group in groups.items()
    ]
    return pd.DataFrame(rows)


def threshold_bins(threshold: float, low: float, high: float) -> np.ndarray:
    """Bin edges of width ``BIN_WIDTH_G_M2`` from below ``low`` to above ``high``, with the threshold as an edge.

    Args:
        threshold: LVMI threshold in g/m^2.
        low: Smallest value to cover.
        high: Largest value to cover.

    Returns:
        The bin edges, at least two bins on each side of the threshold.
    """
    below = max(np.ceil((threshold - low) / BIN_WIDTH_G_M2), 2)
    above = max(np.ceil((high - threshold) / BIN_WIDTH_G_M2), 2)
    return threshold + BIN_WIDTH_G_M2 * np.arange(-below, above + 1)


def plot_lvh(table: pd.DataFrame, counts: pd.DataFrame, thresholds: dict[str, float]) -> plt.Figure:
    """Histogram of the LVMI of women and of men with their threshold, and the number of patients per class.

    The bins are aligned on each sex's threshold, so every bar is either fully below it (no LVH) or above it (LVH), and
    the number of patients on each side is written next to the threshold. The 0.2% most extreme values are put in the
    outer bins. The last panel has the number of patients per sex without LVH, with LVH and without a class.

    Args:
        table: Output of ``classify_lvh``.
        counts: Output of ``lvh_counts``.
        thresholds: Sex (``male``, ``female``) to its LVMI threshold in g/m^2.

    Returns:
        The figure.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), width_ratios=[1, 1, 0.9], layout="constrained")
    axes[1].sharex(axes[0])
    axes[1].sharey(axes[0])
    counts = counts.set_index("sex")
    values = table[LVMI_COLUMN].dropna().to_numpy(dtype=float)
    low, high = np.percentile(values, [0.2, 99.8])

    ymax = 1
    for ax, sex in zip(axes[:2], SEXES):
        code = SEX_CODES[sex]
        threshold = thresholds[sex]
        bins = threshold_bins(threshold, low, high)
        group = table.loc[table["sex"] == code, LVMI_COLUMN].dropna().to_numpy(dtype=float)
        heights = np.histogram(np.clip(group, bins[0], bins[-1] - 1e-9), bins)[0]
        above = bins[:-1] >= threshold
        filled = heights > 0
        ax.bar(
            bins[:-1][filled],
            heights[filled],
            width=BIN_WIDTH_G_M2,
            align="edge",
            color=np.where(above, light(FLAGGED_COLOR), light(NORMAL_COLOR))[filled],
            edgecolor=np.where(above, FLAGGED_COLOR, NORMAL_COLOR)[filled],
            linewidth=0.8,
        )
        ax.axvline(threshold, color=MUTED_COLOR, linestyle="--", linewidth=1.2)
        transform = ax.get_xaxis_transform()
        offset = BIN_WIDTH_G_M2 / 2
        ax.text(
            threshold - offset,
            0.97,
            f"n = {counts.loc[sex, 'no_lvh']}",
            ha="right",
            va="top",
            transform=transform,
            fontsize=FONT_SIZE,
        )
        ax.text(
            threshold + offset,
            0.97,
            f"n = {counts.loc[sex, 'lvh']}",
            ha="left",
            va="top",
            transform=transform,
            fontsize=FONT_SIZE,
        )
        ax.set_xlabel(f"LVMI of {SEX_TITLES[sex].lower()} (g/m²)")
        ax.xaxis.set_major_locator(MultipleLocator(20))
        ax.grid(axis="y")
        ymax = max(ymax, heights.max(initial=0))
    axes[0].set_ylim(0, 1.25 * ymax)
    axes[0].set_ylabel("Patients")
    axes[1].tick_params(labelleft=False)

    ax = axes[2]
    sexes = [sex for sex in SEX_TITLES if sex != "unknown" or counts.loc["unknown", "n"] > 0]
    x = np.arange(len(sexes))
    width = 0.8 / len(CLASS_STYLES)
    for i, (column, (_, fill, edge)) in enumerate(CLASS_STYLES.items()):
        bars = ax.bar(
            x + (i - 1) * width,
            [counts.loc[sex, column] for sex in sexes],
            width,
            color=fill,
            edgecolor=edge,
            linewidth=0.8,
        )
        ax.bar_label(bars, padding=2, fontsize=FONT_SIZE)
    ax.set_xticks(x, [SEX_TITLES[sex] for sex in sexes])
    ax.set_ylim(0, 1.12 * max(counts.loc[sexes, list(CLASS_STYLES)].to_numpy().max(), 1))
    ax.set_xlabel("Sex")
    ax.set_ylabel("Patients")
    ax.grid(axis="y")

    handles = [Patch(facecolor=fill, edgecolor=edge, linewidth=0.8) for _, fill, edge in CLASS_STYLES.values()]
    handles.append(Line2D([], [], color=MUTED_COLOR, linestyle="--", linewidth=1.2))
    labels = [name for name, _, _ in CLASS_STYLES.values()]
    labels.append(f"Threshold: {thresholds['female']:g} g/m² (women), {thresholds['male']:g} g/m² (men)")
    fig.legend(handles, labels, loc="outside lower center", ncol=len(handles), frameon=False)
    return fig


if __name__ == "__main__":
    root, _ = load_environment()

    parser = argparse.ArgumentParser(description="Classify the CGPS10 patients as LVH from the LV mass index.")
    parser.add_argument(
        "--threshold-men",
        type=float,
        default=THRESHOLDS_G_M2["male"],
        help=f"LVH when a man's LV mass index (g/m^2) is above this (default: {THRESHOLDS_G_M2['male']}).",
    )
    parser.add_argument(
        "--threshold-women",
        type=float,
        default=THRESHOLDS_G_M2["female"],
        help=f"LVH when a woman's LV mass index (g/m^2) is above this (default: {THRESHOLDS_G_M2['female']}).",
    )
    parser.add_argument(
        "--aorta-exclusion-mm",
        type=float,
        default=AORTA_EXCLUSION_MM,
        help=f"Aortic exclusion distance of the run (default: {AORTA_EXCLUSION_MM}).",
    )
    parser.add_argument(
        "--output-dir", default=None, help="Parent of the run folders (default: <PROJECT_ROOT>/output)."
    )
    args = parser.parse_args()

    run_folder = Path(run_output_dir(root, LVH_DATASET, args.aorta_exclusion_mm, args.output_dir))
    summary_csv = run_folder / PATIENT_SUMMARY
    if not summary_csv.is_file():
        raise SystemExit(
            f"Patient summary not found: {summary_csv}\nRun main_statistics_df.py for {LVH_DATASET} first."
        )
    print(f"{LVH_DATASET}: {summary_csv}")
    summary = pd.read_csv(summary_csv, dtype={"patient_id": str})
    if LVMI_COLUMN not in summary.columns:
        raise SystemExit(
            f"No {LVMI_COLUMN} in {summary_csv}.\n"
            f"Run measurements/main_statistics_df.py --dataset {LVH_DATASET} again to add it."
        )

    thresholds = {"male": args.threshold_men, "female": args.threshold_women}
    table = classify_lvh(summary, thresholds)
    counts = lvh_counts(table, thresholds)
    print(counts.to_string(index=False))

    output_folder = Path(root) / LVH_FOLDER
    output_folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_folder / LVH_FILE, index=False)
    counts.to_csv(output_folder / COUNTS_FILE, index=False)
    print(f"Tables saved to: {output_folder / LVH_FILE} and {output_folder / COUNTS_FILE}")

    if table[LVMI_COLUMN].notna().any():
        figure_folder = Path(root) / FIGURE_FOLDER
        figure_folder.mkdir(parents=True, exist_ok=True)
        figure = plot_lvh(table, counts, thresholds)
        figure.savefig(figure_folder / FIGURE_FILE)
        plt.close(figure)
        print(f"Figure saved to: {figure_folder / FIGURE_FILE}")
    else:
        print("[WARN] No patient has an LVMI, so no figure is made.")
