#################################################################################################################################################
# This script plots the mean LV wall thickness per AHA segment as bullseye plots for the CGPS10 subjects with a low and a normal EF
# (low_ef of cfa/apply_ef_calibration.py), for women and men separately.
# For each subject the per-segment thickness (default: the median of each segment) is read from the dataset's
# statistics_thickness_per_segment.csv of measurements/main_statistics_df.py and the segments are averaged per group.
# Figure 1, low_ef_bullseye_<statistic>.png: four bullseyes in one row, women with normal EF, women with low EF, men with normal EF and men
# with low EF, on one shared sequential colour scale (mm).
# Figure 2, low_ef_bullseye_<statistic>_difference.png: the relative difference 100 * (low - normal) / normal EF per segment (%) for
# women and men, on a shared,
# symmetric diverging colour scale; each segment is labelled with the difference and marked with * when the Mann-Whitney p-value,
# Holm-adjusted over the 16 segments of that sex, is below 0.05.
# The apex (segment 17) is greyed out, as in repeated_measures/bullseye/bullseye_segment_delta.py.
# Saves both figures and low_ef_bullseye_<statistic>.csv (n, mean and SD per group and segment, and the difference in mm and % with its
# p-values) in
# <PROJECT_ROOT>/df/cfa/<dataset>_ef/groups/.
# e.g. uv run cfa/low_ef_bullseye.py
#      uv run cfa/low_ef_bullseye.py --statistic max_thickness
#################################################################################################################################################

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from scipy import stats  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for folder in (
    "LVM_thickness",
    "measurements",
    "repeated_measures",
    os.path.join("repeated_measures", "bullseye"),
    "cfa",
):
    sys.path.insert(0, os.path.join(REPO_ROOT, folder))

from apply_ef_calibration import normalize_id  # noqa: E402
from bullseye_segment_delta import SEGMENT_STATISTICS, WALL_SEGMENTS, draw_bullseye  # noqa: E402
from low_ef_groups import GROUPS, holm  # noqa: E402
from main_all_df import SEX_CODES  # noqa: E402
from pipeline import load_environment, run_output_dir  # noqa: E402
from spaghetti_plot import SEX_TITLES  # noqa: E402
from volume_curves import OUTPUT_FOLDER  # noqa: E402

STATISTICS = {
    "median_thickness": "median",
    "mean_thickness": "mean",
    "max_thickness": "maximum",
}
PANELS = [("female", "normal"), ("female", "low"), ("male", "normal"), ("male", "low")]
MEAN_CMAP = "Blues"
DIFFERENCE_CMAP = "RdBu_r"
ALPHA = 0.05


def segment_table(ef_path: Path, segments_path: Path, statistic: str) -> pd.DataFrame:
    """The segment thickness of every subject with its EF group and sex.

    Args:
        ef_path: ``ef.csv`` of ``apply_ef_calibration.py``, with ``patient_id``, ``sex`` and ``low_ef``.
        segments_path: ``statistics_thickness_per_segment.csv`` of ``main_statistics_df.py``.
        statistic: Column of the segment table to use.

    Returns:
        One row per subject and segment 1-16 with ``patient_id``, ``sex`` (``female`` or ``male``), ``group``
        (``low`` or ``normal``), ``segment`` and ``value``.
    """
    ef = pd.read_csv(ef_path, dtype={"patient_id": str})
    segments = pd.read_csv(segments_path, dtype={"patient_id": str})
    ef = ef.assign(
        key=ef["patient_id"].map(normalize_id),
        group=np.where(ef["low_ef"].astype(bool), "low", "normal"),
        sex=ef["sex"].map({code: name for name, code in SEX_CODES.items()}),
    )
    segments = segments.assign(key=segments["patient_id"].map(normalize_id))
    segments = segments[segments["segment"].isin(WALL_SEGMENTS)].rename(columns={statistic: "value"})
    table = ef[["key", "patient_id", "sex", "group"]].merge(segments[["key", "segment", "value"]], on="key")
    return table.dropna(subset=["sex", "value"]).drop(columns="key")


def group_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Mean thickness per sex, EF group and segment, and the difference low - normal EF per sex and segment.

    Args:
        table: Output of ``segment_table``.

    Returns:
        One row per sex and segment 1-16 with ``n_<group>``, ``mean_<group>``, ``sd_<group>`` for both EF groups,
        ``difference`` (mean low - mean normal, mm), ``difference_pct`` (100 * difference / mean normal), ``p_mannwhitney`` and ``p_mannwhitney_holm`` (Holm over the segments
        of the sex).
    """
    rows = []
    for sex in SEX_TITLES:
        block = []
        for segment in WALL_SEGMENTS:
            row = {"sex": sex, "segment": segment}
            values = {}
            for group in GROUPS:
                values[group] = table.loc[
                    (table["sex"] == sex) & (table["group"] == group) & (table["segment"] == segment), "value"
                ].to_numpy(dtype=float)
                row |= {
                    f"n_{group}": len(values[group]),
                    f"mean_{group}": values[group].mean() if len(values[group]) else np.nan,
                    f"sd_{group}": values[group].std(ddof=1) if len(values[group]) > 1 else np.nan,
                }
            row["difference"] = row["mean_low"] - row["mean_normal"]
            row["difference_pct"] = 100 * row["difference"] / row["mean_normal"]
            row["p_mannwhitney"] = (
                stats.mannwhitneyu(values["low"], values["normal"]).pvalue
                if len(values["low"]) > 1 and len(values["normal"]) > 1
                else np.nan
            )
            block.append(row)
        block = pd.DataFrame(block)
        block["p_mannwhitney_holm"] = holm(block["p_mannwhitney"])
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


def mean_figure(summary: pd.DataFrame, statistic: str, dataset: str) -> plt.Figure:
    """Four bullseyes of the mean segment thickness: women and men, each with normal and low EF.

    Args:
        summary: Output of ``group_summary``.
        statistic: Segment statistic, a key of ``STATISTICS``.
        dataset: Dataset name for the title.

    Returns:
        The figure.
    """
    means = summary[[f"mean_{group}" for group in GROUPS]].to_numpy(dtype=float)
    norm = Normalize(vmin=np.floor(np.nanmin(means)), vmax=np.ceil(np.nanmax(means)))
    fig, axes = plt.subplots(
        1, len(PANELS), figsize=(4.6 * len(PANELS), 5.6), subplot_kw=dict(polar=True), layout="constrained"
    )
    for ax, (sex, group) in zip(axes, PANELS):
        rows = summary[summary["sex"] == sex].set_index("segment").reindex(WALL_SEGMENTS)
        n = int(rows[f"n_{group}"].max()) if rows[f"n_{group}"].notna().any() else 0
        draw_bullseye(
            ax,
            rows[f"mean_{group}"].to_numpy(dtype=float),
            norm,
            MEAN_CMAP,
            f"{SEX_TITLES[sex]}, {group} EF\n(n = {n})",
            label_format="{:.1f}",
        )
    colorbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=MEAN_CMAP), ax=axes, orientation="horizontal", shrink=0.4, aspect=40, pad=0.04
    )
    colorbar.set_label(f"Mean of the segment {STATISTICS[statistic]} wall thickness (mm)")
    fig.suptitle(f"{dataset}: LV wall thickness per AHA segment, low vs normal EF", fontsize=15)
    return fig


def difference_figure(summary: pd.DataFrame, statistic: str, dataset: str) -> plt.Figure:
    """Two bullseyes of the relative difference low - normal EF of the mean segment thickness (%), women and men.

    Args:
        summary: Output of ``group_summary``.
        statistic: Segment statistic, a key of ``STATISTICS``.
        dataset: Dataset name for the title.

    Returns:
        The figure.
    """
    vmax = float(np.nanmax(np.abs(summary["difference_pct"]))) if summary["difference_pct"].notna().any() else 1.0
    vmax = max(vmax, 1.0)
    norm = Normalize(vmin=-vmax, vmax=vmax)
    sexes = list(SEX_TITLES)[::-1]
    fig, axes = plt.subplots(
        1, len(sexes), figsize=(4.6 * len(sexes), 5.8), subplot_kw=dict(polar=True), layout="constrained"
    )
    for ax, sex in zip(axes, sexes):
        rows = summary[summary["sex"] == sex].set_index("segment").reindex(WALL_SEGMENTS)
        values = rows["difference_pct"].to_numpy(dtype=float)
        draw_bullseye(
            ax,
            values,
            norm,
            DIFFERENCE_CMAP,
            f"{SEX_TITLES[sex]}\n(low EF n = {int(rows['n_low'].max())}, normal n = {int(rows['n_normal'].max())})",
            label_format="{:+.1f}%",
        )
        significant = rows["p_mannwhitney_holm"].to_numpy(dtype=float) < ALPHA
        for text, star in zip(ax.texts, significant):
            if star:
                text.set_text(f"{text.get_text()}*")
    colorbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=DIFFERENCE_CMAP),
        ax=axes,
        orientation="horizontal",
        shrink=0.6,
        aspect=30,
        pad=0.04,
    )
    colorbar.set_label(f"(Low − normal EF) / normal EF, segment {STATISTICS[statistic]} thickness (%)")
    fig.suptitle(
        f"{dataset}: relative difference in wall thickness, low vs normal EF\n"
        f"(* Mann-Whitney p < {ALPHA:g}, Holm-adjusted over the 16 segments)",
        fontsize=13,
    )
    return fig


if __name__ == "__main__":
    root, _ = load_environment()

    parser = argparse.ArgumentParser(
        description="Bullseyes of the segment wall thickness of low- and normal-EF subjects."
    )
    parser.add_argument(
        "--dataset", default="CGPS10", help="Dataset of the EF table and pipeline run (default: CGPS10)."
    )
    parser.add_argument(
        "--aorta-exclusion-mm", type=float, default=0.0, help="Run of the segment statistics (default: 0)."
    )
    parser.add_argument(
        "--statistic",
        default="median_thickness",
        choices=list(STATISTICS),
        help="Segment statistic to average (default: median_thickness).",
    )
    args = parser.parse_args()

    ef_dir = Path(root) / OUTPUT_FOLDER / f"{args.dataset}_ef"
    ef_path = ef_dir / "ef.csv"
    segments_path = Path(run_output_dir(root, args.dataset, args.aorta_exclusion_mm, None)) / SEGMENT_STATISTICS
    for path, script in (
        (ef_path, "cfa/apply_ef_calibration.py"),
        (segments_path, "measurements/main_statistics_df.py"),
    ):
        if not path.is_file():
            raise SystemExit(f"{path} not found. Run {script} first.")

    table = segment_table(ef_path, segments_path, args.statistic)
    if table.empty:
        raise SystemExit("No subject of ef.csv has segment thickness; check that the patient ids match.")
    subjects = table.drop_duplicates("patient_id")
    print(f"{len(subjects)} subjects with segment thickness:")
    print(subjects.groupby(["sex", "group"]).size().rename("n").to_string())

    summary = group_summary(table)
    output_dir = ef_dir / "groups"
    output_dir.mkdir(parents=True, exist_ok=True)
    name = f"low_ef_bullseye_{args.statistic}"
    summary.to_csv(output_dir / f"{name}.csv", index=False)
    for figure, suffix in (
        (mean_figure(summary, args.statistic, args.dataset), ""),
        (difference_figure(summary, args.statistic, args.dataset), "_difference"),
    ):
        figure.savefig(output_dir / f"{name}{suffix}.png", dpi=300, bbox_inches="tight")
        plt.close(figure)

    print(summary.round(3).to_string(index=False))
    print(f"\nSaved {name}.csv, {name}.png and {name}_difference.png in {output_dir}")
