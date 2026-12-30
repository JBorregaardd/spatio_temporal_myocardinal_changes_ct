#################################################################################################################################################
# This script plots the wall thickness per AHA segment of the subjects linked between CGPS1 (baseline) and CGPS10 (10-year follow-up) as
# four bullseyes in a 2 x 2 grid at page width: women (top row) and men, at CGPS1 (left) and CGPS10, with one colour scale (mm) per sex from light grey to
# vermilion (thicker is redder), the positive arm of DIVERGING_CMAP.
# Each segment has one value: the mean over the subjects of their segment thickness (default: mean_thickness, the average thickness of
# the segment), read from each dataset's output/<dataset>_0mm/statistics/statistics_thickness_per_segment.csv of
# measurements/main_statistics_df.py. Only subjects with the segment at both examinations are used, so both bullseyes of a sex show the
# same subjects. Sex comes from the patient summaries (CGPS1, else CGPS10). The apex (segment 17) is greyed out, as in the other bullseyes.
# Saves reports/figures/repeated_measures/bullseye_thickness_<statistic>.png and df/repeated_measures/bullseye_thickness_<statistic>.csv
# (n, mean and SD per sex, examination and segment).
# e.g. uv run repeated_measures/bullseye/bullseye_thickness.py
#      uv run repeated_measures/bullseye/bullseye_thickness.py --statistic median_thickness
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
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for folder in (
    "LVM_thickness",
    "measurements",
    "LVH",
    "repeated_measures",
    os.path.join("repeated_measures", "bullseye"),
    "src",
):
    sys.path.insert(0, os.path.join(REPO_ROOT, folder))

from bullseye_segment_delta import RADII, RINGS, SEGMENT_STATISTICS, WALL_SEGMENTS  # noqa: E402
from lvh_classifier import LVH_FOLDER  # noqa: E402
from main_all_df import SEX_CODES  # noqa: E402
from pipeline import load_environment, run_output_dir  # noqa: E402
from spaghetti_plot import DATASETS, LINKS_FILE, OUTPUT_FOLDER, PATIENT_SUMMARY, SEX_TITLES, read_ids  # noqa: E402
from spatio_temporal_myocardinal_changes_ct.plot_style import (  # noqa: E402
    BACKGROUND,
    DIVERGING_COLORS,
    FONT_SIZE,
    LABEL_SIZE,
    MISSING_COLOR,
    PAGE_WIDTH_INCHES,
    TEXT_COLOR,
    apply_style,
)

AORTA_EXCLUSION_MM = 0
STATISTICS = {
    "mean_thickness": "average",
    "median_thickness": "median",
    "max_thickness": "maximum",
}
FIGURE_SIZE = (PAGE_WIDTH_INCHES, PAGE_WIDTH_INCHES - 0.3)
PANELS = [("female", "CGPS1"), ("female", "CGPS10"), ("male", "CGPS1"), ("male", "CGPS10")]
FIGURE_NAME = "bullseye_thickness"
THICKNESS_CMAP = LinearSegmentedColormap.from_list(
    "thickness", DIVERGING_COLORS[len(DIVERGING_COLORS) // 2 :]
).with_extremes(bad=MISSING_COLOR)


def paired_thickness(
    segments: dict[str, pd.DataFrame], summaries: dict[str, pd.DataFrame], links: pd.DataFrame, statistic: str
) -> pd.DataFrame:
    """The segment thickness of every linked subject at both examinations, one row per subject, segment and examination.

    Args:
        segments: Dataset name (``CGPS1``, ``CGPS10``) to its per-segment table, with ``patient_id``, ``segment`` and
            the statistic column.
        summaries: Dataset name to its patient summary, with ``patient_id`` and ``sex``.
        links: One row per subject with the patient ids in the columns ``CGPS1`` and ``CGPS10``.
        statistic: Column of the segment tables to use.

    Returns:
        One row per subject, wall segment (1-16) and examination with both values present, with ``CGPS1``,
        ``CGPS10`` (the ids), ``sex`` (``female`` or ``male``), ``segment``, ``dataset`` and ``value``.
    """
    table = links[list(DATASETS)].dropna().drop_duplicates()
    keys: list[str] = []
    for dataset, segment_table in segments.items():
        values = segment_table[["patient_id", "segment", statistic]].drop_duplicates(["patient_id", "segment"])
        values = values[values["segment"].isin(WALL_SEGMENTS)].rename(columns={statistic: f"{dataset}_value"})
        table = table.merge(values, left_on=[dataset, *keys], right_on=["patient_id", *keys], how="inner").drop(
            columns="patient_id"
        )
        keys = ["segment"]

    sex = pd.Series(pd.NA, index=table.index, dtype="Float64")
    for dataset, summary in summaries.items():
        codes = summary.drop_duplicates("patient_id").set_index("patient_id")["sex"].astype("Float64")
        sex = sex.fillna(table[dataset].map(codes).astype("Float64"))
    table["sex"] = sex.map({float(code): name for name, code in SEX_CODES.items()})

    table = table.dropna(subset=["sex", *(f"{dataset}_value" for dataset in DATASETS)])
    long = table.melt(
        id_vars=[*DATASETS, "sex", "segment"],
        value_vars=[f"{dataset}_value" for dataset in DATASETS],
        var_name="dataset",
        value_name="value",
    )
    long["dataset"] = long["dataset"].str.removesuffix("_value")
    return long.sort_values([*DATASETS, "segment", "dataset"]).reset_index(drop=True)


def group_thickness(thickness: pd.DataFrame) -> pd.DataFrame:
    """Number of subjects, mean and SD of the segment thickness per sex, examination and segment.

    Args:
        thickness: Table from ``paired_thickness``.

    Returns:
        One row per panel (sex and examination) and wall segment with ``sex``, ``dataset``, ``segment``, ``n``,
        ``mean`` and ``sd``; segments without subjects have ``n`` 0 and missing values.
    """
    rows = []
    for sex, dataset in PANELS:
        group = thickness[(thickness["sex"] == sex) & (thickness["dataset"] == dataset)]
        summary = group.groupby("segment")["value"].agg(["count", "mean", "std"]).reindex(WALL_SEGMENTS)
        rows.append(
            pd.DataFrame(
                {
                    "sex": sex,
                    "dataset": dataset,
                    "segment": WALL_SEGMENTS,
                    "n": summary["count"].fillna(0).astype(int).to_numpy(),
                    "mean": summary["mean"].to_numpy(),
                    "sd": summary["std"].to_numpy(),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def label_color(color: tuple) -> str:
    """Colour of a value written on a segment: white on dark colours, else the text colour.

    Args:
        color: RGB(A) colour of the segment.

    Returns:
        The text colour.
    """
    red, green, blue = to_rgb(color)
    return BACKGROUND if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.45 else TEXT_COLOR


def draw_bullseye(ax: plt.Axes, values: np.ndarray, norm: Normalize) -> None:
    """Draw an AHA bullseye of segments 1-16 on a polar axis with the value in each segment and the apex greyed out.

    The layout matches ``draw_bullseye`` of ``bullseye_segment_delta.py``.

    Args:
        ax: Polar axis to draw on.
        values: Thickness of segments 1-16 in mm, in segment order; missing values are drawn in ``MISSING_COLOR``.
        norm: Colour normalisation shared by all bullseyes.
    """
    ax.set(ylim=[0, 1], xticklabels=[], yticklabels=[])
    ax.grid(False)
    ax.spines["polar"].set_visible(False)
    for (start, stop), r_in, r_out in zip(RINGS, RADII[2::-1], RADII[:0:-1]):
        n = stop - start
        dtheta = 2 * np.pi / n
        thetas = np.arange(n) * dtheta + np.pi / 2
        for theta, value in zip(thetas, values[start:stop]):
            color = THICKNESS_CMAP(norm(value)) if np.isfinite(value) else MISSING_COLOR
            ax.bar(theta, r_out - r_in, dtheta, r_in, color=color, edgecolor=BACKGROUND, linewidth=1.5, clip_on=False)
            ax.text(
                theta,
                (r_in + r_out) / 2,
                f"{value:.1f}" if np.isfinite(value) else "–",
                ha="center",
                va="center",
                fontsize=FONT_SIZE,
                color=label_color(color),
            )
    ax.bar(0, RADII[0], 2 * np.pi, 0, color=MISSING_COLOR, edgecolor="none")
    ax.plot(np.linspace(0, 2 * np.pi, 100), np.full(100, RADII[0]), color=BACKGROUND, linewidth=1.5)


def bullseye_figure(summary: pd.DataFrame, statistic: str) -> plt.Figure:
    """Four bullseyes of the mean segment thickness at page width: women (top) and men, CGPS1 (left) and CGPS10.

    Each sex has its own colour scale, shared by its CGPS1 and CGPS10 bullseyes, with its colour bar beside the row.

    Args:
        summary: Output of ``group_thickness``.
        statistic: Segment statistic, a key of ``STATISTICS``.

    Returns:
        The figure.
    """
    sexes = list(dict.fromkeys(sex for sex, _ in PANELS))
    figure, axes = plt.subplots(
        len(sexes), len(DATASETS), figsize=FIGURE_SIZE, subplot_kw={"polar": True}, layout="constrained"
    )
    for row, sex in enumerate(sexes):
        means = summary.loc[summary["sex"] == sex, "mean"].to_numpy(dtype=float)
        norm = Normalize(vmin=np.floor(np.nanmin(means)), vmax=np.ceil(np.nanmax(means)))
        for column, dataset in enumerate(DATASETS):
            ax = axes[row, column]
            values = summary[(summary["sex"] == sex) & (summary["dataset"] == dataset)].set_index("segment")
            values = values.reindex(WALL_SEGMENTS)
            draw_bullseye(ax, values["mean"].to_numpy(dtype=float), norm)
            if row == 0:
                ax.text(0.5, 1.04, dataset, transform=ax.transAxes, ha="center", va="bottom", fontsize=LABEL_SIZE)
            if column == 0:
                n = int(values["n"].max()) if values["n"].notna().any() else 0
                ax.text(
                    -0.06,
                    0.5,
                    f"{SEX_TITLES[sex]} (n = {n})",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    rotation=90,
                    fontsize=LABEL_SIZE,
                )
        colorbar = figure.colorbar(
            ScalarMappable(norm=norm, cmap=THICKNESS_CMAP), ax=axes[row, :], location="right", shrink=0.85, aspect=15
        )
        colorbar.set_label(f"Mean segment {STATISTICS[statistic]}\nwall thickness (mm)", fontsize=LABEL_SIZE)
        colorbar.outline.set_visible(False)
    return figure


if __name__ == "__main__":
    root, _ = load_environment()

    parser = argparse.ArgumentParser(
        description="Bullseyes of the segment wall thickness of women and men at CGPS1 and CGPS10."
    )
    parser.add_argument("--links", default=None, help=f"Links table (default: <PROJECT_ROOT>/df/{LINKS_FILE}).")
    parser.add_argument(
        "--statistic",
        default="mean_thickness",
        choices=list(STATISTICS),
        help="Segment statistic to average over the subjects (default: mean_thickness).",
    )
    parser.add_argument(
        "--aorta-exclusion-mm",
        type=float,
        default=AORTA_EXCLUSION_MM,
        help=f"Run of the segment statistics (default: {AORTA_EXCLUSION_MM}).",
    )
    parser.add_argument(
        "--output-dir", default=None, help="Parent of the run folders (default: <PROJECT_ROOT>/output)."
    )
    args = parser.parse_args()

    links_path = Path(args.links) if args.links else Path(root) / "df" / LINKS_FILE
    if not links_path.is_file():
        raise SystemExit(f"Links table not found: {links_path}\nRun comparative_analysis/compare.py first.")
    links = read_ids(links_path, list(DATASETS))

    segments, summaries = {}, {}
    for dataset in DATASETS:
        run = Path(run_output_dir(root, dataset, args.aorta_exclusion_mm, args.output_dir))
        for path in (run / SEGMENT_STATISTICS, run / PATIENT_SUMMARY):
            if not path.is_file():
                raise SystemExit(f"{path} not found. Run measurements/main_statistics_df.py --dataset {dataset} first.")
        segments[dataset] = read_ids(run / SEGMENT_STATISTICS, ["patient_id"])
        summaries[dataset] = read_ids(run / PATIENT_SUMMARY, ["patient_id"])
        if args.statistic not in segments[dataset].columns:
            raise SystemExit(f"Column {args.statistic} not in {run / SEGMENT_STATISTICS}.")

    thickness = paired_thickness(segments, summaries, links, args.statistic)
    if thickness.empty:
        raise SystemExit("No linked subject has segment thickness at both examinations; check the patient ids.")
    subjects = thickness.drop_duplicates(list(DATASETS))
    print(f"{len(subjects)} of {len(links)} linked subjects have segment thickness at both examinations and a sex:")
    print(subjects.groupby("sex").size().rename("n").to_string())

    summary = group_thickness(thickness)
    name = f"{FIGURE_NAME}_{args.statistic}"
    table_folder = Path(root) / LVH_FOLDER
    table_folder.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(table_folder / f"{name}.csv", index=False)
    print(summary.pivot_table(index="segment", columns=["sex", "dataset"], values="mean").round(2).to_string())
    print(f"Table saved to: {table_folder / f'{name}.csv'}")

    apply_style()
    figure_folder = Path(root) / OUTPUT_FOLDER
    figure_folder.mkdir(parents=True, exist_ok=True)
    figure = bullseye_figure(summary, args.statistic)
    figure.savefig(figure_folder / f"{name}.png")
    plt.close(figure)
    print(f"Figure saved to: {figure_folder / f'{name}.png'}")
