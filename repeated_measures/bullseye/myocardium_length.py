#################################################################################################################################################
# This script compares the length of the LV myocardium along the long axis between baseline (CGPS1) and 10-year follow-up (CGPS10), to
# check whether the two examinations of a subject cover the same part of the ventricle. If the CGPS10 wall stops lower at the base, the
# outer rim of the CGPS1 bullseye is matched to the thin top edge of the CGPS10 wall, which shows as thinning at the rim of the mesh maps.
# Each scan's 17-segment image (segmentations/lv17/lv17.nii.gz: segments 1-17, and -1 for the myocardium above the basal end of the AHA
# model) is taken into the pipeline's long-axis frame with its lv17_transform.txt, and the height of every voxel of its largest
# connected part along the long axis is measured in mm. Three lengths per scan:
#   bullseye_length_mm  apex tip to the basal end of segments 1-16, the part of the wall in the bullseye (the rim is the basal end),
#   total_length_mm     apex tip to the top of the myocardium segmentation,
#   above_base_mm       the myocardium above the basal end, left out of the bullseye.
# Per subject it adds the change (CGPS10 - CGPS1) of each length, the R-R phases from the links table and, when
# bullseye_smooth_delta.py has run with --fwhm-mm, the mean change in wall thickness (%) at the rim of the subject's smoothed map
# (radius >= --rim, normalised so the edge is 1). It prints the mean change with 95% CI and a paired t-test per group (all subjects, and
# women and men with and without LVH) and the correlation of the length change with the rim change and with the change in R-R phase.
# It needs the links table <PROJECT_ROOT>/df/CGPS1_CGPS10_links.csv, the finished pipeline runs output/CGPS1_0mm and output/CGPS10_0mm,
# and for the groups the LVH classes (lvh_classifier.py) and each dataset's statistics_patient_summary.csv (sex).
# The tables are saved in <PROJECT_ROOT>/df/repeated_measures (myocardium_length.csv, _summary.csv, _correlations.csv) and the figure
# in <PROJECT_ROOT>/reports/figures/repeated_measures/bullseye/myocardium_length.png.
# e.g. uv run repeated_measures/bullseye/myocardium_length.py --workers 8
#      uv run repeated_measures/bullseye/myocardium_length.py --fwhm-mm 10 --rim 0.9 --workers 8
#      uv run repeated_measures/bullseye/myocardium_length.py --match deformable --workers 8  (rim of the deformable maps)
#################################################################################################################################################

import argparse
import os
import sys
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import SimpleITK as sitk  # noqa: E402
from scipy import stats  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "repeated_measures"))
sys.path.insert(0, os.path.join(REPO_ROOT, "measurements"))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVH"))

from bullseye_group_mean import group_title, in_group, subject_classes  # noqa: E402
from bullseye_mesh_delta import FIGURE_FOLDER, load_polar  # noqa: E402
from bullseye_segment_delta import PANELS, WALL_SEGMENTS  # noqa: E402
from bullseye_smooth_delta import polar_name  # noqa: E402
from lvh_classifier import LVH_FILE, LVH_FOLDER  # noqa: E402
from mesh_delta import (  # noqa: E402
    AORTA_EXCLUSION_MM,
    TRANSFORM_FILE,
    add_match_argument,
    apply_matrix,
    available_subjects,
    match_run_folder,
    match_suffix,
    pair_list,
    run_subjects,
    transform_matrix,
)
from pipeline import load_environment, run_output_dir  # noqa: E402
from spaghetti_plot import DATASETS, LVH_STYLES, LINKS_FILE, PATIENT_SUMMARY, mean_ci, read_ids  # noqa: E402

LV17_IMAGE = os.path.join("segmentations", "lv17", "lv17.nii.gz")
APEX_SEGMENT = 17
BASAL_SEGMENTS = list(range(1, 7))
MEASURES = {
    "bullseye_length_mm": "Apex to basal end of the bullseye",
    "total_length_mm": "Apex to top of the myocardium",
    "above_base_mm": "Myocardium above the basal end",
}
RR_COLUMNS = ["CGPS1_rr_percent", "CGPS10_rr_percent", "rr_percent_difference"]
CORRELATIONS = [
    ("delta_bullseye_length_mm", "rim_change_pct"),
    ("delta_total_length_mm", "rim_change_pct"),
    ("rr_percent_difference", "delta_bullseye_length_mm"),
    ("rr_percent_difference", "delta_total_length_mm"),
]
FWHM_MM = 10.0
RIM = 0.9
TABLE_NAME = "myocardium_length"
NO_CLASS_STYLE = ("No LVH class", "#7f7f7f")


def myocardium_voxels(lv17: sitk.Image) -> tuple[np.ndarray, np.ndarray]:
    """Physical centre and label of every voxel of the largest connected part of the labelled myocardium.

    Args:
        lv17: The pipeline's 17-segment image, 0 outside the myocardium.

    Returns:
        (N, 3) physical points and (N,) labels (segments 1-17, or -1 above the basal end).
    """
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(lv17 != 0)) == 1
    indices = np.argwhere(sitk.GetArrayViewFromImage(mask))
    labels = sitk.GetArrayViewFromImage(lv17)[tuple(indices.T)].astype(int)
    direction = np.array(lv17.GetDirection()).reshape(3, 3)
    points = (indices[:, ::-1] * np.array(lv17.GetSpacing())) @ direction.T + np.array(lv17.GetOrigin())
    return points, labels


def long_axis_heights(points: np.ndarray, aligned_to_physical: np.ndarray, slice_direction: np.ndarray) -> np.ndarray:
    """Height of physical points along the long axis of the pipeline's aligned LV frame.

    Args:
        points: (N, 3) physical points of the scan.
        aligned_to_physical: 4x4 matrix of the lv17 transform, taking points of the aligned frame to physical points.
        slice_direction: Unit vector of the image's slice axis (third column of its direction matrix), the axis the
            pipeline turned the long axis onto.

    Returns:
        (N,) heights in mm.
    """
    return apply_matrix(np.linalg.inv(aligned_to_physical), points) @ slice_direction


def length_measures(heights: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Lengths of the myocardium along the long axis from the heights of its voxels.

    The heights are turned so the apex (segment 17) lies below the basal segments 1-6.

    Args:
        heights: (N,) height of each myocardium voxel along the long axis in mm.
        labels: (N,) lv17 label of each voxel, segments 1-17, or -1 above the basal end.

    Returns:
        ``bullseye_length_mm`` (lowest voxel to the highest voxel of segments 1-16), ``total_length_mm`` (lowest to
        highest voxel) and ``above_base_mm`` (their difference).

    Raises:
        ValueError: If the apex or the basal segments are missing.
    """
    apex = labels == APEX_SEGMENT
    basal = np.isin(labels, BASAL_SEGMENTS)
    if not apex.any() or not basal.any():
        raise ValueError("lv17 image without apex (segment 17) or basal segments (1-6).")
    if np.median(heights[apex]) > np.median(heights[basal]):
        heights = -heights
    bottom = heights.min()
    basal_end = heights[np.isin(labels, WALL_SEGMENTS)].max()
    top = heights.max()
    return {
        "bullseye_length_mm": float(basal_end - bottom),
        "total_length_mm": float(top - bottom),
        "above_base_mm": float(top - basal_end),
    }


def scan_lengths(patient_dir: Path) -> dict[str, float]:
    """Myocardium lengths of one scan, from its pipeline output folder (``length_measures``)."""
    lv17 = sitk.ReadImage(str(patient_dir / LV17_IMAGE))
    points, labels = myocardium_voxels(lv17)
    matrix = transform_matrix(sitk.ReadTransform(str(patient_dir / TRANSFORM_FILE)))
    slice_direction = np.array(lv17.GetDirection()).reshape(3, 3)[:, 2]
    return length_measures(long_axis_heights(points, matrix, slice_direction), labels)


def rim_change(points: dict[str, np.ndarray], rim: float) -> float:
    """Mean change in wall thickness of a subject's bullseye points at the rim.

    Args:
        points: Bullseye points with ``radius`` (normalised, edge at 1) and ``values``.
        rim: Smallest radius that counts as rim.

    Returns:
        Mean of the finite values with ``radius >= rim``, NaN without any.
    """
    values = points["values"][points["radius"] >= rim]
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else np.nan


def length_task(cgps1: str, cgps10: str, folders: dict[str, Path], mesh_folder: Path, polar: str, rim: float) -> dict:
    """Myocardium lengths of both examinations of one subject, their changes and the subject's rim change.

    Args:
        cgps1: CGPS1 patient id.
        cgps10: CGPS10 patient id.
        folders: Dataset name to its pipeline run folder.
        mesh_folder: Run folder of the difference meshes.
        polar: Name of the saved bullseye points of bullseye_smooth_delta.py.
        rim: Smallest normalised radius that counts as rim.

    Returns:
        ``CGPS1``, ``CGPS10``, ``<dataset>_<measure>`` and ``delta_<measure>`` of every measure, and ``rim_change_pct``.
    """
    ids = {"CGPS1": cgps1, "CGPS10": cgps10}
    lengths = {dataset: scan_lengths(folders[dataset] / patient) for dataset, patient in ids.items()}
    row: dict = dict(ids)
    for measure in MEASURES:
        for dataset in DATASETS:
            row[f"{dataset}_{measure}"] = lengths[dataset][measure]
        row[f"delta_{measure}"] = lengths["CGPS10"][measure] - lengths["CGPS1"][measure]
    polar_path = mesh_folder / f"{cgps1}_{cgps10}" / f"{polar}.npz"
    row["rim_change_pct"] = rim_change(load_polar(polar_path), rim) if polar_path.is_file() else np.nan
    return row


def describe_lengths(row: dict) -> str:
    """One line summary of a subject's bullseye length."""
    return (
        f"bullseye length {row['CGPS1_bullseye_length_mm']:.1f} mm at CGPS1, "
        f"{row['CGPS10_bullseye_length_mm']:.1f} mm at CGPS10"
    )


def subject_groups(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """All subjects, then the subjects of each LVH class and sex in the order of the bullseye panels."""
    classified = table.dropna(subset=["LVH", "sex"])
    return {"All": table, **{group_title(lvh, sex): in_group(classified, lvh, sex) for lvh, sex in PANELS}}


def change_summary(groups: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean change of each length per group with its 95% CI and a paired t-test.

    Args:
        groups: Group name to its subjects, with ``CGPS1_<measure>`` and ``CGPS10_<measure>`` of every measure.

    Returns:
        One row per group and measure with ``n``, ``mean_CGPS1``, ``mean_CGPS10``, ``mean_change``, ``ci_lower``,
        ``ci_upper``, ``sd_change`` and ``p_paired_t``.
    """
    rows = []
    for group, subset in groups.items():
        for measure in MEASURES:
            pair = subset[[f"{dataset}_{measure}" for dataset in DATASETS]].dropna()
            baseline, follow_up = pair.iloc[:, 0], pair.iloc[:, 1]
            change = follow_up - baseline
            interval = mean_ci(change.to_frame()).iloc[0]
            rows.append(
                {
                    "group": group,
                    "measure": measure,
                    "n": len(pair),
                    "mean_CGPS1": baseline.mean(),
                    "mean_CGPS10": follow_up.mean(),
                    "mean_change": interval["mean"],
                    "ci_lower": interval["lower"],
                    "ci_upper": interval["upper"],
                    "sd_change": change.std(ddof=1),
                    "p_paired_t": stats.ttest_rel(follow_up, baseline).pvalue if len(pair) > 1 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def pearson(table: pd.DataFrame, x: str, y: str) -> dict:
    """Pearson correlation of two columns over the rows with both, NaN when a column is missing or too short."""
    both = table[[x, y]].dropna() if {x, y} <= set(table.columns) else pd.DataFrame(columns=[x, y])
    if len(both) < 3 or both[x].nunique() < 2 or both[y].nunique() < 2:
        return {"x": x, "y": y, "n": len(both), "pearson_r": np.nan, "p": np.nan}
    result = stats.pearsonr(both[x], both[y])
    return {"x": x, "y": y, "n": len(both), "pearson_r": float(result.statistic), "p": float(result.pvalue)}


def scatter_by_lvh(ax: plt.Axes, table: pd.DataFrame, x: str, y: str) -> None:
    """Scatter of two columns with one colour per LVH class, a legend and the Pearson r over all subjects.

    Args:
        ax: Axes to draw on.
        table: One row per subject with the columns and ``LVH``.
        x: Column on the x axis.
        y: Column on the y axis.
    """
    correlation = pearson(table, x, y)
    if correlation["n"] == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return
    styles = [(table["LVH"].eq(lvh).fillna(False).astype(bool), *LVH_STYLES[lvh]) for lvh in LVH_STYLES]
    styles.append((table["LVH"].isna().to_numpy(), *NO_CLASS_STYLE))
    for rows, label, colour in styles:
        if rows.any():
            subset = table[rows]
            ax.scatter(subset[x], subset[y], s=14, color=colour, alpha=0.6, linewidths=0, label=label)
    ax.text(
        0.03,
        0.97,
        f"r = {correlation['pearson_r']:.2f} (n = {correlation['n']})",
        ha="left",
        va="top",
        transform=ax.transAxes,
    )
    ax.legend(loc="lower right", fontsize=8, frameon=False)


def length_figure(
    table: pd.DataFrame, groups: dict[str, pd.DataFrame], rim: float, fwhm_mm: float, match: str
) -> plt.Figure:
    """Bullseye length at both examinations, its change per group, and the change against the rim and R-R changes.

    Args:
        table: One row per subject from ``length_task`` with ``LVH`` and, if known, ``rr_percent_difference``.
        groups: Group name to its subjects, from ``subject_groups``.
        rim: Smallest normalised radius that counts as rim.
        fwhm_mm: Smoothing of the mesh maps the rim change comes from.
        match: Matching method of the mesh maps.

    Returns:
        The figure.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), layout="constrained")
    grey = dict(color="0.6", linewidth=0.8, zorder=0)

    ax = axes[0, 0]
    scatter_by_lvh(ax, table, "CGPS1_bullseye_length_mm", "CGPS10_bullseye_length_mm")
    lengths = table[["CGPS1_bullseye_length_mm", "CGPS10_bullseye_length_mm"]].to_numpy(dtype=float)
    limits = [np.nanmin(lengths) - 2, np.nanmax(lengths) + 2]
    ax.plot(limits, limits, linestyle="--", **grey)
    ax.set(xlim=limits, ylim=limits, aspect="equal", xlabel="CGPS1 (mm)", ylabel="CGPS10 (mm)")
    ax.set_title(f"{MEASURES['bullseye_length_mm']} (dashed: same length)")

    ax = axes[0, 1]
    changes = [subset["delta_bullseye_length_mm"].dropna() for subset in groups.values()]
    labels = [f"{group}\n(n = {len(values)})" for group, values in zip(groups, changes)]
    ax.boxplot(changes, tick_labels=labels, widths=0.5, flierprops=dict(markersize=3, alpha=0.5))
    ax.axhline(0, **grey)
    ax.tick_params(axis="x", labelsize=8)
    ax.set(ylabel="CGPS10 − CGPS1 (mm)", title="Change in the length of the bullseye wall")

    ax = axes[1, 0]
    scatter_by_lvh(ax, table, "delta_bullseye_length_mm", "rim_change_pct")
    ax.axhline(0, **grey)
    ax.axvline(0, **grey)
    ax.set(
        xlabel="Change in the length of the bullseye wall, CGPS10 − CGPS1 (mm)",
        ylabel=f"Mean change in wall thickness at the rim (%), radius ≥ {rim:g}",
        title=f"Rim of the smoothed mesh map (FWHM {fwhm_mm:g} mm, {match} matching)",
    )

    ax = axes[1, 1]
    scatter_by_lvh(ax, table, "rr_percent_difference", "delta_bullseye_length_mm")
    ax.axhline(0, **grey)
    ax.axvline(0, **grey)
    ax.set(
        xlabel="Change in R-R phase, CGPS10 − CGPS1 (%)",
        ylabel="Change in the length of the bullseye wall (mm)",
        title="Length change against the change in cardiac phase",
    )
    fig.suptitle("Length of the LV myocardium along the long axis, CGPS1 and CGPS10", fontsize=13)
    return fig


def add_classes(table: pd.DataFrame, root: str, folders: dict[str, Path]) -> pd.DataFrame:
    """Add each subject's sex and LVH class, left missing with a warning when their tables are not there.

    Args:
        table: One row per subject with ``CGPS1`` and ``CGPS10``.
        root: Project root.
        folders: Dataset name to its pipeline run folder.

    Returns:
        ``table`` with ``sex`` (0 = man, 1 = woman) and ``LVH``.
    """
    lvh_path = Path(root) / LVH_FOLDER / LVH_FILE
    summary_paths = {dataset: folders[dataset] / PATIENT_SUMMARY for dataset in DATASETS}
    missing = [str(path) for path in [lvh_path, *summary_paths.values()] if not path.is_file()]
    if missing:
        print(f"[WARN] No groups by sex and LVH, missing: {', '.join(missing)}")
        return table.assign(sex=pd.Series(pd.NA, index=table.index, dtype="Float64"), LVH=pd.NA).astype(
            {"LVH": "boolean"}
        )
    summaries = {dataset: read_ids(path, ["patient_id"]) for dataset, path in summary_paths.items()}
    classes = subject_classes(table, summaries, read_ids(lvh_path, ["patient_id"]))
    return table.merge(classes, on=list(DATASETS), how="left")


def parse_args() -> argparse.Namespace:
    """Command line arguments."""
    parser = argparse.ArgumentParser(description="Length of the LV myocardium along the long axis, CGPS1 vs CGPS10.")
    parser.add_argument("--subjects", nargs="+", help="CGPS1 ids to measure instead of every available subject.")
    parser.add_argument("--fwhm-mm", type=float, default=FWHM_MM, help="Smoothing of the mesh maps for the rim change.")
    parser.add_argument(
        "--rim", type=float, default=RIM, help="Smallest normalised bullseye radius that counts as rim."
    )
    parser.add_argument("--workers", type=int, default=1, help="Number of subjects measured in parallel.")
    add_match_argument(parser)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    root, _ = load_environment()
    links = read_ids(Path(root) / "df" / LINKS_FILE, list(DATASETS))
    folders = {dataset: Path(run_output_dir(root, dataset, AORTA_EXCLUSION_MM)) for dataset in DATASETS}
    subjects = available_subjects(links, folders)
    print(f"{len(subjects)} of {len(links)} linked subjects have a finished pipeline run at both examinations.")
    if args.subjects:
        subjects = subjects[subjects["CGPS1"].isin(args.subjects)]

    mesh_folder = match_run_folder(root, args.match)
    name = f"{TABLE_NAME}{match_suffix(args.match)}"
    task = partial(length_task, folders=folders, mesh_folder=mesh_folder, polar=polar_name(args.fwhm_mm), rim=args.rim)
    rows = run_subjects(task, pair_list(subjects), args.workers, describe_lengths)
    if not rows:
        raise SystemExit("No subject could be measured.")

    table = add_classes(pd.DataFrame(rows).sort_values("CGPS1", ignore_index=True), root, folders)
    rr_columns = [column for column in RR_COLUMNS if column in links.columns]
    if rr_columns:
        rr = links[[*DATASETS, *rr_columns]].drop_duplicates(list(DATASETS))
        table = table.merge(rr, on=list(DATASETS), how="left")
    else:
        print("[WARN] The links table has no R-R phases; rerun comparative_analysis/compare.py to add them.")
    front = [*DATASETS, "sex", "LVH", *rr_columns]
    table = table[front + [column for column in table.columns if column not in front]]
    print(
        f"{int(table['rim_change_pct'].notna().sum())} of {len(table)} subjects have a smoothed mesh map for the rim."
    )

    groups = subject_groups(table)
    summary = change_summary(groups)
    correlations = pd.DataFrame([pearson(table, x, y) for x, y in CORRELATIONS])
    with pd.option_context("display.width", 200):
        print(summary.round(3).to_string(index=False))
        print(correlations.round(3).to_string(index=False))

    table_folder = Path(root) / LVH_FOLDER
    table_folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_folder / f"{name}.csv", index=False)
    summary.to_csv(table_folder / f"{name}_summary.csv", index=False)
    correlations.to_csv(table_folder / f"{name}_correlations.csv", index=False)
    figure_folder = Path(root) / FIGURE_FOLDER
    figure_folder.mkdir(parents=True, exist_ok=True)
    figure = length_figure(table, groups, args.rim, args.fwhm_mm, args.match)
    figure.savefig(figure_folder / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Tables saved to: {table_folder / name}.csv, _summary.csv and _correlations.csv")
    print(f"Figure saved to: {figure_folder / name}.png")
