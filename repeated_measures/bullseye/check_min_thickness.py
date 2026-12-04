#################################################################################################################################################
# This script helps choose MIN_THICKNESS_MM of bullseye_mesh_delta.py, the thinnest wall that still gets a relative change
# 100 * (CGPS10 - CGPS1) / CGPS1 in %. Dividing by a very thin CGPS1 wall blows the percentage up, and a failed thickness ray of the
# pipeline gives a thickness of 0, so vertices thinner than the limit at either examination are left out of the % maps.
# For every subject with a difference mesh (listed in registration_qc.csv of mesh_delta.py) the matched vertices (thickness at both
# examinations) are counted per AHA segment (nearest point of the CGPS1 surfaces/myocardium_17.vtk), with how many of them are thinner
# than each candidate limit (--limits-mm) at CGPS1, at CGPS10 and at either (those would be left out). Only the wall segments 1-16 of
# the bullseye are used; the apex (17, left out of the bullseye) and the vertices outside the AHA model (-1) are not counted.
# A random sample of --sample matched wall vertices per subject is pooled to show the thickness distribution close to 0 and how far the
# relative change spreads as the CGPS1 wall gets thinner.
# The per-subject table is saved in <PROJECT_ROOT>/output/CGPS1_CGPS10_mesh_delta_0mm/, the summary per limit (share of vertices
# left out, the worst segment, the largest relative changes that are kept) and its figure in
# <PROJECT_ROOT>/reports/figures/repeated_measures/bullseye. Set MIN_THICKNESS_MM to the smallest limit above which the spread of
# the relative change settles while little is left out.
# e.g. uv run repeated_measures/bullseye/check_min_thickness.py --workers 8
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bullseye_mesh_delta import FIGURE_FOLDER, MIN_THICKNESS_MM  # noqa: E402
from bullseye_segment_delta import WALL_SEGMENTS  # noqa: E402
from match_distance import SEGMENT_MESH, vertex_segments  # noqa: E402
from mesh_delta import (  # noqa: E402
    AORTA_EXCLUSION_MM,
    DELTA_MESH,
    QC_FILE,
    add_match_argument,
    match_run_folder,
    match_suffix,
    mesh_points,
    pair_list,
    point_array,
    run_subjects,
)
from pipeline import load_environment, run_output_dir  # noqa: E402
from spaghetti_plot import DATASETS, read_ids  # noqa: E402
from utils import utils  # noqa: E402

LIMITS_MM = [0.1, 0.5, 1.0, 1.5, 2.0, 3.0]
SAMPLE = 2000
SUBJECT_TABLE = "min_thickness_per_segment.csv"
SUMMARY_NAME = "min_thickness_check"
HISTOGRAM_MAX_MM = 6.0
CHANGE_BIN_MM = 0.25
CHANGE_MAX_MM = 10.0


def matched_wall(cgps1: np.ndarray, cgps10: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """Vertices with a thickness at both examinations in the wall segments 1-16 (not the apex nor outside the model)."""
    return np.isfinite(cgps1) & np.isfinite(cgps10) & np.isin(segments, WALL_SEGMENTS)


def thin_counts(cgps1: np.ndarray, cgps10: np.ndarray, segments: np.ndarray, limits: list[float]) -> pd.DataFrame:
    """Matched wall vertices per segment and how many of them are thinner than each limit.

    Args:
        cgps1: (N,) thickness in mm at CGPS1.
        cgps10: (N,) thickness in mm at CGPS10, NaN where unmatched.
        segments: (N,) AHA segment of each vertex; only the wall segments 1-16 are counted.
        limits: Candidate minimum thicknesses in mm.

    Returns:
        One row per wall segment and limit with ``segment``, ``limit_mm``, ``n_matched``, ``n_thin_CGPS1``,
        ``n_thin_CGPS10`` and ``n_removed`` (thinner at either examination).
    """
    used = matched_wall(cgps1, cgps10, segments)
    cgps1, cgps10, segments = cgps1[used], cgps10[used], segments[used]
    rows = []
    for segment in np.unique(segments):
        in_segment = segments == segment
        for limit in limits:
            thin1 = cgps1[in_segment] < limit
            thin10 = cgps10[in_segment] < limit
            rows.append(
                {
                    "segment": int(segment),
                    "limit_mm": limit,
                    "n_matched": int(in_segment.sum()),
                    "n_thin_CGPS1": int(thin1.sum()),
                    "n_thin_CGPS10": int(thin10.sum()),
                    "n_removed": int((thin1 | thin10).sum()),
                }
            )
    return pd.DataFrame(rows)


def check_task(cgps1: str, cgps10: str, run_folder: Path, cgps1_folder: Path, limits: list[float], sample: int) -> dict:
    """Thin-wall counts per segment and a random sample of matched wall vertices of one subject.

    Returns:
        ``CGPS1``, ``CGPS10``, ``table`` (``thin_counts`` with the ids) and ``sample``: (S, 2) thickness at CGPS1 and
        CGPS10 of up to ``sample`` matched vertices of the wall segments 1-16.
    """
    mesh = utils.read_vtk_mesh(str(run_folder / f"{cgps1}_{cgps10}" / DELTA_MESH))
    thickness1 = point_array(mesh, "thickness_CGPS1")
    thickness10 = point_array(mesh, "thickness_CGPS10")
    segments = vertex_segments(mesh_points(mesh), cgps1_folder / cgps1 / SEGMENT_MESH)
    table = thin_counts(thickness1, thickness10, segments, limits)
    table.insert(0, "CGPS10", cgps10)
    table.insert(0, "CGPS1", cgps1)
    matched = np.flatnonzero(matched_wall(thickness1, thickness10, segments))
    chosen = np.random.default_rng(0).choice(matched, size=min(sample, len(matched)), replace=False)
    return {
        "CGPS1": cgps1,
        "CGPS10": cgps10,
        "table": table,
        "sample": np.column_stack([thickness1[chosen], thickness10[chosen]]).astype(np.float32),
    }


def relative_change(sample: np.ndarray) -> np.ndarray:
    """100 * (CGPS10 - CGPS1) / CGPS1 of sampled (CGPS1, CGPS10) thicknesses, NaN where CGPS1 is not above 0."""
    cgps1, cgps10 = sample[:, 0].astype(np.float64), sample[:, 1].astype(np.float64)
    positive = cgps1 > 0
    return np.where(positive, 100 * (cgps10 - cgps1) / np.where(positive, cgps1, 1.0), np.nan)


def segment_removed(table: pd.DataFrame) -> pd.DataFrame:
    """Mean over subjects of the share (%) of matched vertices left out, per segment (rows) and limit (columns)."""
    share = table.assign(removed_pct=100 * table["n_removed"] / table["n_matched"])
    return share.pivot_table(index="segment", columns="limit_mm", values="removed_pct", aggfunc="mean")


def limit_summary(table: pd.DataFrame, sample: np.ndarray, limits: list[float]) -> pd.DataFrame:
    """Per candidate limit: how much is left out and how large the kept relative changes get.

    Args:
        table: Concatenated ``check_task`` tables of all subjects.
        sample: (S, 2) pooled sampled thicknesses at CGPS1 and CGPS10.
        limits: Candidate minimum thicknesses in mm.

    Returns:
        One row per limit with the mean and largest share (%) over subjects of matched vertices left out, the segment
        losing most on average and its share, and the 99th percentile and maximum of |relative change| (%) of the
        sampled vertices that are kept.
    """
    per_subject = table.groupby(["CGPS1", "CGPS10", "limit_mm"])[["n_removed", "n_matched"]].sum()
    removed = (100 * per_subject["n_removed"] / per_subject["n_matched"]).groupby("limit_mm")
    by_segment = segment_removed(table)
    change = np.abs(relative_change(sample))
    rows = []
    for limit in limits:
        kept = (sample[:, 0] >= limit) & (sample[:, 1] >= limit)
        worst = by_segment[limit].idxmax()
        rows.append(
            {
                "limit_mm": limit,
                "removed_pct_mean": removed.mean()[limit],
                "removed_pct_max_subject": removed.max()[limit],
                "worst_segment": int(worst),
                "worst_segment_removed_pct": by_segment[limit][worst],
                "kept_abs_change_p99_pct": float(np.nanpercentile(change[kept], 99)),
                "kept_abs_change_max_pct": float(np.nanmax(change[kept])),
            }
        )
    return pd.DataFrame(rows)


def check_figure(table: pd.DataFrame, sample: np.ndarray, limits: list[float], n_subjects: int) -> plt.Figure:
    """Thickness distribution near 0, spread of the relative change by CGPS1 thickness and share left out per segment.

    Args:
        table: Concatenated ``check_task`` tables of all subjects.
        sample: (S, 2) pooled sampled thicknesses at CGPS1 and CGPS10.
        limits: Candidate minimum thicknesses in mm, drawn as dashed lines.
        n_subjects: Number of subjects, for the title.

    Returns:
        The figure.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), layout="constrained")
    bins = np.arange(0, HISTOGRAM_MAX_MM + 0.1, 0.1)
    for column, dataset in enumerate(DATASETS):
        axes[0].hist(sample[:, column], bins=bins, histtype="step", linewidth=1.5, label=dataset)
    axes[0].set(yscale="log", xlabel="Wall thickness (mm)", ylabel="Sampled vertices", title="Thin walls")
    axes[0].legend()

    change = np.abs(relative_change(sample))
    edges = np.arange(0, CHANGE_MAX_MM + CHANGE_BIN_MM, CHANGE_BIN_MM)
    centres, medians, p95 = [], [], []
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (sample[:, 0] >= low) & (sample[:, 0] < high) & np.isfinite(change)
        if in_bin.sum() >= 20:
            centres.append((low + high) / 2)
            medians.append(np.median(change[in_bin]))
            p95.append(np.percentile(change[in_bin], 95))
    axes[1].plot(centres, medians, "o-", markersize=3, label="median")
    axes[1].plot(centres, p95, "o-", markersize=3, label="95th percentile")
    axes[1].set(
        yscale="log",
        xlabel="CGPS1 wall thickness (mm)",
        ylabel="|Change in wall thickness| (%)",
        title="Spread of the relative change",
    )
    axes[1].legend()
    for ax in axes[:2]:
        for limit in limits:
            ax.axvline(limit, color="grey", linestyle="--", linewidth=0.8)

    removed = segment_removed(table)
    image = axes[2].imshow(removed.to_numpy(), aspect="auto", cmap="Reds", vmin=0)
    axes[2].set(
        xticks=range(len(removed.columns)),
        xticklabels=[f"{limit:g}" for limit in removed.columns],
        yticks=range(len(removed.index)),
        yticklabels=removed.index,
        xlabel="Minimum thickness (mm)",
        ylabel="AHA segment",
        title="Matched vertices left out (%, mean over subjects)",
    )
    for (row, column), value in np.ndenumerate(removed.to_numpy()):
        axes[2].text(column, row, f"{value:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axes[2])
    fig.suptitle(f"Choosing the minimum wall thickness of the relative change (n = {n_subjects})", fontsize=13)
    return fig


def parse_args() -> argparse.Namespace:
    """Command line arguments."""
    parser = argparse.ArgumentParser(description="How many vertices each minimum wall thickness would leave out.")
    parser.add_argument("--limits-mm", type=float, nargs="+", default=LIMITS_MM, help="Candidate minimum thicknesses.")
    parser.add_argument("--sample", type=int, default=SAMPLE, help="Matched vertices sampled per subject.")
    parser.add_argument("--workers", type=int, default=1, help="Number of subjects read in parallel.")
    add_match_argument(parser)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    limits = sorted(set(args.limits_mm))
    root, _ = load_environment()
    run_folder = match_run_folder(root, args.match)
    name = f"{SUMMARY_NAME}{match_suffix(args.match)}"
    cgps1_folder = Path(run_output_dir(root, "CGPS1", AORTA_EXCLUSION_MM))
    subjects = read_ids(run_folder / QC_FILE, list(DATASETS))
    subjects = subjects[[(run_folder / f"{a}_{b}" / DELTA_MESH).is_file() for a, b in pair_list(subjects)]]
    task = partial(check_task, run_folder=run_folder, cgps1_folder=cgps1_folder, limits=limits, sample=args.sample)
    results = run_subjects(task, pair_list(subjects), args.workers, lambda result: "checked")
    if not results:
        raise SystemExit("No difference mesh could be read; run mesh_delta.py first.")

    table = pd.concat([result["table"] for result in results], ignore_index=True)
    sample = np.concatenate([result["sample"] for result in results])
    table.to_csv(run_folder / SUBJECT_TABLE, index=False)
    summary = limit_summary(table, sample, limits)
    print(f"{len(results)} subjects, current MIN_THICKNESS_MM = {MIN_THICKNESS_MM:g} mm:")
    print(summary.round(2).to_string(index=False))

    figure_folder = Path(root) / FIGURE_FOLDER
    figure_folder.mkdir(parents=True, exist_ok=True)
    summary.to_csv(figure_folder / f"{name}.csv", index=False)
    figure = check_figure(table, sample, limits, len(results))
    figure.savefig(figure_folder / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Per subject table saved to: {run_folder / SUBJECT_TABLE}")
    print(f"Summary and figure saved to: {figure_folder / name}.csv/.png")
