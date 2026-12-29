#################################################################################################################################################
# Sensitivity analysis for the aortic exclusion distance used with utils.aorta_distance_at_points.
# For every finished patient it sweeps the exclusion distance, drops mesh vertices closer than that to the aorta, and recomputes the
# per-segment thickness exactly like the pipeline's thickness.json (mesh vertices -> nearest myocardium_17 point -> segment). It writes
# CSVs and a figure that show how the segment bordering the aorta recovers relative to its neighbours, how many of its measurements are
# lost, and how much the other segments move, so a sweet spot for the distance can be chosen.
# It reads the pipeline run folder <output>/<DATASET>_<AORTA_EXCLUSION_MM>mm and saves to <run folder>/statistics/aorta_sensitivity.
# Any run folder works, since dist_source.vtk is written before the pipeline applies its aortic exclusion. The segmentations are found with
# the <DATASET>_SEGMENTATION_* variables (e.g. CGPS10_SEGMENTATION_FOLDER), else SEGMENTATION_FOLDER and SEGMENTATION_PATTERN.
# e.g. uv run initial_data_investigation/aorta_sensitivity_analysis.py --dataset CGPS10 --aorta-exclusion-mm 2.5
#################################################################################################################################################

import argparse
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.spatial import cKDTree
from vtk.util.numpy_support import vtk_to_numpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from pipeline import AORTA_EXCLUSION_MM, DataSource, dataset_inputs, load_environment, run_output_dir  # noqa: E402
from utils import utils  # noqa: E402
from spatio_temporal_myocardinal_changes_ct.plot_style import MUTED_COLOR, PALETTE, apply_style, light  # noqa: E402

FINISHED_MARKER = "done.json"
SEGMENTS = range(1, 18)
DEFAULT_THRESHOLDS = [float(t) for t in np.arange(0.0, 8.01, 0.5)]
PROFILE_BIN_MM = 0.5
OUTPUT_SUBFOLDER = os.path.join("statistics", "aorta_sensitivity")

TARGET_COLOR = PALETTE[0]
OTHER_COLOR = PALETTE[1]


def vertex_segments(vertices: np.ndarray, folder: str) -> np.ndarray:
    """AHA segment of each thickness mesh vertex, exactly as the pipeline assigns them for ``thickness.json``.

    Like ``thickness_estimation.thickness_in_17_seg``, each vertex gets the label of its nearest point on
    ``surfaces/myocardium_17.vtk``.

    Args:
        vertices: (N, 3) vertices of ``surfaces/dist_source.vtk``.
        folder: The patient's pipeline output folder.

    Returns:
        (N,) segment label of each vertex.
    """
    mesh_17 = utils.read_vtk_mesh(os.path.join(folder, "surfaces", "myocardium_17.vtk"))
    seg_points = vtk_to_numpy(mesh_17.GetPoints().GetData()).astype(np.float64)
    seg_labels = vtk_to_numpy(mesh_17.GetPointData().GetScalars()).astype(np.float64)
    _, closest = cKDTree(seg_points).query(vertices, workers=utils.num_threads())
    return seg_labels[closest].astype(np.int64)


def analyse_patient(
    patient_id: str,
    output_dir: str,
    data: DataSource,
    thresholds: list[float],
) -> tuple[list[dict], list[dict]]:
    """Per-segment thickness for every exclusion distance, plus a thickness-vs-aorta-distance profile.

    Thickness values are the vertex scalars of ``dist_source.vtk``, grouped by segment like the pipeline's
    ``thickness.json``, so a threshold equal to the run's aortic exclusion distance reproduces ``thickness.json`` and 0
    reproduces it without the exclusion.

    Args:
        patient_id: Dataset id.
        output_dir: The pipeline run folder, containing ``<patient_id>/``.
        data: Location and naming of the segmentations.
        thresholds: Exclusion distances in mm.

    Returns:
        Tuple of (per-threshold per-segment rows, per-segment per-distance-bin profile rows).
    """
    folder = os.path.join(output_dir, patient_id)
    heart = sitk.ReadImage(data.segmentation_path(patient_id))
    mesh = utils.read_vtk_mesh(os.path.join(folder, "surfaces", "dist_source.vtk"))

    vertices = vtk_to_numpy(mesh.GetPoints().GetData()).astype(np.float64)
    thickness = vtk_to_numpy(mesh.GetPointData().GetScalars()).astype(np.float64)
    vertex_distance = utils.aorta_distance_at_points(heart, vertices, max(thresholds))
    segment = vertex_segments(vertices, folder)

    rows = []
    for threshold in thresholds:
        keep = vertex_distance > threshold if threshold > 0 else np.ones(len(vertices), dtype=bool)
        for seg in SEGMENTS:
            seg_values = thickness[keep & (segment == seg)]
            rows.append(
                {
                    "patient_id": patient_id,
                    "threshold_mm": threshold,
                    "segment": seg,
                    "n_vertices": len(seg_values),
                    "median_thickness": np.median(seg_values) if len(seg_values) else np.nan,
                    "mean_thickness": np.mean(seg_values) if len(seg_values) else np.nan,
                    "vertices_removed_fraction": 1 - keep.mean(),
                }
            )

    bin_index = np.floor(np.minimum(vertex_distance, max(thresholds)) / PROFILE_BIN_MM).astype(int)
    profile = []
    for seg in SEGMENTS:
        for b in np.unique(bin_index[segment == seg]):
            in_bin = (segment == seg) & (bin_index == b)
            profile.append(
                {
                    "patient_id": patient_id,
                    "segment": seg,
                    "distance_bin_mm": b * PROFILE_BIN_MM,
                    "n_vertices": int(in_bin.sum()),
                    "median_thickness": float(np.median(thickness[in_bin])),
                }
            )
    return rows, profile


def _analyse_patient_safely(patient_id: str, *args) -> tuple[str, list[dict] | None, list[dict] | None, str, float]:
    start = time.perf_counter()
    try:
        rows, profile = analyse_patient(patient_id, *args)
        return patient_id, rows, profile, "", time.perf_counter() - start
    except Exception:
        return patient_id, None, None, traceback.format_exc(), time.perf_counter() - start


def summarise(data: pd.DataFrame, target: int, neighbours: list[int]) -> pd.DataFrame:
    """Per-patient sensitivity metrics for every threshold.

    Args:
        data: Per-threshold per-segment rows from ``analyse_patient``.
        target: Segment bordering the aorta.
        neighbours: Segments the target is compared against.

    Returns:
        One row per patient and threshold with the target-vs-neighbour gap (mm), the fraction of the target segment's
        thickness measurements lost relative to no exclusion, and the largest absolute change in any other segment's
        median (mm).
    """
    medians = data.pivot_table(index=["patient_id", "threshold_mm"], columns="segment", values="median_thickness")
    vertices = data.pivot_table(index=["patient_id", "threshold_mm"], columns="segment", values="n_vertices")
    baseline_medians = medians.xs(0.0, level="threshold_mm")
    baseline_vertices = vertices.xs(0.0, level="threshold_mm")

    others = [seg for seg in medians.columns if seg != target and seg != 17]
    patient_index = medians.index.get_level_values("patient_id")
    shift = (medians[others] - baseline_medians.loc[patient_index, others].to_numpy()).abs()

    baseline_target = baseline_vertices.loc[patient_index, target].to_numpy()
    return pd.DataFrame(
        {
            "target_gap_mm": medians[target] - medians[neighbours].mean(axis=1),
            "target_vertices_lost_fraction": 1 - vertices[target] / baseline_target,
            "max_other_shift_mm": shift.max(axis=1),
            "target_empty": vertices[target] == 0,
        }
    ).reset_index()


def suggest_threshold(summary: pd.DataFrame, tolerance_mm: float) -> float:
    """Smallest threshold whose median target gap is within ``tolerance_mm`` of the gap at the largest threshold.

    Args:
        summary: Output of ``summarise``.
        tolerance_mm: How close to the plateau the gap must be.

    Returns:
        The suggested exclusion distance in mm.
    """
    gap = summary.groupby("threshold_mm")["target_gap_mm"].median()
    return float(gap.index[(gap - gap.iloc[-1]).abs() <= tolerance_mm].min())


def _band(ax: plt.Axes, x: np.ndarray, grouped: pd.core.groupby.SeriesGroupBy, color: str) -> tuple:
    """Draw the median of each group as a line with markers and its interquartile range as a light band.

    Args:
        ax: Axes to draw on.
        x: Position of each group.
        grouped: Values grouped by position.
        color: Colour of the line; the band is a light tint of it.

    Returns:
        The band and the line, as one legend handle.
    """
    band = ax.fill_between(x, grouped.quantile(0.25), grouped.quantile(0.75), color=light(color), linewidth=0)
    (line,) = ax.plot(x, grouped.median(), color=color, linewidth=2, marker="o", markersize=5)
    return band, line


def _legend(ax: plt.Axes, bands: list[tuple[tuple, str]]) -> None:
    """Legend of the bands drawn with ``_band`` followed by the other labelled artists of the panel.

    Args:
        ax: Axes of the legend.
        bands: Handle from ``_band`` and its label, per band.
    """
    handles, labels = ax.get_legend_handles_labels()
    ax.legend([handle for handle, _ in bands] + handles, [label for _, label in bands] + labels, loc="best")


def plot_sensitivity(
    summary: pd.DataFrame,
    profile: pd.DataFrame,
    target: int,
    neighbours: list[int],
    suggested: float,
    output_path: str,
) -> None:
    """Four-panel figure: target gap, target measurements lost, other-segment shift, and thickness vs aorta distance.

    Args:
        summary: Output of ``summarise``.
        profile: Profile rows from ``analyse_patient``.
        target: Segment bordering the aorta.
        neighbours: Segments the target is compared against.
        suggested: Threshold to mark on the sweep panels.
        output_path: PNG path.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    by_threshold = summary.groupby("threshold_mm")
    x = np.array(sorted(summary["threshold_mm"].unique()))
    neighbour_text = "/".join(str(n) for n in neighbours)

    median_label = "Median of the patients (IQR band)"
    bands = {}
    ax = axes[0, 0]
    bands[ax] = [(_band(ax, x, by_threshold["target_gap_mm"], TARGET_COLOR), median_label)]
    ax.axhline(0, color=MUTED_COLOR, linewidth=1, label="No difference")
    ax.set_ylabel(f"Segment {target} minus mean of {neighbour_text} (mm)")

    ax = axes[0, 1]
    lost = summary.assign(target_vertices_lost_fraction=summary["target_vertices_lost_fraction"] * 100)
    lost_band = _band(ax, x, lost.groupby("threshold_mm")["target_vertices_lost_fraction"], TARGET_COLOR)
    bands[ax] = [(lost_band, median_label)]
    ax.set_ylabel(f"Segment {target} measurements removed (%)")
    ax.set_ylim(bottom=0)

    ax = axes[1, 0]
    shift = by_threshold["max_other_shift_mm"]
    ax.plot(x, shift.median(), color=TARGET_COLOR, linewidth=2, marker="o", markersize=5, label="Median")
    ax.plot(x, shift.quantile(0.95), color=TARGET_COLOR, linewidth=2, linestyle="--", marker="o", markersize=5,
            label="95th percentile")
    ax.set_ylabel("Largest change in another segment (mm)")
    ax.set_ylim(bottom=0)

    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.axvline(
            suggested, color=MUTED_COLOR, linewidth=1, linestyle=":", label=f"Suggested distance ({suggested:g} mm)"
        )
        ax.set_xlabel("Exclusion distance to aorta (mm)")
        _legend(ax, bands.get(ax, []))

    ax = axes[1, 1]
    profile_bands = []
    per_patient = profile.assign(group=np.where(profile["segment"] == target, "target", "other"))
    per_patient = per_patient[per_patient["segment"] != 17]
    per_patient = per_patient.groupby(["group", "patient_id", "distance_bin_mm"])["median_thickness"].median()
    top_bin = profile["distance_bin_mm"].max()
    for group, color, label in (
        ("target", TARGET_COLOR, f"Segment {target}, median (IQR band)"),
        ("other", OTHER_COLOR, f"Segments 1-16 except {target}, median (IQR band)"),
    ):
        if group not in per_patient.index.get_level_values("group"):
            continue
        curve = per_patient.loc[group].groupby("distance_bin_mm")
        bins = np.array(sorted(curve.groups)) + PROFILE_BIN_MM / 2
        bins[-1] = top_bin + PROFILE_BIN_MM
        profile_bands.append((_band(ax, bins, curve, color), label))
    ax.set_xlabel(f"Distance to aorta without exclusion (mm; last point = beyond {top_bin:g})")
    ax.set_ylabel("Thickness (mm)")
    ax.set_ylim(bottom=0)
    _legend(ax, profile_bands)

    fig.savefig(output_path)
    plt.close(fig)


def find_finished_patients(output_dir: str) -> list[str]:
    """Patients whose pipeline run completed, i.e. whose output folder has ``done.json``."""
    ids = [name for name in os.listdir(output_dir) if os.path.isfile(os.path.join(output_dir, name, FINISHED_MARKER))]
    return sorted(ids, key=lambda pid: (0, int(pid), "") if pid.isdigit() else (1, 0, pid))


def main() -> None:
    """Parse arguments, run the sweep for the selected patients, and write the CSVs and figure."""
    apply_style()
    parser = argparse.ArgumentParser(description="Sensitivity analysis of the aortic exclusion distance.")
    parser.add_argument("--dataset", required=True,
                        help="Dataset name of the pipeline run to analyse; reads <output-dir>/<dataset>_<mm>mm.")
    parser.add_argument("--aorta-exclusion-mm", type=float, default=AORTA_EXCLUSION_MM,
                        help=f"Aortic exclusion distance of the pipeline run, only used to find its folder "
                             f"(default: {AORTA_EXCLUSION_MM}).")
    parser.add_argument("--output-dir", default=None,
                        help="Parent of the run folders (default: <PROJECT_ROOT>/output).")
    parser.add_argument(
        "--patient-ids", nargs="+", default=None, help="Patients to include (default: every patient with done.json)."
    )
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=DEFAULT_THRESHOLDS,
        help="Exclusion distances in mm; 0 (no exclusion) is always added as the baseline.",
    )
    parser.add_argument(
        "--target-segment", type=int, default=2, help="Segment bordering the aorta (default: 2, AHA anteroseptal)."
    )
    parser.add_argument(
        "--neighbour-segments",
        nargs="+",
        type=int,
        default=[1, 3],
        help="Segments the target is compared against (default: 1 3).",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.25,
        help="Suggest the smallest distance whose median gap is within this many mm of the plateau.",
    )
    parser.add_argument("--workers", type=int, default=1, help="Patients analysed in parallel (default: 1).")
    parser.add_argument(
        "--plot-only", action="store_true", help="Skip the sweep and replot from the CSVs written by a previous run."
    )
    args = parser.parse_args()

    root, data = load_environment()
    data = dataset_inputs(args.dataset, data)
    output_dir = run_output_dir(root, args.dataset, args.aorta_exclusion_mm, args.output_dir)
    if not os.path.isdir(output_dir):
        raise SystemExit(f"Pipeline run folder not found: {output_dir}")
    print(f"Reading pipeline run: {output_dir}")

    save_dir = os.path.join(output_dir, OUTPUT_SUBFOLDER)
    os.makedirs(save_dir, exist_ok=True)
    segments_csv = os.path.join(save_dir, "thickness_per_threshold.csv")
    profile_csv = os.path.join(save_dir, "thickness_vs_aorta_distance.csv")

    if args.plot_only:
        data, profile = pd.read_csv(segments_csv), pd.read_csv(profile_csv)
        data["patient_id"] = data["patient_id"].astype(str)
        profile["patient_id"] = profile["patient_id"].astype(str)
    else:
        thresholds = sorted({0.0, *args.thresholds})
        patient_ids = args.patient_ids or find_finished_patients(output_dir)
        print(
            f"Sweeping {len(thresholds)} distances for {len(patient_ids)} patient(s) with {args.workers} worker(s)..."
        )
        jobs = [(pid, output_dir, data, thresholds) for pid in patient_ids]
        rows, profiles, failed = [], [], {}

        def record(done: int, outcome: tuple) -> None:
            pid, patient_rows, patient_profile, error, seconds = outcome
            if error:
                failed[pid] = error
            else:
                rows.extend(patient_rows)
                profiles.extend(patient_profile)
            print(f"  [{done}/{len(jobs)}] patient {pid} {'FAILED' if error else 'done'} ({seconds:.0f}s)", flush=True)

        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(_analyse_patient_safely, *job) for job in jobs]
                for done, future in enumerate(as_completed(futures), 1):
                    record(done, future.result())
        else:
            for done, job in enumerate(jobs, 1):
                record(done, _analyse_patient_safely(*job))

        for pid, error in failed.items():
            print(f"--- patient {pid} failed: {error.strip().splitlines()[-1]}")
        if not rows:
            raise SystemExit("No patients were analysed.")
        data, profile = pd.DataFrame(rows), pd.DataFrame(profiles)
        data.to_csv(segments_csv, index=False)
        profile.to_csv(profile_csv, index=False)

    summary = summarise(data, args.target_segment, args.neighbour_segments)
    summary.to_csv(os.path.join(save_dir, "summary_per_patient.csv"), index=False)
    suggested = suggest_threshold(summary, args.tolerance)

    table = (
        summary.groupby("threshold_mm")
        .agg(
            gap_median=("target_gap_mm", "median"),
            gap_q25=("target_gap_mm", lambda s: s.quantile(0.25)),
            gap_q75=("target_gap_mm", lambda s: s.quantile(0.75)),
            vertices_lost_median_pct=("target_vertices_lost_fraction", lambda s: 100 * s.median()),
            vertices_lost_max_pct=("target_vertices_lost_fraction", lambda s: 100 * s.max()),
            other_shift_median=("max_other_shift_mm", "median"),
            other_shift_p95=("max_other_shift_mm", lambda s: s.quantile(0.95)),
            patients_target_empty=("target_empty", "sum"),
        )
        .round(3)
    )
    table.to_csv(os.path.join(save_dir, "summary_per_threshold.csv"))

    plot_path = os.path.join(save_dir, "aorta_exclusion_sensitivity.png")
    plot_sensitivity(summary, profile, args.target_segment, args.neighbour_segments, suggested, plot_path)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table)
    print(f"Suggested exclusion distance: {suggested:g} mm (median gap within {args.tolerance:g} mm of the plateau)")
    print(f"Results for {summary['patient_id'].nunique()} patient(s) saved to: {save_dir}")


if __name__ == "__main__":
    main()
