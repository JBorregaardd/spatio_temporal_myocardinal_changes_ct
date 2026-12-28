#################################################################################################################################################
# This script takes as input the statistics_thickness_per_segment.csv and identifies outliers based on the median thickness values for each segment across all patients.
# It reads <output>/<dataset>_<aorta-exclusion-mm>/statistics/ (written by measurements/main_statistics_df.py) and saves the outliers to its outliers/ subfolder.
# e.g. uv run initial_data_investigation/outlier_analysis.py --dataset ImageCAS_1-200 --aorta-exclusion-mm 2.5
#################################################################################################################################################

import os
import sys
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from pipeline import AORTA_EXCLUSION_MM, run_output_dir  # noqa: E402
from spatio_temporal_myocardinal_changes_ct.plot_style import PALETTE, TEXT_COLOR, apply_style, light  # noqa: E402

BOX_COLOR = PALETTE[0]


def detect_outliers_per_segment(data):
    """
    Detect outliers separately for each segment using the IQR method.

    For each segment:
        lower bound = Q1 - 1.5 * IQR
        upper bound = Q3 + 1.5 * IQR

    Outliers are patients whose thickness is outside these bounds.
    """

    results = []

    for segment, segment_data in data.groupby("segment"):

        q1 = segment_data["median_thickness"].quantile(0.25)
        q3 = segment_data["median_thickness"].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = segment_data[
            (segment_data["median_thickness"] < lower_bound) |
            (segment_data["median_thickness"] > upper_bound)
        ].copy()

        outliers["lower_bound"] = lower_bound
        outliers["upper_bound"] = upper_bound

        results.append(outliers)

    if results:
        return pd.concat(results, ignore_index=True)

    return pd.DataFrame()


def box_style() -> dict:
    """Keyword arguments of ``Axes.boxplot`` in the repo's style: light blue boxes outlined in blue.

    Returns:
        The keyword arguments; the outliers (1.5 IQR) are drawn as small blue dots.
    """
    return {
        "widths": 0.6,
        "patch_artist": True,
        "boxprops": {"facecolor": light(BOX_COLOR), "edgecolor": BOX_COLOR},
        "medianprops": {"color": TEXT_COLOR, "linewidth": 1.6},
        "whiskerprops": {"color": BOX_COLOR},
        "capprops": {"color": BOX_COLOR},
        "flierprops": {"marker": "o", "markersize": 3, "markerfacecolor": BOX_COLOR, "markeredgecolor": "none"},
    }


def plot_segment(data: pd.DataFrame, segment: int, output_path: str) -> None:
    """Boxplot of the median thickness of one segment across patients, with every patient as a dot.

    Args:
        data: One row per patient and segment with ``segment`` and ``median_thickness``.
        segment: AHA segment to plot.
        output_path: Where to save the figure.
    """
    values = data.loc[data["segment"] == segment, "median_thickness"].dropna()
    fig, ax = plt.subplots(figsize=(4, 6), layout="constrained")
    style = box_style()
    style["showfliers"] = False
    ax.boxplot(values, tick_labels=[str(segment)], **style)
    ax.scatter([1] * len(values), values, color=BOX_COLOR, alpha=0.5, s=12, linewidths=0, zorder=3)
    ax.set_xlabel("AHA segment")
    ax.set_ylabel("Median thickness (mm)")
    fig.savefig(output_path)
    plt.close(fig)


def plot_all_segments(data: pd.DataFrame, output_path: str) -> None:
    """Boxplots of the median thickness of every segment across patients; the dots are the outliers (1.5 IQR).

    Args:
        data: One row per patient and segment with ``segment`` and ``median_thickness``.
        output_path: Where to save the figure.
    """
    segments = sorted(data["segment"].dropna().unique())
    values = [data.loc[data["segment"] == segment, "median_thickness"].dropna() for segment in segments]
    fig, ax = plt.subplots(figsize=(12, 5.5), layout="constrained")
    ax.boxplot(values, tick_labels=[str(int(segment)) for segment in segments], **box_style())
    ax.set_xlabel("AHA segment")
    ax.set_ylabel("Median thickness (mm)")
    ax.set_ylim(bottom=0)
    fig.savefig(output_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Find per-segment thickness outliers in one pipeline run.")
    parser.add_argument("--dataset", required=True,
                        help="Dataset name of the pipeline run to analyse, as given to main_pipeline.py.")
    parser.add_argument("--aorta-exclusion-mm", type=float, default=AORTA_EXCLUSION_MM,
                        help=f"Aortic exclusion distance of the run to analyse (default: {AORTA_EXCLUSION_MM}). "
                             f"Together with --dataset it selects <output-dir>/<dataset>_<aorta-exclusion-mm>.")
    parser.add_argument("--output-dir", default=None,
                        help="Parent of the run folders (default: <PROJECT_ROOT>/output).")
    return parser.parse_args()


def main():
    """Find the per-segment thickness outliers of one run, save them and plot the thickness of every segment."""
    apply_style()
    args = parse_args()

    # Find project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    load_dotenv(os.path.join(project_root, ".env"))
    root = os.environ["PROJECT_ROOT"]

    statistics_folder = os.path.join(
        run_output_dir(root, args.dataset, args.aorta_exclusion_mm, args.output_dir), "statistics"
    )
    path = os.path.join(statistics_folder, "statistics_thickness_per_segment.csv")
    if not os.path.isfile(path):
        raise SystemExit(f"{path} not found; run measurements/main_statistics_df.py with the same --dataset first.")

    data = pd.read_csv(path, dtype={"patient_id": str})
    print(f"Number of patients: {data['patient_id'].nunique()}")
    output_folder = os.path.join(statistics_folder, "outliers")
    os.makedirs(output_folder, exist_ok=True)

    # --------------------------------------------------
    # Detect outliers
    # --------------------------------------------------
    outliers = detect_outliers_per_segment(data)

    print("\nOutlier detection")
    print("-----------------")
    print(f"Total number of outliers: {len(outliers)}")

    outlier_csv = os.path.join(output_folder,"outliers.csv")
    outliers.to_csv(outlier_csv,index=False)
    print(f"Outliers saved to: {outlier_csv}")

    # --------------------------------------------------
    # Print summary
    # --------------------------------------------------

    print("\nOutliers per segment:")

    if len(outliers) > 0:
        summary = (
            outliers
            .groupby("segment")
            .size()
            .reset_index(name="number_of_outliers")
        )

        print(summary.to_string(index=False))

    else:
        print("No outliers detected.")

    # --------------------------------------------------
    # Create plots for each segment
    # --------------------------------------------------

    plot_path = os.path.join(output_folder, "thickness_by_segment.png")
    plot_all_segments(data, plot_path)
    print(f"Plot saved to: {plot_path}")


if __name__ == "__main__":
    main()