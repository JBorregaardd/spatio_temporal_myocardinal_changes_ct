#################################################################################################################################################
# This script takes as input the statistics_thickness_per_segment.csv and creates scatter plots for
# the mean/median thickness and the volume/median thickness of each segment across all patients, coloured by AHA level.
# It reads <output>/<dataset>_<aorta-exclusion-mm>/statistics/ (written by measurements/main_statistics_df.py) and saves the plot there.
# e.g. uv run initial_data_investigation/scatter_analysis.py --dataset ImageCAS_1-200 --aorta-exclusion-mm 2.5
#################################################################################################################################################

import os
import sys
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from pipeline import AORTA_EXCLUSION_MM, run_output_dir  # noqa: E402
from spatio_temporal_myocardinal_changes_ct.plot_style import SEQUENTIAL_CMAP, apply_style  # noqa: E402

LEVELS = {"Basal (1-6)": range(1, 7), "Mid (7-12)": range(7, 13), "Apical (13-16)": range(13, 17), "Apex (17)": [17]}


def plot_volume_vs_thickness(data: pd.DataFrame, output_path: str) -> None:
    """Scatter plots of mean against median thickness and of volume against median thickness, one dot per segment.

    The segments are coloured by their AHA level (basal, mid, apical, apex) in shades of one hue, from light at the
    base to dark at the apex.

    Args:
        data: One row per patient and segment with ``segment``, ``mean_thickness``, ``median_thickness`` and
            ``volume_ml``.
        output_path: Where to save the figure.
    """
    fig, (ax_mean, ax_volume) = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True, layout="constrained")
    colors = SEQUENTIAL_CMAP(np.linspace(0.4, 0.95, len(LEVELS)))
    for (level, segments), color in zip(LEVELS.items(), colors):
        level_data = data[data["segment"].isin(segments)]
        style = {"color": color, "alpha": 0.6, "s": 14, "linewidths": 0}
        ax_mean.scatter(level_data["mean_thickness"], level_data["median_thickness"], label=level, **style)
        ax_volume.scatter(level_data["volume_ml"], level_data["median_thickness"], **style)

    ax_mean.set_xlabel("Mean thickness (mm)")
    ax_mean.set_ylabel("Median thickness (mm)")
    ax_volume.set_xlabel("Segment volume (mL)")
    fig.legend(title="AHA segments", loc="outside right center", markerscale=2)
    fig.savefig(output_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Scatter plots of per-segment thickness and volume for one run.")
    parser.add_argument("--dataset", required=True,
                        help="Dataset name of the pipeline run to analyse, as given to main_pipeline.py.")
    parser.add_argument("--aorta-exclusion-mm", type=float, default=AORTA_EXCLUSION_MM,
                        help=f"Aortic exclusion distance of the run to analyse (default: {AORTA_EXCLUSION_MM}). "
                             f"Together with --dataset it selects <output-dir>/<dataset>_<aorta-exclusion-mm>.")
    parser.add_argument("--output-dir", default=None,
                        help="Parent of the run folders (default: <PROJECT_ROOT>/output).")
    return parser.parse_args()


def main():
    """Read the per-segment statistics of one run and save the scatter plots next to them."""
    apply_style()
    args = parse_args()

    # Find project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    load_dotenv(os.path.join(project_root, ".env"))
    root = os.environ["PROJECT_ROOT"]

    # Input CSV
    output_folder = os.path.join(
        run_output_dir(root, args.dataset, args.aorta_exclusion_mm, args.output_dir),
        "statistics"
    )
    path = os.path.join(output_folder, "statistics_thickness_per_segment.csv")
    if not os.path.isfile(path):
        raise SystemExit(f"{path} not found; run measurements/main_statistics_df.py with the same --dataset first.")

    data = pd.read_csv(path, dtype={"patient_id": str})

    print(f"Number of patients: {data['patient_id'].nunique()}")

    os.makedirs(output_folder, exist_ok=True)

    # Create plot
    plot_path = os.path.join(
        output_folder,
        "volume_vs_median_thickness.png"
    )

    plot_volume_vs_thickness(
        data,
        plot_path
    )

    print(f"Plot saved to: {plot_path}")


if __name__ == "__main__":
    main()