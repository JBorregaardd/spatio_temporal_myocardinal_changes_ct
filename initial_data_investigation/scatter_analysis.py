#################################################################################################################################################
# This script takes as input the statistics_thickness_per_segment.csv and creates a scatter plot of the mean against the median
# thickness of segments 1-16 (the apex, 17, is left out) across all patients, each segment in its own colour (hue by ring: basal blue,
# mid vermilion, apical ochre; lighter along the ring, segment 1 darkest), with the identity line. It reads <output>/<dataset>_<aorta-exclusion-mm>/statistics/ (written by measurements/main_statistics_df.py)
# and saves mean_vs_median_thickness.png there.
# e.g. uv run initial_data_investigation/scatter_analysis.py --dataset ImageCAS_1-200 --aorta-exclusion-mm 2.5
#################################################################################################################################################

import os
import sys
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from dotenv import load_dotenv

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from pipeline import AORTA_EXCLUSION_MM, run_output_dir  # noqa: E402
from spatio_temporal_myocardinal_changes_ct.plot_style import (  # noqa: E402
    FONT_SIZE,
    MUTED_COLOR,
    PALETTE,
    apply_style,
    light,
)

SEGMENTS = list(range(1, 17))
RINGS = {"basal": range(1, 7), "mid": range(7, 13), "apical": range(13, 17)}
MAX_LIGHTENING = 0.6
FIGURE_SIZE = (4.6, 4.6)
IDENTITY_LEGEND_HEIGHT = 0.09
PLOT_NAME = "mean_vs_median_thickness.png"


def segment_colors() -> dict[int, str]:
    """Colour of each segment 1-16: the ring's hue of ``PALETTE``, lighter for every next segment of the ring.

    Returns:
        Segment number to its colour.
    """
    colors = {}
    for hue, segments in zip(PALETTE, RINGS.values()):
        for amount, segment in zip(np.linspace(0, MAX_LIGHTENING, len(segments)), segments):
            colors[segment] = light(hue, amount)
    return colors


def plot_mean_vs_median(data: pd.DataFrame, output_path: str) -> None:
    """Scatter plot of the mean against the median thickness, one dot per patient and segment 1-16 (no apex).

    The ring sets the hue (basal blue, mid vermilion, apical ochre: ``PALETTE[:3]``) and the position in the ring the
    shade, from the full colour (first segment of the ring, so segment 1 is the darkest) to a light tint, so
    neighbouring segments are told apart. The identity line is drawn for reference.

    Args:
        data: One row per patient and segment with ``segment``, ``mean_thickness`` and ``median_thickness``.
        output_path: Where to save the figure.
    """
    data = data[data["segment"].isin(SEGMENTS)].dropna(subset=["mean_thickness", "median_thickness"])
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout="constrained")
    ax.set_box_aspect(1)
    for segment, color in segment_colors().items():
        segment_data = data[data["segment"] == segment]
        ax.scatter(
            segment_data["mean_thickness"],
            segment_data["median_thickness"],
            color=color,
            alpha=0.7,
            s=10,
            linewidths=0,
            label=str(segment),
        )
    low = np.floor(min(data["mean_thickness"].min(), data["median_thickness"].min()))
    high = np.ceil(max(data["mean_thickness"].max(), data["median_thickness"].max()))
    ax.plot([low, high], [low, high], color=MUTED_COLOR, linewidth=1, label="Identity line", zorder=0)
    ax.set(xlim=(low, high), ylim=(low, high))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.set_xlabel("Mean segment thickness (mm)")
    ax.set_ylabel("Median segment thickness (mm)")
    handles, labels = ax.get_legend_handles_labels()
    segment_legend = ax.legend(
        handles[: len(SEGMENTS)],
        labels[: len(SEGMENTS)],
        title="AHA segment",
        loc="lower right",
        bbox_to_anchor=(1, IDENTITY_LEGEND_HEIGHT),
        borderaxespad=0,
        ncol=2,
        markerscale=1.3,
        handlelength=0.8,
        fontsize=FONT_SIZE,
        title_fontsize=FONT_SIZE,
        columnspacing=0.4,
        handletextpad=0.2,
        labelspacing=0.2,
    )
    ax.add_artist(segment_legend)
    fig.canvas.draw()
    box = segment_legend.get_window_extent().transformed(ax.transAxes.inverted())
    ax.legend(
        handles[len(SEGMENTS) :],
        labels[len(SEGMENTS) :],
        loc="upper left",
        bbox_to_anchor=(box.x0, box.y0),
        borderaxespad=0,
        handlelength=1.2,
        handletextpad=0.3,
        fontsize=FONT_SIZE,
    )
    fig.savefig(output_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Scatter plot of the mean against the median segment thickness of one run.")
    parser.add_argument("--dataset", required=True,
                        help="Dataset name of the pipeline run to analyse, as given to main_pipeline.py.")
    parser.add_argument("--aorta-exclusion-mm", type=float, default=AORTA_EXCLUSION_MM,
                        help=f"Aortic exclusion distance of the run to analyse (default: {AORTA_EXCLUSION_MM}). "
                             f"Together with --dataset it selects <output-dir>/<dataset>_<aorta-exclusion-mm>.")
    parser.add_argument("--output-dir", default=None,
                        help="Parent of the run folders (default: <PROJECT_ROOT>/output).")
    return parser.parse_args()


def main():
    """Read the per-segment statistics of one run and save the scatter plot next to them."""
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
    plot_path = os.path.join(output_folder, PLOT_NAME)
    plot_mean_vs_median(data, plot_path)

    print(f"Plot saved to: {plot_path}")


if __name__ == "__main__":
    main()