#################################################################################################################################################
# This script plots the distribution of the ejection fraction in CFA-2 from four approaches, one histogram per panel on a shared EF axis:
#   true EF       from the true EDV and ESV (maximum and minimum LV volume over the 20 grid phases)
#   EF_best       the uncorrected proxy, best phase LV volume to the ES volume
#   Isma'eel      the paper's conversion, 0.782 * EF_best + 20.76
#   EF_corr       our volumes_plus model, EDV predicted from the best phase volume, its % R-R and the LV myocardium volume, ESV as measured
# Every method's panel has the true EF as an outline. The predictions are the cross-validated ones of cfa/ef_calibration.py
# (predictions.csv), so no patient's EF comes from a model fitted on that patient; the ES steps (own end-systole -5/0/+5%) are weighted
# as in the calibration, so each patient counts once. Each panel gives the mean and SD and the Wasserstein distance to the true EF (the
# mean shift of EF needed to turn one distribution into the other, in EF points).
# Saves ef_distributions.png/.pdf and ef_distributions.csv (the statistics) in <PROJECT_ROOT>/df/cfa/ef_calibration_<timing>/.
# e.g. uv run cfa/ef_distributions.py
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
from scipy.stats import wasserstein_distance  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "cfa"))

from ef_calibration import RESULT_FOLDER  # noqa: E402
from pipeline import load_environment  # noqa: E402
from volume_curves import OUTPUT_FOLDER  # noqa: E402

APPROACHES = {
    "ef_true": "True EF (end-diastole to end-systole)",
    "pred_uncorrected": r"Uncorrected, $EF_{best}$ (best phase to end-systole)",
    "pred_paper": r"Isma'eel et al., $0.782\,EF_{best} + 20.76$",
    "pred_volumes_plus": r"Ours, $EF_{corr}$ (corrected end-diastolic volume)",
}
TRUE_COLOR = "#666666"
METHOD_COLOR = "#257de0"
TEXT_COLOR = "#191919"
BIN_WIDTH = 2.0


def weighted_stats(values: np.ndarray, weights: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Weighted mean, SD and Wasserstein distance to the true EF of one approach.

    Args:
        values: EF of every row (percent).
        weights: Row weights.
        truth: True EF of every row (percent).

    Returns:
        ``mean``, ``sd``, ``p5``, ``median``, ``p95`` and ``wasserstein`` (EF points; 0 for the true EF itself).
    """
    w = weights / weights.sum()
    mean = float(np.sum(w * values))
    order = np.argsort(values)
    cumulative = np.cumsum(w[order]) - w[order] / 2
    quantiles = np.interp([0.05, 0.5, 0.95], cumulative, values[order])
    return {
        "mean": mean,
        "sd": float(np.sqrt(np.sum(w * (values - mean) ** 2))),
        "p5": float(quantiles[0]),
        "median": float(quantiles[1]),
        "p95": float(quantiles[2]),
        "wasserstein": float(wasserstein_distance(values, truth, w, w)),
    }


def distribution_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Statistics of every approach.

    Args:
        predictions: ``predictions.csv`` of ``ef_calibration.py``.

    Returns:
        One row per approach with ``approach``, ``label``, ``n_patients`` and the output of ``weighted_stats``.
    """
    weights, truth = predictions["weight"].to_numpy(dtype=float), predictions["ef_true"].to_numpy(dtype=float)
    return pd.DataFrame(
        [
            {
                "approach": column,
                "label": label,
                "n_patients": predictions["patient_id"].nunique(),
                **weighted_stats(predictions[column].to_numpy(dtype=float), weights, truth),
            }
            for column, label in APPROACHES.items()
        ]
    )


def plot(predictions: pd.DataFrame, stats: pd.DataFrame, path: Path) -> None:
    """Histograms of the approaches on a shared EF axis, each method with the true EF as an outline.

    Args:
        predictions: ``predictions.csv`` of ``ef_calibration.py``.
        stats: Output of ``distribution_table``.
        path: Output PNG; a PDF is saved next to it.
    """
    weights = predictions["weight"].to_numpy(dtype=float)
    weights = weights / predictions.groupby("patient_id")["weight"].transform("sum").to_numpy()
    values = predictions[list(APPROACHES)].to_numpy(dtype=float)
    low = np.floor(np.nanpercentile(values, 0.2) / BIN_WIDTH) * BIN_WIDTH
    high = np.ceil(np.nanpercentile(values, 99.8) / BIN_WIDTH) * BIN_WIDTH
    bins = np.arange(low, high + BIN_WIDTH, BIN_WIDTH)
    truth = predictions["ef_true"].to_numpy(dtype=float)
    true_counts = np.histogram(np.clip(truth, low, high), bins, weights=weights)[0]
    ymax = 1.08 * max(
        np.histogram(np.clip(predictions[column], low, high), bins, weights=weights)[0].max() for column in APPROACHES
    )

    fig, axes = plt.subplots(len(APPROACHES), 1, figsize=(6.4, 7.2), sharex=True, sharey=True)
    for ax, row in zip(axes, stats.itertuples()):
        is_true = row.approach == "ef_true"
        column = np.clip(predictions[row.approach].to_numpy(dtype=float), low, high)
        ax.hist(
            column,
            bins,
            weights=weights,
            color=TRUE_COLOR if is_true else METHOD_COLOR,
            alpha=0.45 if is_true else 0.8,
            edgecolor="white",
            linewidth=0.6,
        )
        if not is_true:
            ax.stairs(true_counts, bins, color=TRUE_COLOR, linewidth=1.4, label="True EF")
            ax.axvline(stats.loc[0, "mean"], color=TRUE_COLOR, linewidth=1, linestyle="--")
        ax.axvline(row.mean, color=TEXT_COLOR if is_true else METHOD_COLOR, linewidth=1.2)
        text = f"mean {row.mean:.1f} ± {row.sd:.1f}"
        if not is_true:
            text += f"\nWasserstein to true {row.wasserstein:.1f}"
        ax.text(0.99, 0.92, text, transform=ax.transAxes, ha="right", va="top", fontsize=8, color=TEXT_COLOR)
        ax.set_title(row.label, loc="left", fontsize=9.5, color=TEXT_COLOR)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Patients", fontsize=8.5, color=TEXT_COLOR)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8, colors="#666666")
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[-1].set_xlabel("Ejection fraction (%)", fontsize=9, color=TEXT_COLOR)
    fig.suptitle(
        f"EF distribution in CFA-2 by approach (n = {stats.loc[0, 'n_patients']}, cross-validated)",
        fontsize=10.5,
        color=TEXT_COLOR,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    root, _ = load_environment()

    parser = argparse.ArgumentParser(
        description="Histograms of the CFA-2 EF from the true volumes and three estimates."
    )
    parser.add_argument("--es-timing", default="own", help="ef_calibration.py run to use (default: own).")
    args = parser.parse_args()

    output_dir = Path(root) / OUTPUT_FOLDER / f"{RESULT_FOLDER}_{args.es_timing}"
    predictions_path = output_dir / "predictions.csv"
    if not predictions_path.is_file():
        raise SystemExit(f"{predictions_path} not found. Run cfa/ef_calibration.py first.")
    predictions = pd.read_csv(predictions_path).dropna(subset=list(APPROACHES))

    stats = distribution_table(predictions)
    stats.to_csv(output_dir / "ef_distributions.csv", index=False)
    plot(predictions, stats, output_dir / "ef_distributions.png")
    print(stats.drop(columns="label").round(2).to_string(index=False))
    print(f"\nSaved in {output_dir}")
