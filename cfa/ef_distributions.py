#################################################################################################################################################
# This script plots the distribution of the ejection fraction in CFA-2 from four approaches, one histogram per panel on a shared EF axis:
#   true EF       from the true EDV and ESV (maximum and minimum LV volume over the 20 grid phases)
#   EF_best       the uncorrected proxy, best phase LV volume to the ES volume
#   Isma'eel      the paper's conversion, 0.782 * EF_best + 20.76
#   EF_corr       our volumes_plus model, EDV predicted from the best phase volume, its % R-R and the LV myocardium volume, ESV as measured
# One panel per estimate, each over the true EF in grey (no panel for the true EF itself). The predictions are the cross-validated
# ones of cfa/ef_calibration.py (predictions.csv), so no patient's EF comes from a model fitted on that patient; the ES steps (own end-systole -5/0/+5%) are weighted
# as in the calibration, so each patient counts once. Each panel's legend gives the mean ± SD of the true EF and of the estimate;
# ef_distributions.csv also has the Wasserstein distance to the true EF (the mean shift of EF needed to turn one distribution into the
# other, in EF points).
# A second figure, ef_agreement.png/.pdf, shows how well each estimate matches the true EF of the same patient: the estimated vs true EF,
# one panel per method, with the identity line, the bias and the 95% limits of agreement (weighted over the ES steps, as performance.csv);
# each patient is one point, at one ES step drawn with the calibration weights (--seed).
# Saves ef_distributions.png/.pdf, ef_distributions.csv (the statistics) and ef_agreement.png/.pdf in
# <PROJECT_ROOT>/df/cfa/ef_calibration_<timing>/.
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
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import wasserstein_distance  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "cfa"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ef_calibration import COLORS, RESULT_FOLDER  # noqa: E402
from pipeline import load_environment  # noqa: E402
from spatio_temporal_myocardinal_changes_ct.plot_style import FONT_SIZE, MUTED_COLOR, apply_style  # noqa: E402
from volume_curves import OUTPUT_FOLDER  # noqa: E402

apply_style()

APPROACHES = {
    "ef_true": "True EF (end-diastole to end-systole)",
    "pred_uncorrected": r"Uncorrected, $EF_{best}$ (best phase to end-systole)",
    "pred_paper": r"Isma'eel et al., $0.782\,EF_{best} + 20.76$",
    "pred_volumes_plus": r"Ours, $EF_{corr}$ (corrected end-diastolic volume)",
}
LEGEND_LABELS = {
    "ef_true": "True EF",
    "pred_uncorrected": r"$EF_{best}$",
    "pred_paper": "Isma'eel et al.",
    "pred_volumes_plus": r"$EF_{corr}$ (ours)",
}
TRUE_COLOR = MUTED_COLOR
BIN_WIDTH = 2.0
MODELS = {"pred_uncorrected": "uncorrected", "pred_paper": "paper", "pred_volumes_plus": "volumes_plus"}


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
    """Histograms of the three estimates on a shared EF axis, each over the true EF in grey.

    Each panel's legend names its estimate (``LEGEND_LABELS``) with the mean ± SD of the estimate and the true EF.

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
    counts = {
        column: np.histogram(np.clip(predictions[column], low, high), bins, weights=weights)[0] for column in APPROACHES
    }
    ymax = 1.15 * max(c.max() for c in counts.values())
    stats = stats.set_index("approach")
    true = stats.loc["ef_true"]

    fig, axes = plt.subplots(len(MODELS), 1, figsize=(8.0, 8.4), sharex=True, sharey=True)
    for ax, (column, model) in zip(axes, MODELS.items()):
        row, color = stats.loc[column], COLORS[model]
        ax.stairs(counts["ef_true"], bins, fill=True, color=TRUE_COLOR, alpha=0.18, linewidth=0)
        ax.stairs(counts[column], bins, fill=True, color=color, alpha=0.4, linewidth=0)
        ax.stairs(counts[column], bins, color=color, linewidth=1.5)
        ax.stairs(counts["ef_true"], bins, color=TRUE_COLOR, linewidth=1.3)
        ax.axvline(true["mean"], color=TRUE_COLOR, linewidth=1.1, linestyle="--")
        ax.axvline(row["mean"], color=color, linewidth=1.5)
        handles = [
            Patch(facecolor=to_rgba(TRUE_COLOR, 0.18), edgecolor=TRUE_COLOR, linewidth=1.3),
            Patch(facecolor=to_rgba(color, 0.4), edgecolor=color, linewidth=1.5),
            (
                Line2D([], [], color=TRUE_COLOR, linewidth=1.1, linestyle="--"),
                Line2D([], [], color=color, linewidth=1.5),
            ),
        ]
        labels = [
            f"{LEGEND_LABELS['ef_true']}: {true['mean']:.1f} ± {true['sd']:.1f}%",
            f"{LEGEND_LABELS[column]}: {row['mean']:.1f} ± {row['sd']:.1f}%",
            "Means",
        ]
        ax.legend(
            handles,
            labels,
            loc="upper left",
            handlelength=2.4,
            borderaxespad=0.2,
            handler_map={tuple: HandlerTuple(ndivide=None)},
        )
        ax.set_ylim(0, ymax)
        ax.set_xlim(low, high)
        ax.set_ylabel("Patients")
        ax.grid(axis="y")
    axes[-1].set_xlabel("Ejection fraction (%)")
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def agreement_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Weighted agreement of each method with the true EF, as ``performance`` of ``ef_calibration.py``.

    Args:
        predictions: ``predictions.csv`` of ``ef_calibration.py``.

    Returns:
        One row per model with ``bias`` (mean of estimated - true), ``sd``, ``loa_low``, ``loa_high`` and ``r``.
    """
    w = predictions["weight"].to_numpy(dtype=float)
    w = w / w.sum()
    truth = predictions["ef_true"].to_numpy(dtype=float)
    rows = []
    for column, model in MODELS.items():
        estimate = predictions[column].to_numpy(dtype=float)
        diff = estimate - truth
        bias = float(np.sum(w * diff))
        sd = float(np.sqrt(np.sum(w * (diff - bias) ** 2)))
        cov = np.cov(estimate, truth, aweights=w)
        rows.append(
            {
                "model": model,
                "bias": bias,
                "sd": sd,
                "loa_low": bias - 1.96 * sd,
                "loa_high": bias + 1.96 * sd,
                "r": float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])),
            }
        )
    return pd.DataFrame(rows).set_index("model")


def one_row_per_patient(predictions: pd.DataFrame, seed: int) -> pd.DataFrame:
    """One ES step per patient, drawn with the calibration weights, so each patient is one point with a realistic error.

    Args:
        predictions: ``predictions.csv`` of ``ef_calibration.py``.
        seed: Random seed.

    Returns:
        One row of ``predictions`` per patient.
    """
    rng = np.random.default_rng(seed)
    picks = [
        rows.index[rng.choice(len(rows), p=rows["weight"].to_numpy() / rows["weight"].sum())]
        for _, rows in predictions.groupby("patient_id")
    ]
    return predictions.loc[picks]


def plot_agreement(predictions: pd.DataFrame, path: Path, seed: int = 0) -> pd.DataFrame:
    """Estimated vs true EF of every patient, one panel per method, with the identity line and the limits of agreement.

    The figure legend names the methods by their colour (``LEGEND_LABELS``).

    Args:
        predictions: ``predictions.csv`` of ``ef_calibration.py``.
        path: Output PNG; a PDF is saved next to it.
        seed: Seed of the ES step drawn per patient.

    Returns:
        Output of ``agreement_table``.
    """
    agreement = agreement_table(predictions)
    points = one_row_per_patient(predictions, seed)
    values = points[["ef_true", *MODELS]].to_numpy(dtype=float)
    low, high = np.floor(np.nanpercentile(values, 0.2) / 5) * 5, np.ceil(np.nanpercentile(values, 99.8) / 5) * 5
    fig, axes = plt.subplots(1, len(MODELS), figsize=(13.5, 5.0), sharex=True, sharey=True)
    for ax, (column, model) in zip(axes, MODELS.items()):
        row, color = agreement.loc[model], COLORS[model]
        x = np.linspace(low, high, 2)
        ax.fill_between(x, x + row["loa_low"], x + row["loa_high"], color=color, alpha=0.18, linewidth=0)
        ax.plot(x, x, color=TRUE_COLOR, linewidth=1.2)
        ax.plot(x, x + row["bias"], color=color, linewidth=1.4, linestyle="--")
        ax.scatter(points["ef_true"], np.clip(points[column], low, high), s=9, color=color, alpha=0.5, linewidths=0)
        ax.text(
            0.97,
            0.04,
            f"bias {row['bias']:+.1f}, SD {row['sd']:.1f}\nLoA {row['loa_low']:.2f} to {row['loa_high']:+.2f}\n"
            f"r {row['r']:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=FONT_SIZE,
        )
        ax.set(xlim=(low, high), ylim=(low, high))
        ax.set_box_aspect(1)
        ax.set_xlabel("True EF (%)")
        ax.grid()
    axes[0].set_ylabel("Estimated EF (%)")
    handles = [
        *(
            Line2D([], [], marker="o", linestyle="none", markersize=8, color=COLORS[model], label=LEGEND_LABELS[column])
            for column, model in MODELS.items()
        ),
        Line2D([], [], color=TRUE_COLOR, linewidth=1.2, label="Estimate = true"),
        Line2D([], [], color=TRUE_COLOR, linewidth=1.4, linestyle="--", label="Bias"),
        Patch(facecolor=to_rgba(TRUE_COLOR, 0.18), label="95% limits of agreement"),
    ]
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return agreement


if __name__ == "__main__":
    root, _ = load_environment()

    parser = argparse.ArgumentParser(
        description="Histograms of the CFA-2 EF from the true volumes and three estimates."
    )
    parser.add_argument("--es-timing", default="own", help="ef_calibration.py run to use (default: own).")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the ES step drawn per patient in ef_agreement.")
    args = parser.parse_args()

    output_dir = Path(root) / OUTPUT_FOLDER / f"{RESULT_FOLDER}_{args.es_timing}"
    predictions_path = output_dir / "predictions.csv"
    if not predictions_path.is_file():
        raise SystemExit(f"{predictions_path} not found. Run cfa/ef_calibration.py first.")
    predictions = pd.read_csv(predictions_path).dropna(subset=list(APPROACHES))

    stats = distribution_table(predictions)
    stats.to_csv(output_dir / "ef_distributions.csv", index=False)
    plot(predictions, stats, output_dir / "ef_distributions.png")
    agreement = plot_agreement(predictions, output_dir / "ef_agreement.png", args.seed)
    print(stats.drop(columns="label").round(2).to_string(index=False))
    print(f"\nAgreement with the true EF:\n{agreement.round(2).to_string()}")
    print(f"\nSaved in {output_dir}")
