"""Tests for the CFA-2 EF distribution histograms."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "cfa"))

from ef_distributions import distribution_table, one_row_per_patient, plot, plot_agreement, weighted_stats  # noqa: E402


def predictions(n: int = 300) -> pd.DataFrame:
    """Cross-validated predictions of ``n`` patients with three ES steps weighted 1/4, 1/2, 1/4."""
    rng = np.random.default_rng(0)
    truth = rng.normal(62, 7, n)
    rows = []
    for step, weight in ((-5.0, 0.25), (0.0, 0.5), (5.0, 0.25)):
        proxy = truth - 10 - abs(step) / 2 + rng.normal(0, 4, n)
        rows.append(
            pd.DataFrame(
                {
                    "patient_id": [f"p{i}" for i in range(n)],
                    "es_step": step,
                    "weight": weight,
                    "ef_true": truth,
                    "pred_uncorrected": proxy,
                    "pred_paper": 0.782 * proxy + 20.76,
                    "pred_volumes_plus": truth + rng.normal(0, 3, n),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_weighted_stats_of_the_truth_itself() -> None:
    values = np.array([40.0, 50.0, 60.0])
    stats = weighted_stats(values, np.array([1.0, 2.0, 1.0]), values)
    assert stats["mean"] == pytest.approx(50.0) and stats["wasserstein"] == pytest.approx(0.0)
    assert stats["sd"] == pytest.approx(np.sqrt(50.0))


def test_distribution_table_and_plot(tmp_path: Path) -> None:
    table = predictions()
    stats = distribution_table(table).set_index("approach")
    assert stats.loc["pred_uncorrected", "wasserstein"] > stats.loc["pred_volumes_plus", "wasserstein"]
    assert stats.loc["ef_true", "n_patients"] == 300
    path = tmp_path / "ef_distributions.png"
    plot(table, stats.reset_index(), path)
    assert path.stat().st_size > 0 and path.with_suffix(".pdf").is_file()


def test_plot_agreement_draws_one_point_per_patient(tmp_path: Path) -> None:
    table = predictions(200)
    assert len(one_row_per_patient(table, 0)) == 200
    agreement = plot_agreement(table, tmp_path / "ef_agreement.png")
    assert agreement.loc["volumes_plus", "sd"] < agreement.loc["uncorrected", "sd"]
    assert (tmp_path / "ef_agreement.pdf").is_file()
