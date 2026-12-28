"""Tests for the LVH classification from the LV mass index in LVH/lvh_classifier.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "LVH"))

from lvh_classifier import THRESHOLDS_G_M2, classify_lvh, lvh_counts, plot_lvh, threshold_bins  # noqa: E402


def test_classify_lvh_uses_the_threshold_of_each_sex() -> None:
    patients = pd.DataFrame(
        {
            "patient_id": ["1", "2", "3", "4", "5", "6"],
            "sex": [0.0, 0.0, 1.0, 1.0, np.nan, 1.0],
            "LVMI": [116.0, 100.0, 100.0, 95.0, 200.0, np.nan],
        }
    )
    table = classify_lvh(patients)
    assert list(table.columns) == ["patient_id", "sex", "LVMI", "LVH"]
    assert table["LVH"].dtype == "boolean"
    assert table["LVH"].tolist()[:4] == [True, False, True, False]
    assert table["LVH"].iloc[4:].isna().all()


def test_classify_lvh_with_own_thresholds_and_duplicates() -> None:
    patients = pd.DataFrame({"patient_id": ["1", "1", "2"], "sex": [0, 0, 1], "LVMI": [80.0, 80.0, 80.0]})
    table = classify_lvh(patients, {"male": 75.0, "female": 85.0})
    assert table["patient_id"].tolist() == ["1", "2"]
    assert table["LVH"].tolist() == [True, False]


def _patients() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": ["1", "2", "3", "4", "5", "6"],
            "sex": [0.0, 0.0, 1.0, 1.0, np.nan, 1.0],
            "LVMI": [116.0, 100.0, 100.0, 95.0, 200.0, np.nan],
        }
    )


def test_lvh_counts_per_sex_with_no_information() -> None:
    counts = lvh_counts(classify_lvh(_patients()), THRESHOLDS_G_M2).set_index("sex")
    assert counts.loc["male", ["n", "no_lvh", "lvh", "no_information"]].tolist() == [2, 1, 1, 0]
    assert counts.loc["female", ["n", "no_lvh", "lvh", "no_information"]].tolist() == [3, 1, 1, 1]
    assert counts.loc["unknown", ["n", "no_lvh", "lvh", "no_information"]].tolist() == [1, 0, 0, 1]
    assert counts.loc["all", ["n", "no_lvh", "lvh", "no_information"]].tolist() == [6, 2, 2, 2]
    assert counts.loc["male", "threshold_g_m2"] == THRESHOLDS_G_M2["male"]
    assert np.isnan(counts.loc["all", "threshold_g_m2"])


def test_threshold_bins_have_the_threshold_as_an_edge() -> None:
    bins = threshold_bins(97.0, 60.0, 101.0)
    assert 97.0 in bins
    assert bins[0] <= 60.0 and bins[-1] >= 101.0
    assert bins[-1] - 97.0 == 10.0
    np.testing.assert_allclose(np.diff(bins), 5.0)


def test_plot_lvh_has_two_histograms_and_the_counts() -> None:
    table = classify_lvh(_patients())
    figure = plot_lvh(table, lvh_counts(table, THRESHOLDS_G_M2), THRESHOLDS_G_M2)
    axes = figure.get_axes()
    assert len(axes) == 3
    assert [tick.get_text() for tick in axes[2].get_xticklabels()] == ["Women", "Men", "Unknown"]
    assert axes[0].get_ylim() == axes[1].get_ylim()
    plt.close(figure)
