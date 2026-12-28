"""Tests for the LVH classification from the LV mass index in LVH/lvh_classifier.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "LVH"))

from lvh_classifier import classify_lvh  # noqa: E402


def test_classify_lvh_uses_the_threshold_of_each_sex() -> None:
    patients = pd.DataFrame(
        {
            "patient_id": ["1", "2", "3", "4", "5", "6"],
            "sex": [0.0, 0.0, 1.0, 1.0, np.nan, 1.0],
            "lvm_index_g_m2": [116.0, 100.0, 100.0, 95.0, 200.0, np.nan],
        }
    )
    table = classify_lvh(patients)
    assert list(table.columns) == ["patient_id", "sex", "lvm_index_g_m2", "LVH"]
    assert table["LVH"].dtype == "boolean"
    assert table["LVH"].tolist()[:4] == [True, False, True, False]
    assert table["LVH"].iloc[4:].isna().all()


def test_classify_lvh_with_own_thresholds_and_duplicates() -> None:
    patients = pd.DataFrame({"patient_id": ["1", "1", "2"], "sex": [0, 0, 1], "lvm_index_g_m2": [80.0, 80.0, 80.0]})
    table = classify_lvh(patients, {"male": 75.0, "female": 85.0})
    assert table["patient_id"].tolist() == ["1", "2"]
    assert table["LVH"].tolist() == [True, False]
