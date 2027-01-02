"""Tests for the scatter plots of the change against age, BSA and the CGPS1 values (scatter_correlation_matrix.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for folder in ["repeated_measures", "LVM_thickness", "LVH", "src", "measurements"]:
    sys.path.insert(0, str(REPO_ROOT / folder))

from main_statistics_df import average_thickness, median_thickness  # noqa: E402
from scatter_correlation_matrix import (  # noqa: E402
    OUTCOMES,
    OWN_BASELINE,
    PREDICTORS,
    correlation_label,
    correlations,
)


def test_correlations_leave_out_own_baseline():
    """Every outcome is correlated with every predictor except its own baseline."""
    rng = np.random.default_rng(0)
    table = pd.DataFrame({column: rng.normal(size=30) for column in [*PREDICTORS, *OUTCOMES]})
    table["delta_lvm_g"] = 2 * table["age_CGPS1"]
    result = correlations(table)
    assert len(result) == len(PREDICTORS) * len(OUTCOMES) - len(OWN_BASELINE)
    assert not any((row.predictor, row.outcome) in OWN_BASELINE for row in result.itertuples())
    perfect = result[(result["predictor"] == "age_CGPS1") & (result["outcome"] == "delta_lvm_g")].iloc[0]
    assert perfect["r"] == pytest.approx(1)
    assert (result["n"] == 30).all()
    assert list(result.columns) == ["predictor", "outcome", "r", "n"]


def test_correlation_label():
    """The label has two decimals, no leading zero, a minus sign and no negative zero."""
    assert correlation_label(-0.314) == "r = −.31"
    assert correlation_label(-0.001) == "r = .00"
    assert correlation_label(np.nan) == "r = –"


def test_median_thickness_of_segments_1_to_16(tmp_path):
    """The median and mean thickness use segments 1-16 and leave out the apex."""
    (tmp_path / "thickness.json").write_text(json.dumps({"1": [1.0, 2.0], "2": [3.0, 10.0], "17": [100.0]}))
    assert median_thickness(str(tmp_path)) == pytest.approx(2.5)
    assert average_thickness(str(tmp_path)) == pytest.approx(4.0)
