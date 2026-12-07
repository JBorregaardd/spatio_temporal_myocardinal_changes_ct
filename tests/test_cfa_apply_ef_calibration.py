"""Tests for applying the CFA-2 EF conversion to CGPS10."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "cfa"))

from apply_ef_calibration import (  # noqa: E402
    TERMS,
    apply_model,
    best_phase_percent,
    cgps10_table,
    load_coefficients,
    normalize_id,
    summarize,
)

COEFFICIENTS = np.array([40.0, 0.8, -0.5, 0.3, -2.0, 1.0])


def inputs() -> tuple[pd.DataFrame, pd.Series]:
    """A patient summary of three subjects (one without ES scan) and their ED % R-R (subject 2 from the links)."""
    summary = pd.DataFrame(
        {
            "patient_id": ["0001", "0002", "0003"],
            "sex": [0, 1, 1],
            "lv_blood_pool_volume_ml": [120.0, 150.0, 110.0],
            "lv_esv_ml": [50.0, 110.0, np.nan],
            "lvm_volume_ml": [100.0, 140.0, 90.0],
            "ejection_fraction_mid_diastolic": [100 * 70 / 120, 100 * 40 / 150, np.nan],
        }
    )
    phases = pd.DataFrame(
        {"group": ["ED", "ES", "ED"], "patient_id": ["1", "1", "3"], "rr_percent": [74.0, 35.0, 72.0]}
    )
    links = pd.DataFrame({"CGPS10": ["0001", "0002"], "CGPS10_rr_percent": [60.0, 80.0]})
    return summary, best_phase_percent(phases, links)


def test_normalize_id_drops_leading_zeros_of_numbers_only() -> None:
    assert normalize_id("0730") == "730" and normalize_id(730.0) == "730" and normalize_id("0") == "0"
    assert normalize_id("0abc") == "0abc"


def test_apply_model_predicts_volumes_and_flags_low_ef() -> None:
    summary, best_phase = inputs()
    assert best_phase.to_dict() == {"1": 74.0, "3": 72.0, "2": 80.0}
    result = apply_model(cgps10_table(summary, best_phase), COEFFICIENTS, 43.7).set_index("patient_id")
    assert list(result.index) == ["0001", "0002"]
    edv = 40 + 0.8 * 120 - 0.5 * 74 + 0.3 * 100
    assert result.loc["0001", "edv_pred_ml"] == pytest.approx(edv)
    assert result.loc["0001", "esv_pred_ml"] == pytest.approx(48.0)
    assert result.loc["0001", "ef_volumes_plus"] == pytest.approx((edv - 48) / edv * 100)
    assert result.loc["0001", "ef_paper"] == pytest.approx(0.782 * 100 * 70 / 120 + 20.76)
    assert not result.loc["0001", "low_ef"] and result.loc["0002", "low_ef"]
    stats = summarize(result.reset_index(), 43.7).set_index(["group", "ef"])
    assert stats.loc[("all", "ef_volumes_plus"), "n_below_cutoff"] == 1
    assert stats.loc[("men", "ef_volumes_plus"), "n_below_cutoff"] == 0


def test_load_coefficients_rejects_an_old_run_with_the_la_volume(tmp_path: Path) -> None:
    path = tmp_path / "coefficients.csv"
    pd.DataFrame({"model": "volumes_plus", "term": TERMS, "estimate": COEFFICIENTS}).to_csv(path, index=False)
    assert load_coefficients(path) == pytest.approx(COEFFICIENTS)
    old = [*TERMS[:3], "edv_la_best", *TERMS[3:]]
    pd.DataFrame({"model": "volumes_plus", "term": old, "estimate": 0.0}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_coefficients(path)
