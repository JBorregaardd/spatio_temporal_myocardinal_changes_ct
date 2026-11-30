"""Tests for the shortcut test of the valve classifier on the CFA-2 volume curves."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "side_project" / "valve_planes"))

from valve_shortcut import accuracy_table, phase_windows, shortcut_test, signed_offset  # noqa: E402

PHASES = np.arange(0, 100, 5.0)


def lv_curve(es: float = 35.0) -> np.ndarray:
    """LV volume falling from 150 ml at 0% to 70 ml at ES and refilling to 145 ml by 95%."""
    return np.where(PHASES <= es, 150 - 80 * PHASES / es, 70 + 75 * (PHASES - es) / (95 - es))


def make_table(model: str, n_patients: int = 6, seed: int = 0) -> pd.DataFrame:
    """Classifications of synthetic patients by a model that reads the valve or one that follows the LV volume."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_patients):
        es = 30.0 + 5 * (i % 3)
        lv = lv_curve(es)
        relative = (lv - lv.min()) / (lv.max() - lv.min())
        for phase, volume, rel in zip(PHASES, lv, relative):
            ejection = 0 < phase < es
            if model == "valve":
                aortic, mitral = (0.9 if ejection else 0.1), (0.1 if ejection else 0.9)
                aortic, mitral = aortic + rng.normal(0, 0.03), mitral + rng.normal(0, 0.03)
            else:
                aortic, mitral = 1 - rel, rel
            row = {"patient_id": f"p{i}", "phase_pct": phase, "lv_volume_ml": volume, "la_volume_ml": 60.0}
            for valve, p_open in (("aortic", aortic), ("mitral", mitral)):
                p_open = float(np.clip(p_open, 0, 1))
                row[valve], row[f"{valve}_p_open"] = ("open" if p_open > 0.5 else "closed"), p_open
            rows.append(row)
    return pd.DataFrame(rows)


def test_signed_offset_wraps() -> None:
    assert signed_offset(95, 0) == -5
    assert signed_offset(40, 35) == 5
    assert signed_offset(0, 90) == 10


def test_phase_windows_marks_ejection_filling_and_transitions() -> None:
    phases = phase_windows(make_table("valve", n_patients=1)).set_index("phase_pct")
    assert phases.loc[0, "window"] == "transition" and phases.loc[5, "window"] == "transition"
    assert phases.loc[10, "window"] == "ejection" and phases.loc[25, "window"] == "ejection"
    assert phases.loc[30, "window"] == "transition" and phases.loc[35, "window"] == "transition"
    assert phases.loc[40, "window"] == "filling" and phases.loc[95, "window"] == "filling"
    assert phases.loc[10, "aortic_expected"] == "open" and phases.loc[50, "mitral_expected"] == "open"
    assert np.isnan(phases.loc[0, "aortic_correct"])
    assert phases.loc[30, "lv_relative"] == pytest.approx(0)


def test_a_valve_reading_model_is_accurate_and_shows_no_shortcut() -> None:
    phases = phase_windows(make_table("valve"))
    assert (accuracy_table(phases)["accuracy"] == 1).all()
    assert not shortcut_test(phases, n_bootstrap=500, seed=0)["consistent_with_shortcut"].any()


def test_a_volume_following_model_is_flagged() -> None:
    phases = phase_windows(make_table("volume"))
    test = shortcut_test(phases, n_bootstrap=500, seed=0).set_index(["valve", "window"])
    assert test["consistent_with_shortcut"].all()
    assert test.loc[("aortic", "filling"), "mean_rho"] < -0.9
    assert test.loc[("mitral", "ejection"), "mean_rho"] > 0.9


def test_slope_gives_the_size_of_the_effect() -> None:
    test = shortcut_test(phase_windows(make_table("volume")), n_bootstrap=200, seed=0).set_index(["valve", "window"])
    assert test.loc[("mitral", "filling"), "mean_slope"] == pytest.approx(1, abs=0.05)
    assert test.loc[("aortic", "ejection"), "mean_slope"] == pytest.approx(-1, abs=0.05)
    valve = shortcut_test(phase_windows(make_table("valve")), n_bootstrap=200, seed=0)
    assert valve["mean_slope"].abs().max() < 0.1
