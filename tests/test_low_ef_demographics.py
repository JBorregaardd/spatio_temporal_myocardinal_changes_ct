"""Tests for the demographics before and after removing the low-EF subjects."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "demographics"))

from low_ef_demographics import (  # noqa: E402
    axis_range,
    cohort,
    cohort_links,
    comparison,
    descriptives,
    load_cohort,
    plot,
    proportion_smd,
    smd,
    stars,
    table1,
)


def inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Links of four subjects (one not done), the low-EF links (one already removed from the links) and demographics."""
    links = pd.DataFrame(
        {
            "CGPS1": ["0101", "0102", "0103", "0104"],
            "CGPS10": ["0001", "0002", "0003", "0004"],
            "CGPS1_status": ["done", "done", "done", "done"],
            "CGPS10_status": ["done", "done", "done", "not_done"],
        }
    )
    low_ef = pd.DataFrame({"CGPS1": ["0102", "0105"], "CGPS10": ["0002", "0005"], "reason": ["low EF", "low EF"]})
    demographics = pd.DataFrame(
        {
            "patient_id": ["0001", "0002", "0003", "0005"],
            "sex": pd.array([0, 1, 1, 0], dtype="Int64"),
            "age": [60.0, 70.0, 65.0, 80.0],
            "height_cm": [180.0, np.nan, 165.0, 175.0],
            "weight_kg": [80.0, np.nan, 60.0, 90.0],
        }
    )
    return links, low_ef, demographics


def test_cohort_links_adds_removed_low_ef_links_and_drops_unfinished() -> None:
    links, low_ef, _ = inputs()
    table = cohort_links(links, low_ef)
    assert list(table["CGPS10"]) == ["0001", "0002", "0003", "0005"]
    assert list(table["low_ef"]) == [False, True, False, True]


def test_load_cohort_keeps_missing_height_and_weight() -> None:
    table = load_cohort(*inputs())
    assert cohort(table, "before")["CGPS10"].tolist() == ["0001", "0002", "0003", "0005"]
    assert cohort(table, "after")["CGPS10"].tolist() == ["0001", "0003"]
    assert cohort(table, "removed")["CGPS10"].tolist() == ["0002", "0005"]
    assert table.set_index("CGPS10").loc["0002", ["height_cm", "weight_kg"]].isna().all()


def test_descriptives_count_missing_and_women() -> None:
    description = descriptives(load_cohort(*inputs())).set_index(["cohort", "subjects", "variable"])
    assert description.loc[("before", "all", "height_cm"), "n"] == 3
    assert description.loc[("before", "all", "height_cm"), "n_missing"] == 1
    assert description.loc[("removed", "all", "age"), "mean"] == pytest.approx(75.0)
    assert description.loc[("before", "all", "women"), "n_women"] == 2
    assert description.loc[("after", "all", "women"), "percent_women"] == pytest.approx(50.0)


def test_smd() -> None:
    before, after = pd.Series([1.0, 2.0, 3.0, 4.0]), pd.Series([2.0, 3.0, 4.0])
    pooled = np.sqrt((before.var() + after.var()) / 2)
    assert smd(before, after) == pytest.approx((3.0 - 2.5) / pooled)
    assert np.isnan(smd(pd.Series([1.0]), after))
    assert proportion_smd(pd.Series([0, 1]), pd.Series([0, 1])) == 0.0


def test_comparison_and_table1_rows() -> None:
    table = load_cohort(*inputs())
    tests = comparison(table)
    assert set(tests["subjects"]) == {"all", "men", "women"}
    assert {"smd", "p_mannwhitney", "p_missing", "p_mannwhitney_holm"} <= set(tests.columns)
    formatted = table1(descriptives(table), tests)
    assert formatted["variable"].iloc[0] == "N"
    assert "Women, n (%)" in formatted["variable"].tolist()
    height = formatted[(formatted["subjects"] == "all") & (formatted["variable"] == "Height (cm)")]
    assert "(1 missing)" in height["Before removal"].iloc[0]


def test_plot_writes_png(tmp_path: Path) -> None:
    table = load_cohort(*inputs())
    path = tmp_path / "demographics.png"
    plot(table, comparison(table), path)
    assert path.is_file()


def test_table1_counts_subjects_per_cohort() -> None:
    table = load_cohort(*inputs())
    formatted = table1(descriptives(table), comparison(table)).set_index("variable")
    assert formatted.loc["N", ["Before removal", "After removal", "Low EF (removed)"]].tolist() == ["4", "2", "2"]


def test_stars() -> None:
    assert [stars(p) for p in (0.0005, 0.005, 0.03, 0.2, np.nan)] == ["***", "**", "*", "", ""]


def test_axis_range_leaves_out_outliers() -> None:
    values = pd.Series([80.0, 168.0, 170.0, 172.0, 175.0, 178.0, 180.0, np.nan])
    assert axis_range(values) == (168.0, 180.0)
