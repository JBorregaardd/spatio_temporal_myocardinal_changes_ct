"""Tests for the check of the minimum wall thickness of the relative change."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "repeated_measures" / "bullseye"))

from check_min_thickness import limit_summary, relative_change, thin_counts  # noqa: E402


def test_thin_counts_per_segment_and_limit() -> None:
    """Thin vertices are counted per examination and either, among the matched vertices only."""
    cgps1 = np.array([0.0, 2.0, 5.0, 0.8, 6.0])
    cgps10 = np.array([5.0, 0.4, 5.0, np.nan, 6.0])
    segments = np.array([1, 1, 1, 1, 2])
    table = thin_counts(cgps1, cgps10, segments, [1.0]).set_index("segment")
    assert set(table.index) == {1, 2}
    assert table.loc[1, "n_matched"] == 3
    assert table.loc[1, "n_thin_CGPS1"] == 1
    assert table.loc[1, "n_thin_CGPS10"] == 1
    assert table.loc[1, "n_removed"] == 2
    assert table.loc[2, "n_removed"] == 0


def test_limit_summary_removed_share_and_kept_changes() -> None:
    """The removed share is averaged over subjects and the kept changes exclude the thin vertices."""
    rows = []
    for subject, removed in [("a", 1), ("b", 3)]:
        rows.append(
            {"CGPS1": subject, "CGPS10": subject, "segment": 1, "limit_mm": 1.0, "n_matched": 10, "n_removed": removed}
        )
    sample = np.array([[0.5, 2.0], [10.0, 11.0], [5.0, 4.0]])
    summary = limit_summary(pd.DataFrame(rows), sample, [1.0]).iloc[0]
    assert np.isclose(summary["removed_pct_mean"], 20.0)
    assert np.isclose(summary["removed_pct_max_subject"], 30.0)
    assert np.isclose(summary["kept_abs_change_max_pct"], 20.0)
    np.testing.assert_allclose(relative_change(sample), [300.0, 10.0, -20.0])


def test_thin_counts_leaves_out_apex_and_outside() -> None:
    """The apex (17) and vertices outside the model (-1) are not counted, as they are not in the bullseye."""
    thickness = np.array([0.0, 0.0, 5.0])
    table = thin_counts(thickness, thickness, np.array([17, -1, 3]), [1.0])
    assert table["segment"].tolist() == [3]
    assert table["n_removed"].sum() == 0
