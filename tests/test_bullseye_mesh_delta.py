"""Tests for the relative change in wall thickness shown in the mesh bullseyes."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "repeated_measures" / "bullseye"))

from bullseye_mesh_delta import percent_change  # noqa: E402


def test_percent_change_is_relative_to_cgps1() -> None:
    """The same 1 mm thickening counts twice as much on a wall half as thick."""
    change = percent_change(np.array([5.0, 10.0, 8.0]), np.array([6.0, 11.0, 6.0]), min_thickness=1.0)
    np.testing.assert_allclose(change, [20.0, 10.0, -25.0])


def test_percent_change_leaves_out_thin_and_missing() -> None:
    """Walls thinner than the limit at either examination and unmatched vertices get no value."""
    cgps1 = np.array([0.0, 0.5, 5.0, 5.0, np.nan])
    cgps10 = np.array([3.0, 3.0, 0.5, np.nan, 5.0])
    with np.errstate(all="raise"):
        change = percent_change(cgps1, cgps10, min_thickness=1.0)
    assert np.isnan(change).all()
