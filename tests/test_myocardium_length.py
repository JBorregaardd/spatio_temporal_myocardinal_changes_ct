"""Tests for the length of the LV myocardium along the long axis at CGPS1 and CGPS10."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "repeated_measures" / "bullseye"))

from myocardium_length import (  # noqa: E402
    LV17_IMAGE,
    MEASURES,
    change_summary,
    length_measures,
    length_task,
    long_axis_heights,
    pearson,
    rim_change,
    scan_lengths,
)
from mesh_delta import TRANSFORM_FILE  # noqa: E402

SLICE_MM = 0.5
SLICE_LABELS = [(0, 10, 17), (10, 20, 13), (20, 35, 7), (35, 50, 1), (50, 56, -1)]


def write_scan(folder: Path, top_slice: int = 56, flip_z: bool = False) -> None:
    """A pipeline folder with a straight myocardium column along the slices and an identity lv17 transform.

    The column has the apex (17) in slices 0-9, segments 13, 7 and 1 up to slice 49 and -1 above it up to
    ``top_slice`` - 1, plus a loose voxel of -1 above that the largest connected part leaves out.
    """
    array = np.zeros((64, 20, 20), dtype=np.int8)
    for start, stop, label in SLICE_LABELS:
        array[start : min(stop, top_slice), 5:10, 5:10] = label
    array[62, 15, 15] = -1
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((1.0, 1.0, SLICE_MM))
    if flip_z:
        image.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, -1))
    (folder / LV17_IMAGE).parent.mkdir(parents=True)
    sitk.WriteImage(image, str(folder / LV17_IMAGE))
    sitk.WriteTransform(sitk.Euler3DTransform(), str(folder / TRANSFORM_FILE))


def test_length_measures() -> None:
    """The lengths run from the lowest voxel to the basal end of segments 1-16 and to the highest voxel."""
    heights = np.array([0.0, 5.0, 20.0, 40.0, 45.0, 52.0])
    labels = np.array([17, 17, 13, 1, 1, -1])
    lengths = length_measures(heights, labels)
    assert lengths == {"bullseye_length_mm": 45.0, "total_length_mm": 52.0, "above_base_mm": 7.0}
    assert length_measures(-heights, labels) == lengths


def test_length_measures_needs_apex_and_base() -> None:
    """A scan without apex or basal segments cannot be measured."""
    with pytest.raises(ValueError):
        length_measures(np.array([0.0, 10.0]), np.array([13, 1]))


def test_long_axis_heights_follow_the_transform() -> None:
    """Points along the rotated long axis get their distance along it as height."""
    angle = np.radians(30)
    matrix = np.eye(4)
    matrix[:3, :3] = [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
    matrix[:3, 3] = [5.0, -3.0, 2.0]
    heights = np.array([0.0, 10.0, 25.0])
    points = np.column_stack([np.zeros(3), np.zeros(3), heights]) @ matrix[:3, :3].T + matrix[:3, 3]
    assert np.allclose(long_axis_heights(points, matrix, np.array([0.0, 0.0, 1.0])), heights)


@pytest.mark.parametrize("flip_z", [False, True])
def test_scan_lengths(tmp_path: Path, flip_z: bool) -> None:
    """Lengths of a synthetic scan in mm, without the loose voxel and in either slice direction."""
    write_scan(tmp_path, flip_z=flip_z)
    lengths = scan_lengths(tmp_path)
    assert lengths["bullseye_length_mm"] == pytest.approx(49 * SLICE_MM)
    assert lengths["total_length_mm"] == pytest.approx(55 * SLICE_MM)
    assert lengths["above_base_mm"] == pytest.approx(6 * SLICE_MM)


def test_rim_change() -> None:
    """Only the finite values at or beyond the rim radius are averaged."""
    points = {"radius": np.array([0.5, 0.95, 0.99, 0.92]), "values": np.array([10.0, -4.0, np.nan, -2.0])}
    assert rim_change(points, 0.9) == pytest.approx(-3.0)
    assert np.isnan(rim_change(points, 0.995))


def test_length_task(tmp_path: Path) -> None:
    """Both scans of a subject are measured, with the change and the rim change of the saved map."""
    folders = {"CGPS1": tmp_path / "CGPS1", "CGPS10": tmp_path / "CGPS10"}
    write_scan(folders["CGPS1"] / "a")
    write_scan(folders["CGPS10"] / "b", top_slice=50)
    mesh_folder = tmp_path / "mesh"
    (mesh_folder / "a_b").mkdir(parents=True)
    np.savez(mesh_folder / "a_b" / "polar.npz", radius=np.array([0.5, 0.95]), values=np.array([3.0, -6.0]))
    row = length_task("a", "b", folders, mesh_folder, "polar", 0.9)
    assert row["delta_bullseye_length_mm"] == pytest.approx(0)
    assert row["delta_total_length_mm"] == pytest.approx(-6 * SLICE_MM)
    assert row["CGPS10_above_base_mm"] == pytest.approx(0)
    assert row["rim_change_pct"] == pytest.approx(-6.0)
    assert np.isnan(length_task("a", "b", folders, mesh_folder, "missing", 0.9)["rim_change_pct"])


def test_change_summary() -> None:
    """Mean change, CI and paired t-test per group and measure."""
    table = pd.DataFrame(
        {
            f"{dataset}_{measure}": values
            for measure in MEASURES
            for dataset, values in [("CGPS1", [80.0, 82.0, 84.0]), ("CGPS10", [78.0, 81.0, 80.0])]
        }
    )
    summary = change_summary({"All": table, "Empty": table.iloc[:0]}).set_index(["group", "measure"])
    row = summary.loc[("All", "bullseye_length_mm")]
    assert row["n"] == 3
    assert row["mean_change"] == pytest.approx(-7 / 3)
    assert row["ci_lower"] < row["mean_change"] < row["ci_upper"]
    assert 0 < row["p_paired_t"] < 1
    assert summary.loc[("Empty", "total_length_mm"), "n"] == 0


def test_pearson() -> None:
    """Pearson r over the rows with both values, missing when a column is absent."""
    table = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan], "y": [2.0, 4.0, 6.5, 1.0]})
    result = pearson(table, "x", "y")
    assert result["n"] == 3 and result["pearson_r"] > 0.99
    assert np.isnan(pearson(table, "x", "z")["pearson_r"])
