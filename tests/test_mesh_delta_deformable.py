"""Tests for the deformable matching of CGPS10 to CGPS1 in mesh_delta.py, on synthetic label maps and meshes."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
import vtk
from vtk.util.numpy_support import numpy_to_vtk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "repeated_measures" / "bullseye"))

from mesh_delta import (  # noqa: E402
    DISTANCE_CLIP_MM,
    RUN_NAME,
    Grid,
    Matching,
    check_mesh_fits,
    deform,
    demons,
    dice,
    is_current,
    label_distance,
    match_suffix,
    mesh_points,
    region_box,
    rigid_registration,
    run_name,
    segmentation_sources,
    transfer_thickness,
    warp,
)

SQUASH = 0.88
SEGMENTATION_SPACING = 1.0


def _image(labels: np.ndarray, spacing: float, origin: np.ndarray, direction: np.ndarray | None = None) -> sitk.Image:
    """Label map from a (z, y, x) array."""
    image = sitk.GetImageFromArray(labels.astype(np.uint8))
    image.SetSpacing([spacing] * 3)
    image.SetOrigin(origin.tolist())
    if direction is not None:
        image.SetDirection(direction.flatten().tolist())
    return image


def _heart_labels(points: np.ndarray) -> np.ndarray:
    """Labels of a simple heart: LV cavity (3) in a myocardium (1), left atrium (2) and aorta (6) on top."""
    x, y, z = points.T
    labels = np.zeros(len(points), dtype=np.uint8)
    labels[((x / 26) ** 2 + (y / 26) ** 2 + (z / 44) ** 2 <= 1) & (z < 36)] = 1
    labels[x**2 + (y - 14) ** 2 + (z - 42) ** 2 <= 14**2] = 2
    labels[(x**2 + (y + 10) ** 2 <= 7**2) & (z > 26) & (z < 80)] = 6
    labels[(x / 18) ** 2 + (y / 18) ** 2 + (z / 36) ** 2 <= 1] = 3
    return labels


def _heart(squash: float) -> sitk.Image:
    """The heart squashed along z by ``squash`` (1 = not squashed)."""
    lower, upper = np.array([-32.0, -32.0, -50.0]), np.array([32.0, 40.0, 85.0])
    size = np.ceil((upper - lower) / SEGMENTATION_SPACING).astype(int) + 1
    points = lower + np.indices(size[::-1]).reshape(3, -1)[::-1].T * SEGMENTATION_SPACING
    points[:, 2] /= squash
    return _image(_heart_labels(points).reshape(size[::-1]), SEGMENTATION_SPACING, lower)


def _thickness(z: np.ndarray) -> np.ndarray:
    """Wall thickness that falls from 10 to 4 mm towards the base, like the wall bending under the valves."""
    return 10 - 6 * np.clip((z - 20) / 14, 0, 1)


def _endocardium(squash: float, thickening: float) -> vtk.vtkPolyData:
    """Surface of the LV cavity with the thickness as active scalars, squashed along z."""
    source = vtk.vtkSphereSource()
    source.SetRadius(1.0)
    source.SetThetaResolution(60)
    source.SetPhiResolution(60)
    source.Update()
    mesh = source.GetOutput()
    mesh.GetPointData().RemoveArray("Normals")
    points = mesh_points(mesh) * [18, 18, 36]
    values = thickening * _thickness(points[:, 2])
    points[:, 2] *= squash
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points, deep=True))
    mesh.SetPoints(vtk_points)
    scalars = numpy_to_vtk(values, deep=True)
    scalars.SetName("Distance")
    mesh.GetPointData().SetScalars(scalars)
    return mesh


def _sphere_distance(spacing: float, centre_z: float) -> np.ndarray:
    """Clipped signed distance to a sphere of radius 12 mm on a 40^3 grid."""
    z, y, x = np.indices((40, 40, 40)) * spacing - 30
    return np.clip(np.sqrt(x**2 + y**2 + (z - centre_z) ** 2) - 12, -10, 10).astype(np.float32)


def test_label_distance_is_zero_on_the_edge() -> None:
    """The signed distance follows the true distance to the edge, negative inside, also on a coarser grid."""
    z, y, x = np.indices((61, 61, 61)) * 0.5 - 15
    sphere = _image(np.sqrt(x**2 + y**2 + z**2) <= 10, 0.5, np.array([-15.0, -15.0, -15.0]))
    grid = Grid.covering(np.array([-14.0, -14.0, -14.0]), np.eye(3), np.array([28.0, 28.0, 28.0]), 2.0)
    distance = label_distance(sphere, 1, grid)
    gz, gy, gx = np.indices(grid.shape) * 2.0 - 14
    truth = np.sqrt(gx**2 + gy**2 + gz**2) - 10
    near = np.abs(truth) < DISTANCE_CLIP_MM - 2
    assert np.abs(distance[near] - truth[near]).max() < 1.5
    clear = np.abs(truth) > 1.0
    assert np.all((distance[clear] < 0) == (truth[clear] < 0))
    assert np.all(label_distance(sphere, 3, grid) == DISTANCE_CLIP_MM)


def test_demons_recovers_a_shift() -> None:
    """A sphere moved by 3 mm along z is pulled back, and the overlap improves."""
    fixed, moving = _sphere_distance(1.5, 0.0), _sphere_distance(1.5, 3.0)
    field = demons([fixed], [moving], 1.5, 60, 4.0)
    assert field[0, 20, 20, 20] == pytest.approx(3.0, abs=0.5)
    assert np.abs(field[1:, 20, 20, 20]).max() < 0.1
    assert dice(fixed < 0, warp(moving, field, 1.5) < 0) > 0.98 > dice(fixed < 0, moving < 0)


def test_grid_displacement_follows_the_direction() -> None:
    """A displacement along the grid's y axis becomes a physical displacement along its flipped direction."""
    direction = np.diag([1.0, -1.0, 1.0])
    grid = Grid.covering(np.zeros(3), direction, np.array([10.0, 10.0, 10.0]), 1.0)
    field = np.zeros((3, *grid.shape))
    field[1] = 2.0
    points = np.array([[3.0, -4.0, 5.0], [7.5, -2.5, 1.5]])
    np.testing.assert_allclose(grid.displacement_at(field, points), [[0.0, -2.0, 0.0]] * 2)


def test_region_box_and_check_mesh_fits() -> None:
    """The box follows a flipped image axis, and a mesh off the cavity is refused."""
    labels = np.zeros((20, 20, 20), dtype=np.uint8)
    labels[5:15, 4:12, 6:10] = 3
    direction = np.diag([1.0, -1.0, 1.0])
    image = _image(labels, 1.0, np.array([0.0, 50.0, 0.0]), direction)
    lower, box_direction, extent = region_box(image, 2.0, (3,))
    np.testing.assert_allclose(lower, [6 - 2, 50 - 4 + 2, 5 - 2])
    np.testing.assert_allclose(extent, [3 + 4, 7 + 4, 9 + 4])
    corners = np.array([[6.0, 46.0, 5.0], [9.0, 39.0, 14.0]])
    check_mesh_fits(image, corners)
    with pytest.raises(ValueError):
        check_mesh_fits(image, corners + [0.0, 0.0, 5.0])
    np.testing.assert_allclose(box_direction, direction)


def test_deformable_matching_recovers_the_thickening_at_the_base() -> None:
    """CGPS10 is CGPS1 squashed along the long axis with a 10% thicker wall everywhere.

    The rigid normal-line matching compares the thin CGPS10 wall under the valves with thicker CGPS1 wall and finds
    thinning near the base; the deformable matching finds the partners and recovers +10%.
    """
    fixed_mesh, moving_mesh = _endocardium(1.0, 1.0), _endocardium(SQUASH, 1.1)
    points = mesh_points(fixed_mesh)
    displacement, quality = deform(_heart(1.0), _heart(SQUASH), np.eye(4), points, 4.0)
    error = np.linalg.norm(displacement - np.array([0.0, 0.0, SQUASH - 1]) * points, axis=1)
    assert np.median(error) < 1.0 and np.percentile(error, 95) < 1.5
    assert quality["cavity_dice_deformable"] > 0.98 > quality["cavity_dice_rigid"]
    assert quality["min_jacobian"] > 0.5

    original = _thickness(points[:, 2])
    rigid, _ = transfer_thickness(fixed_mesh, moving_mesh, 5.0)
    deformable, _ = transfer_thickness(fixed_mesh, moving_mesh, 5.0, points + displacement)
    base = (points[:, 2] > 20) & (points[:, 2] < 34)
    assert np.nanmean(100 * (rigid[base] / original[base] - 1)) < 0
    assert np.nanmean(100 * (deformable[base] / original[base] - 1)) == pytest.approx(10, abs=3)
    assert np.isfinite(deformable[points[:, 2] < 34]).all()


def test_is_current() -> None:
    """A saved difference mesh is reused only with the same matching settings."""
    saved = {"max_distance_mm": 5.0, "match_method": "deformable", "stiffness_mm": 4.0}
    assert is_current(saved, Matching("deformable", 5.0, 4.0))
    assert not is_current(saved, Matching("deformable", 5.0, 6.0))
    assert not is_current(saved, Matching("normal_line", 5.0))
    assert is_current({"max_distance_mm": 5.0, "match_method": "normal_line"}, Matching("normal_line", 5.0, 6.0))


def test_rigid_registration_is_reused(tmp_path: Path) -> None:
    """The rigid registration of the normal_line run is reused without running the ICP again."""
    rigid = {"matrix": np.eye(4).tolist(), "start": "lv17", "mean_distance_mm": 1.2, "rotation_deg": 3.0}
    rigid_path = tmp_path / "registration.json"
    rigid_path.write_text(json.dumps({**rigid, "matched_fraction": 0.9, "match_method": "normal_line"}))
    missing = tmp_path / "missing"
    registration = rigid_registration(missing, missing, None, rigid_path)
    assert (registration.start, registration.mean_distance_mm) == ("lv17", 1.2)
    assert np.isnan(registration.matched_fraction) and registration.match_method == ""
    own = rigid_registration(missing, missing, {**rigid, "start": "scanner"}, rigid_path)
    assert own.start == "scanner"


def test_segmentation_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both datasets need a segmentation folder and pattern."""
    for name in ("CGPS1_SEGMENTATION_FOLDER", "CGPS1_SEGMENTATION_PATTERN", "CGPS10_SEGMENTATION_PATTERN"):
        monkeypatch.setenv(name, f"/data/{name}")
    monkeypatch.delenv("CGPS10_SEGMENTATION_FOLDER", raising=False)
    with pytest.raises(SystemExit, match="CGPS10_SEGMENTATION_FOLDER"):
        segmentation_sources()
    monkeypatch.setenv("CGPS10_SEGMENTATION_FOLDER", "/data/ten")
    sources = segmentation_sources()
    assert sources["CGPS10"].segmentation_folder == "/data/ten"
    assert sources["CGPS1"].segmentation_pattern == "/data/CGPS1_SEGMENTATION_PATTERN"


def test_run_name_and_suffix() -> None:
    """The normal_line run keeps its folder and file names; the deformable run gets its own."""
    assert run_name("normal_line") == RUN_NAME and match_suffix("normal_line") == ""
    assert run_name("deformable") == f"{RUN_NAME}_deformable" and match_suffix("deformable") == "_deformable"
