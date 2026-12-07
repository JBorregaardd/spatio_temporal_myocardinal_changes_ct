"""Tests for the export of the CGPS1 and registered (and deformed) CGPS10 surfaces to 3D Slicer."""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import vtk
from scipy.spatial.transform import Rotation
from vtk.util.numpy_support import vtk_to_numpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "repeated_measures" / "bullseye"))

from mesh_delta import REGISTRATION_FILE, REGISTRATION_MESH, THICKNESS_MESH, Grid, mesh_points  # noqa: E402
from slicer_overlay import (  # noqa: E402
    DEFORMATION_TRANSFORM_FILE,
    DEFORMED_SURFACES,
    LOADER,
    LOADER_FILE,
    SLICER_FOLDER,
    displacement_transform,
    export_subject,
    moved_mesh,
    slicer_transform,
    undeformed_points,
)
from tests.test_mesh_delta_deformable import SQUASH, _endocardium, _heart  # noqa: E402

from utils import utils  # noqa: E402


def _matrix() -> np.ndarray:
    """A rigid 4x4 matrix with rotation and translation."""
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", [20, -10, 35], degrees=True).as_matrix()
    matrix[:3, 3] = [5.0, -3.0, 12.0]
    return matrix


def _squash_field(grid: Grid) -> np.ndarray:
    """Field of a squash along the physical z axis by ``SQUASH``, x -> x + (SQUASH - 1) * z * e_z, on a grid."""
    index = np.indices(grid.shape)[::-1].reshape(3, -1).T
    points = grid.origin + (index * grid.spacing) @ grid.direction.T
    physical = np.zeros_like(points)
    physical[:, 2] = (SQUASH - 1) * points[:, 2]
    along_axes = (physical @ grid.direction).T
    return along_axes[::-1].reshape(3, *grid.shape)


def _grid() -> Grid:
    """A grid with flipped and swapped axes around the origin."""
    direction = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    return Grid.covering(np.array([-30.0, 30.0, -40.0]), direction, np.array([60.0, 60.0, 80.0]), 1.5)


def test_slicer_transform_is_the_resampling_direction() -> None:
    """The ITK transform takes a registered (CGPS1 space) point back to where it was in the CGPS10 scan."""
    matrix = _matrix()
    original = np.array([10.0, -40.0, 75.0])
    registered = matrix[:3, :3] @ original + matrix[:3, 3]
    np.testing.assert_allclose(slicer_transform(matrix).TransformPoint(registered.tolist()), original, atol=1e-9)


def test_moved_mesh_rotates_points_and_normals() -> None:
    """Points get the full rigid motion and the normals only its rotation, so they stay unit length and outward."""
    source = vtk.vtkSphereSource()
    source.SetCenter(1.0, 2.0, 3.0)
    source.Update()
    matrix = _matrix()
    moved = moved_mesh(source.GetOutput(), matrix)
    points = mesh_points(moved)
    normals = vtk_to_numpy(moved.GetPointData().GetNormals())
    centre = matrix[:3, :3] @ np.array([1.0, 2.0, 3.0]) + matrix[:3, 3]
    np.testing.assert_allclose(np.linalg.norm(points - centre, axis=1), 0.5, atol=1e-6)
    outward = (points - centre) / np.linalg.norm(points - centre, axis=1, keepdims=True)
    np.testing.assert_allclose(np.sum(normals * outward, axis=1), 1.0, atol=1e-3)


def test_undeformed_points_invert_the_field() -> None:
    """Points squashed along z are put back where the field takes them from."""
    grid = _grid()
    field = _squash_field(grid)
    original = np.array([[3.0, -4.0, 20.0], [-10.0, 12.0, -30.0], [0.0, 0.0, 35.0]])
    squashed = original * [1.0, 1.0, SQUASH]
    found, error = undeformed_points(grid, field, squashed)
    np.testing.assert_allclose(grid.displacement_at(field, original) + original, squashed, atol=1e-9)
    np.testing.assert_allclose(found, original, atol=0.02)
    assert error < 0.02


def test_displacement_transform_follows_the_field() -> None:
    """The ITK transform moves a point by the field's physical displacement, also with flipped grid axes."""
    grid = _grid()
    field = _squash_field(grid)
    transform = displacement_transform(grid, field)
    for point in ([3.0, -4.0, 20.0], [-10.0, 12.0, -30.0]):
        expected = np.array(point) * [1.0, 1.0, SQUASH]
        np.testing.assert_allclose(transform.TransformPoint(point), expected, atol=1e-6)


def _write_pipeline_folder(folder: Path, squash: float, thickening: float) -> None:
    """Pipeline folder with the synthetic endocardium as both the thickness and the registration mesh."""
    (folder / "surfaces").mkdir(parents=True)
    for source in (THICKNESS_MESH, REGISTRATION_MESH):
        writer = vtk.vtkPolyDataWriter()
        writer.SetInputData(_endocardium(squash, thickening))
        writer.SetFileName(str(folder / source))
        writer.Write()


def test_export_subject_deforms_the_cgps10_surfaces(tmp_path: Path) -> None:
    """The squashed CGPS10 surfaces are put back on CGPS1, and the deformation file takes CGPS1 points to CGPS10."""
    fixed_dir, moving_dir, work_dir = tmp_path / "CGPS1", tmp_path / "CGPS10", tmp_path / "run" / "a_b"
    _write_pipeline_folder(fixed_dir, 1.0, 1.0)
    _write_pipeline_folder(moving_dir, SQUASH, 1.1)
    work_dir.mkdir(parents=True)
    (work_dir / REGISTRATION_FILE).write_text(json.dumps({"matrix": np.eye(4).tolist(), "stiffness_mm": 4.0}))
    segmentations = (tmp_path / "fixed.nii.gz", tmp_path / "moving.nii.gz")
    sitk.WriteImage(_heart(1.0), str(segmentations[0]))
    sitk.WriteImage(_heart(SQUASH), str(segmentations[1]))

    result = export_subject(fixed_dir, moving_dir, work_dir, segmentations)
    folder = work_dir / SLICER_FOLDER
    assert result["folder"] == str(folder) and np.isnan(result["saved_difference_mm"])
    assert result["inverse_error_mm"] < 0.05

    fixed = mesh_points(utils.read_vtk_mesh(str(fixed_dir / THICKNESS_MESH)))
    moving = mesh_points(utils.read_vtk_mesh(str(moving_dir / THICKNESS_MESH)))
    deformed = utils.read_vtk_mesh(str(folder / "CGPS10_endocardium_thickness_deformed.vtk"))
    error = np.linalg.norm(mesh_points(deformed) - fixed, axis=1)
    rigid_error = np.linalg.norm(moving - fixed, axis=1)
    assert np.median(error) < 1.0 and np.percentile(error, 95) < 1.5 < np.percentile(rigid_error, 95)
    thickness = vtk_to_numpy(deformed.GetPointData().GetArray("Distance"))
    np.testing.assert_allclose(
        thickness,
        1.1 * vtk_to_numpy(utils.read_vtk_mesh(str(fixed_dir / THICKNESS_MESH)).GetPointData().GetArray("Distance")),
    )

    transform = sitk.ReadTransform(str(folder / DEFORMATION_TRANSFORM_FILE))
    inside = np.abs(fixed[:, 2]) < 30
    moved = np.array([transform.TransformPoint(point.tolist()) for point in fixed[inside]])
    assert np.median(np.linalg.norm(moved - moving[inside], axis=1)) < 1.0
    assert all((folder / name).is_file() for name in DEFORMED_SURFACES)
    compile((folder / LOADER_FILE).read_text(), LOADER_FILE, "exec")


def test_loader_is_valid_python() -> None:
    """The Slicer loader filled in for a subject compiles and names the deformed surfaces that are written."""
    loader = LOADER.format(folder="/data/a_b/slicer", subject="a_b", transform="t.tfm", deformation="d.h5")
    compile(loader, "load_in_slicer.py", "exec")
    assert all(name in loader for name in DEFORMED_SURFACES)
