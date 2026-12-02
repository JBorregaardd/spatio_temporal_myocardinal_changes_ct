"""Tests for the export of the CGPS1 and ICP-registered CGPS10 surfaces to 3D Slicer."""
import sys
from pathlib import Path

import numpy as np
import vtk
from scipy.spatial.transform import Rotation
from vtk.util.numpy_support import vtk_to_numpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "repeated_measures" / "bullseye"))

from mesh_delta import mesh_points  # noqa: E402
from slicer_overlay import LOADER, moved_mesh, slicer_transform  # noqa: E402


def _matrix() -> np.ndarray:
    """A rigid 4x4 matrix with rotation and translation."""
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", [20, -10, 35], degrees=True).as_matrix()
    matrix[:3, 3] = [5.0, -3.0, 12.0]
    return matrix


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


def test_loader_is_valid_python() -> None:
    """The Slicer loader filled in for a subject compiles."""
    compile(LOADER.format(folder="/data/a_b/slicer", subject="a_b", transform="t.tfm"), "load_in_slicer.py", "exec")
