"""Tests for the per-subject wall thickness change computed on the mesh between CGPS1 and CGPS10."""
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import vtk
from vtk.util.numpy_support import vtk_to_numpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "repeated_measures" / "bullseye"))

from mesh_delta import (  # noqa: E402
    apply_matrix,
    barycentric_weights,
    mesh_points,
    oriented_surface,
    rotation_angle_deg,
    smooth_directions,
    transfer_thickness,
    transform_matrix,
    with_arrays,
)


def _rigid(angle_deg: float, translation: tuple[float, float, float]) -> sitk.VersorRigid3DTransform:
    """Rotation about z through a centre followed by a translation."""
    transform = sitk.VersorRigid3DTransform()
    transform.SetCenter((5.0, -3.0, 2.0))
    transform.SetRotation((0.0, 0.0, 1.0), np.radians(angle_deg))
    transform.SetTranslation(translation)
    return transform


def test_transform_matrix_matches_sitk() -> None:
    """The 4x4 matrix maps points like the composite SimpleITK transform it is made from."""
    composite = sitk.CompositeTransform([_rigid(30, (1.0, 2.0, 3.0)), sitk.TranslationTransform(3, (0.0, 0.0, -4.0))])
    points = np.random.default_rng(0).normal(size=(10, 3)) * 50
    expected = np.array([composite.TransformPoint(tuple(point)) for point in points])
    np.testing.assert_allclose(apply_matrix(transform_matrix(composite), points), expected, atol=1e-9)


def test_rotation_angle() -> None:
    """The rotation angle of a rigid matrix is recovered."""
    assert np.isclose(rotation_angle_deg(transform_matrix(_rigid(25, (0.0, 0.0, 0.0)))), 25)


def _sphere(radius: float, centre: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> vtk.vtkPolyData:
    """Triangulated sphere without the generated normals."""
    source = vtk.vtkSphereSource()
    source.SetRadius(radius)
    source.SetCenter(centre)
    source.SetThetaResolution(60)
    source.SetPhiResolution(60)
    source.Update()
    sphere = source.GetOutput()
    sphere.GetPointData().RemoveArray("Normals")
    return sphere


def _with_x_scalars(mesh: vtk.vtkPolyData) -> vtk.vtkPolyData:
    """Copy of a mesh whose active scalars are the x coordinate of each vertex."""
    return with_arrays(mesh, {"value": mesh_points(mesh)[:, 0]}, "value")


def test_oriented_surface_points_out_of_the_cavity() -> None:
    """Point and cell normals point outwards, also for a surface turned inside out or mirrored."""
    reverse = vtk.vtkReverseSense()
    reverse.SetInputData(_sphere(10.0))
    reverse.Update()
    mirror = vtk.vtkTransform()
    mirror.Scale(-1.0, 1.0, 1.0)
    mirrored = vtk.vtkTransformFilter()
    mirrored.SetInputData(_sphere(10.0))
    mirrored.SetTransform(mirror)
    mirrored.Update()
    for mesh in (_sphere(10.0), reverse.GetOutput(), mirrored.GetOutput()):
        surface, point_normals, cell_normals = oriented_surface(mesh)
        points = mesh_points(surface)
        faces = vtk_to_numpy(surface.GetPolys().GetConnectivityArray()).reshape(-1, 3)
        assert np.all(np.sum(point_normals * points, axis=1) > 0)
        assert np.all(np.sum(cell_normals * points[faces].mean(axis=1), axis=1) > 0)


def test_smooth_directions_removes_noise() -> None:
    """Noisy normals of a plane come closer to the true normal and stay unit length."""
    rng = np.random.default_rng(0)
    grid = np.stack(np.meshgrid(np.arange(30.0), np.arange(30.0)), axis=-1).reshape(-1, 2)
    points = np.column_stack([grid, np.zeros(len(grid))])
    noisy = np.array([0.0, 0.0, 1.0]) + rng.normal(scale=0.3, size=points.shape)
    noisy /= np.linalg.norm(noisy, axis=1, keepdims=True)
    smoothed = smooth_directions(points, noisy)
    np.testing.assert_allclose(np.linalg.norm(smoothed, axis=1), 1.0)
    assert np.mean(smoothed[:, 2]) > np.mean(noisy[:, 2]) + 0.03


def test_barycentric_weights_interpolate_inside_triangle() -> None:
    """The weights reproduce the point from the corners and degenerate triangles get equal weights."""
    corners = np.array([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], [[1.0, 1.0, 1.0]] * 3])
    points = np.array([[0.5, 1.0, 0.0], [1.0, 1.0, 1.0]])
    weights = barycentric_weights(points, corners)
    np.testing.assert_allclose(np.einsum("hc,hcd->hd", weights[:1], corners[:1]), points[:1], atol=1e-12)
    np.testing.assert_allclose(weights[1], [1 / 3, 1 / 3, 1 / 3])


def test_transfer_thickness_along_the_wall_normal() -> None:
    """Each vertex takes the value straight across on a larger sphere, interpolated over the crossed triangle."""
    fixed = _sphere(20.0)
    values, distance = transfer_thickness(fixed, _with_x_scalars(_sphere(22.0)), max_distance=5.0)
    np.testing.assert_allclose(distance, 2.0, atol=0.1)
    np.testing.assert_allclose(values, 1.1 * mesh_points(fixed)[:, 0], atol=0.2)
    inward, inward_distance = transfer_thickness(fixed, _with_x_scalars(_sphere(18.0)), max_distance=5.0)
    np.testing.assert_allclose(inward_distance, 2.0, atol=0.1)
    assert np.isfinite(inward).all()


def test_transfer_thickness_max_distance_and_facing() -> None:
    """No value beyond the maximum distance, and surfaces facing the other way are skipped."""
    fixed = _sphere(20.0)
    values, distance = transfer_thickness(fixed, _with_x_scalars(_sphere(30.0)), max_distance=5.0)
    assert np.isnan(values).all() and np.isnan(distance).all()
    top = int(np.argmax(mesh_points(fixed)[:, 2]))
    bubble = _with_x_scalars(_sphere(1.0, (0.0, 0.0, 17.0)))
    _, bubble_distance = transfer_thickness(fixed, bubble, max_distance=5.0)
    assert np.isclose(bubble_distance[top], 2.0, atol=0.05)
