#################################################################################################################################################
# This script computes the change in LV wall thickness (CGPS10 - CGPS1, in mm) of single point on the mesh.
# For each subject the CGPS10 wall (surfaces/myocardium.vtk) is rigidly registered onto the CGPS1 wall with ICP, started both from the raw
# scanner frames and from the long-axis alignment of the two lv17 transforms, keeping the start with the smallest residual. The
# CGPS10 thickness (surfaces/dist_source.vtk) is then moved onto each CGPS1 endocardial vertex along a straight line through the wall:
# the vertex's normal, averaged over its neighbours as the pipeline does with its thickness vectors so neighbouring lines do not cross,
# is followed both into the cavity and out into the wall, up to --max-distance-mm each way. The nearest crossing of the registered
# CGPS10 endocardium that faces the same way gives the CGPS10 thickness, interpolated over the crossed triangle,
# and the difference is taken per CGPS1 vertex.
# Each subject's difference mesh (delta_mesh.vtk, binary) and registration (registration.json) are saved in
# <PROJECT_ROOT>/output/CGPS1_CGPS10_mesh_delta_0mm/<CGPS1 id>_<CGPS10 id>/, and the registration quality of all of them in
# registration_qc.csv in that run folder. Saved registrations are reused (unless --overwrite) and the difference mesh is only remade
# for another --max-distance-mm, --match or --stiffness-mm. Without --all only --n random subjects (or --subjects) are
# processed; the same --n and --seed pick the same subjects in the two bullseye scripts. Subjects run in parallel with --workers.
# With --match deformable the CGPS10 thickness is taken at the anatomically corresponding place instead, for when the two walls differ in
# length or shape. After the rigid ICP (reused from the normal_line run when it is saved there), CGPS10 is bent onto CGPS1 by a smooth
# deformation (multichannel demons, coarse to fine) of the signed distance maps of the LV cavity, left atrium and aorta of the
# TotalSegmentator segmentations. The myocardium itself is left out, so the wall thickness cannot steer the fit, and the atrium and aorta
# anchor the base at the valves. Each CGPS1 endocardial vertex is moved by the deformation, and the same line search then finds the
# CGPS10 endocardium from there. --stiffness-mm (Gaussian width of the smoothing) sets how stiff the deformation is. The results go to
# their own run folder, output/CGPS1_CGPS10_mesh_delta_deformable_0mm, and registration_qc.csv adds the Dice of the LV cavity before and
# after the deformation, its median and 95th percentile size at the vertices and its smallest Jacobian determinant (0 or less means the
# deformation folds). It needs CGPS1_SEGMENTATION_FOLDER, CGPS1_SEGMENTATION_PATTERN, CGPS10_SEGMENTATION_FOLDER and
# CGPS10_SEGMENTATION_PATTERN in the .env: the segmentations the pipeline runs were made from (the ED ones for CGPS10).
# It needs the links table <PROJECT_ROOT>/df/CGPS1_CGPS10_links.csv and the finished pipeline runs
# with 0 mm aortic exclusion of both datasets, e.g. output/CGPS1_0mm and output/CGPS10_0mm.
# e.g. uv run repeated_measures/bullseye/mesh_delta.py --all --workers 8
#      uv run repeated_measures/bullseye/mesh_delta.py --n 20 --seed 0 --max-distance-mm 5 --workers 8
#      uv run repeated_measures/bullseye/mesh_delta.py --match deformable --all --workers 8
#################################################################################################################################################

import argparse
import itertools
import json
import os
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import vtk
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "repeated_measures"))

from pipeline import DONE_MARKER, DataSource, load_environment, run_output_dir  # noqa: E402
from spaghetti_plot import DATASETS, LINKS_FILE, read_ids  # noqa: E402
from utils import utils  # noqa: E402

AORTA_EXCLUSION_MM = 0
RUN_NAME = "CGPS1_CGPS10_mesh_delta"
THICKNESS_MESH = os.path.join("surfaces", "dist_source.vtk")
REGISTRATION_MESH = os.path.join("surfaces", "myocardium.vtk")
TRANSFORM_FILE = "lv17_transform.txt"
DELTA_MESH = "delta_mesh.vtk"
REGISTRATION_FILE = "registration.json"
QC_FILE = "registration_qc.csv"
MAX_DISTANCE_MM = 5.0
MATCH_METHODS = ("normal_line", "deformable")
MATCH_METHOD = MATCH_METHODS[0]
DEFORMABLE_LABELS = {"LV cavity": 3, "left atrium": 2, "aorta": 6}
ROI_LABELS = (1, 3)
ROI_MARGIN_MM = 20.0
DISTANCE_CLIP_MM = 10.0
DEFORMABLE_LEVELS_MM = (6.0, 3.0, 1.5)
DEFORMABLE_ITERATIONS = (80, 50, 30)
STIFFNESS_MM = 4.0
UPDATE_SIGMA_VOXELS = 1.0
MESH_TOLERANCE_MM = 2.0
DEFORMATION_FILE = "deformation.npz"
DEFORMATION_QC = (
    "cavity_dice_rigid",
    "cavity_dice_deformable",
    "deformation_median_mm",
    "deformation_p95_mm",
    "min_jacobian",
)
RIGID_FIELDS = ("matrix", "start", "mean_distance_mm", "rotation_deg")
SEGMENTATION_VARIABLES = ("SEGMENTATION_FOLDER", "SEGMENTATION_PATTERN")
NORMAL_NEIGHBOURS = 20
NORMAL_ITERATIONS = 5
ICP_ITERATIONS = 100
ICP_LANDMARKS = 5000


@dataclass
class Registration:
    """Rigid registration of a CGPS10 scan onto its CGPS1 scan.

    Attributes:
        matrix: 4x4 matrix taking CGPS10 physical points to CGPS1 physical points, as nested lists.
        start: Start of the ICP that was kept, ``scanner`` or ``lv17``.
        mean_distance_mm: Mean distance of the registered CGPS10 wall vertices to the nearest CGPS1 wall vertex.
        rotation_deg: Rotation angle of ``matrix`` in degrees.
        matched_fraction: Fraction of CGPS1 endocardial vertices whose line crosses the CGPS10 endocardium.
        median_match_mm: Median distance along the line from the matched CGPS1 vertices to the CGPS10 endocardium.
        max_distance_mm: Largest match distance the difference mesh was made with; a different one remakes it.
        match_method: Matching method the difference mesh was made with; a different one remakes it.
        stiffness_mm: Smoothing of the deformation (deformable matching only); a different one remakes it.
        cavity_dice_rigid: Dice of the LV cavities after the rigid registration (deformable matching only).
        cavity_dice_deformable: Dice of the LV cavities after the deformation (deformable matching only).
        deformation_median_mm: Median size of the deformation at the CGPS1 endocardial vertices.
        deformation_p95_mm: 95th percentile size of the deformation at the CGPS1 endocardial vertices.
        min_jacobian: Smallest Jacobian determinant of the deformation; 0 or less means it folds.
    """

    matrix: list[list[float]]
    start: str
    mean_distance_mm: float
    rotation_deg: float
    matched_fraction: float = np.nan
    median_match_mm: float = np.nan
    max_distance_mm: float = np.nan
    match_method: str = ""
    stiffness_mm: float = np.nan
    cavity_dice_rigid: float = np.nan
    cavity_dice_deformable: float = np.nan
    deformation_median_mm: float = np.nan
    deformation_p95_mm: float = np.nan
    min_jacobian: float = np.nan


@dataclass(frozen=True)
class Matching:
    """How the CGPS10 thickness is matched to the CGPS1 vertices.

    Attributes:
        method: ``normal_line`` (rigid registration only) or ``deformable`` (rigid registration, then a deformation).
        max_distance_mm: Largest distance searched along each CGPS1 vertex's line in each direction.
        stiffness_mm: Gaussian width in mm with which the deformation is smoothed (deformable only).
    """

    method: str = MATCH_METHOD
    max_distance_mm: float = MAX_DISTANCE_MM
    stiffness_mm: float = STIFFNESS_MM


@dataclass(frozen=True)
class Grid:
    """Isotropic grid in a scanner space, the axes along those of a segmentation.

    Attributes:
        origin: Physical point of the centre of the first voxel.
        direction: 3x3 direction matrix whose columns are the physical directions of the x, y and z axes.
        spacing: Voxel size in mm.
        size: Number of voxels along x, y and z.
    """

    origin: np.ndarray
    direction: np.ndarray
    spacing: float
    size: tuple[int, int, int]

    @classmethod
    def covering(cls, lower: np.ndarray, direction: np.ndarray, extent: np.ndarray, spacing: float) -> "Grid":
        """Grid with the given voxel size from a box's lower corner over its extent along the axes."""
        return cls(lower, direction, spacing, tuple(int(np.ceil(length / spacing)) + 1 for length in extent))

    @property
    def shape(self) -> tuple[int, int, int]:
        """Array shape (z, y, x)."""
        return self.size[::-1]

    def image(self) -> sitk.Image:
        """Empty image on the grid, as a resampling reference."""
        image = sitk.Image(self.size, sitk.sitkUInt8)
        image.SetOrigin(self.origin.tolist())
        image.SetSpacing([self.spacing] * 3)
        image.SetDirection(self.direction.flatten().tolist())
        return image

    def corners(self) -> np.ndarray:
        """(8, 3) physical points of the corner voxels."""
        indices = np.array(list(itertools.product(*[(0, n - 1) for n in self.size])), dtype=np.float64)
        return self.origin + (indices * self.spacing) @ self.direction.T

    def displacement_at(self, field: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Physical displacement at points, interpolated from a field on the grid.

        Args:
            field: (3, z, y, x) displacement in mm along the grid's z, y and x axes.
            points: (N, 3) physical points.

        Returns:
            (N, 3) physical displacements.
        """
        index = ((points - self.origin) @ self.direction / self.spacing).T[::-1]
        along_axes = np.array([map_coordinates(component, index, order=1, mode="nearest") for component in field])
        return along_axes[::-1].T @ self.direction.T


def mesh_points(mesh: vtk.vtkPolyData) -> np.ndarray:
    """(N, 3) vertex coordinates of a mesh."""
    return vtk_to_numpy(mesh.GetPoints().GetData()).astype(np.float64)


def point_array(mesh: vtk.vtkPolyData, name: str) -> np.ndarray:
    """A named point data array of a mesh as float64."""
    return vtk_to_numpy(mesh.GetPointData().GetArray(name)).astype(np.float64)


def apply_matrix(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 homogeneous matrix to (N, 3) points."""
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def rotation_angle_deg(matrix: np.ndarray) -> float:
    """Rotation angle in degrees of the rotation part of a rigid 4x4 matrix."""
    cosine = (np.trace(matrix[:3, :3]) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def transform_matrix(transform: sitk.Transform) -> np.ndarray:
    """4x4 matrix of a rigid (or affine) SimpleITK transform, found by mapping the origin and the unit vectors.

    Args:
        transform: Transform taking points of the aligned LV frame to physical points, as used by ``sitk.Resample``.

    Returns:
        The 4x4 homogeneous matrix of the transform.
    """
    origin = np.array(transform.TransformPoint((0.0, 0.0, 0.0)))
    matrix = np.eye(4)
    for axis in range(3):
        unit = [0.0, 0.0, 0.0]
        unit[axis] = 1.0
        matrix[:3, axis] = np.array(transform.TransformPoint(tuple(unit))) - origin
    matrix[:3, 3] = origin
    return matrix


def lv17_start(fixed_dir: Path, moving_dir: Path) -> np.ndarray:
    """Start matrix that gives the moving scan the long-axis orientation of the fixed scan, from their lv17 transforms.

    Args:
        fixed_dir: Pipeline output folder of the CGPS1 scan.
        moving_dir: Pipeline output folder of the CGPS10 scan.

    Returns:
        4x4 matrix taking moving physical points to fixed physical points.
    """
    fixed = transform_matrix(sitk.ReadTransform(str(fixed_dir / TRANSFORM_FILE)))
    moving = transform_matrix(sitk.ReadTransform(str(moving_dir / TRANSFORM_FILE)))
    return fixed @ np.linalg.inv(moving)


def transformed_mesh(mesh: vtk.vtkPolyData, matrix: np.ndarray) -> vtk.vtkPolyData:
    """Copy of a mesh with its vertices moved by a 4x4 matrix."""
    moved = vtk.vtkPolyData()
    moved.DeepCopy(mesh)
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(apply_matrix(matrix, mesh_points(mesh)), deep=True))
    moved.SetPoints(points)
    return moved


def icp(fixed: vtk.vtkPolyData, moving: vtk.vtkPolyData, start: np.ndarray) -> tuple[np.ndarray, float]:
    """Rigid ICP of ``moving`` onto ``fixed`` from a start matrix, beginning by matching the centroids.

    Args:
        fixed: Mesh to register onto.
        moving: Mesh to move.
        start: 4x4 start matrix applied to ``moving`` before the ICP.

    Returns:
        The 4x4 matrix taking the original ``moving`` points onto ``fixed`` and the mean distance in mm of the moved
        vertices to the nearest fixed vertex.
    """
    source = transformed_mesh(moving, start)
    solver = vtk.vtkIterativeClosestPointTransform()
    solver.SetSource(source)
    solver.SetTarget(fixed)
    solver.GetLandmarkTransform().SetModeToRigidBody()
    solver.StartByMatchingCentroidsOn()
    solver.SetMaximumNumberOfIterations(ICP_ITERATIONS)
    solver.SetMaximumNumberOfLandmarks(ICP_LANDMARKS)
    solver.CheckMeanDistanceOn()
    solver.SetMaximumMeanDistance(1e-4)
    solver.Update()
    refined = np.array([[solver.GetMatrix().GetElement(i, j) for j in range(4)] for i in range(4)])
    matrix = refined @ start
    distance, _ = cKDTree(mesh_points(fixed)).query(apply_matrix(matrix, mesh_points(moving)))
    return matrix, float(distance.mean())


def register(fixed_dir: Path, moving_dir: Path) -> Registration:
    """Rigidly register the CGPS10 wall onto the CGPS1 wall, keeping the better of two ICP starts.

    Args:
        fixed_dir: Pipeline output folder of the CGPS1 scan.
        moving_dir: Pipeline output folder of the CGPS10 scan.

    Returns:
        The registration.
    """
    fixed = utils.read_vtk_mesh(str(fixed_dir / REGISTRATION_MESH))
    moving = utils.read_vtk_mesh(str(moving_dir / REGISTRATION_MESH))
    starts = {"scanner": np.eye(4), "lv17": lv17_start(fixed_dir, moving_dir)}
    results = {name: icp(fixed, moving, start) for name, start in starts.items()}
    best = min(results, key=lambda name: results[name][1])
    matrix, distance = results[best]
    return Registration(matrix.tolist(), best, distance, rotation_angle_deg(matrix))


def affine_transform(matrix: np.ndarray) -> sitk.AffineTransform:
    """SimpleITK transform of a 4x4 matrix."""
    transform = sitk.AffineTransform(3)
    transform.SetMatrix(matrix[:3, :3].flatten().tolist())
    transform.SetTranslation(matrix[:3, 3].tolist())
    return transform


def region_box(
    segmentation: sitk.Image, margin: float, labels: tuple[int, ...] = ROI_LABELS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Box around some labels of a segmentation, along its axes, widened by a margin on every side.

    Args:
        segmentation: Label map.
        margin: Margin in mm.
        labels: Labels the box encloses, by default the myocardium and the LV cavity.

    Returns:
        Physical lower corner, the 3x3 direction matrix and the (3,) extent in mm along x, y and z.

    Raises:
        ValueError: If none of the labels is present.
    """
    mask = sitk.Image(segmentation.GetSize(), sitk.sitkUInt8)
    mask.CopyInformation(segmentation)
    for label in labels:
        mask = mask | (segmentation == label)
    statistics = sitk.LabelShapeStatisticsImageFilter()
    statistics.Execute(mask)
    if not statistics.HasLabel(1):
        raise ValueError(f"No label {labels} in the segmentation.")
    box = np.array(statistics.GetBoundingBox(1))
    spacing = np.array(segmentation.GetSpacing())
    direction = np.array(segmentation.GetDirection()).reshape(3, 3)
    lower = np.array(segmentation.GetOrigin()) + direction @ (box[:3] * spacing - margin)
    return lower, direction, (box[3:] - 1) * spacing + 2 * margin


def check_mesh_fits(segmentation: sitk.Image, points: np.ndarray, tolerance: float = MESH_TOLERANCE_MM) -> None:
    """Check that an endocardial mesh spans the LV cavity of a segmentation, i.e. that the pipeline used it.

    Args:
        segmentation: Heart-chambers segmentation.
        points: (N, 3) vertices of the endocardial mesh.
        tolerance: Largest difference in mm between the mesh's and the cavity's extent along each axis.

    Raises:
        ValueError: If the extents differ by more than the tolerance.
    """
    lower, direction, extent = region_box(segmentation, 0.0, (DEFORMABLE_LABELS["LV cavity"],))
    along = (points - lower) @ direction
    offsets = np.concatenate([along.min(axis=0), along.max(axis=0) - extent])
    if np.abs(offsets).max() > tolerance:
        raise ValueError(
            f"The endocardial mesh does not fit the LV cavity of the segmentation (offsets {np.round(offsets, 1)} mm); "
            "check the *_SEGMENTATION_FOLDER and *_SEGMENTATION_PATTERN in the .env."
        )


def crop_to_grid(segmentation: sitk.Image, grid: Grid, transform: sitk.Transform) -> sitk.Image:
    """The part of a segmentation that a grid maps into, with two voxels to spare.

    Args:
        segmentation: Label map.
        grid: Grid in the fixed space.
        transform: Transform taking grid points to the segmentation's physical points.

    Returns:
        The cropped segmentation, with its physical position kept.

    Raises:
        ValueError: If the grid maps outside the segmentation.
    """
    mapped = np.array(
        [
            segmentation.TransformPhysicalPointToContinuousIndex(transform.TransformPoint(corner.tolist()))
            for corner in grid.corners()
        ]
    )
    low = np.maximum(np.floor(mapped.min(axis=0)).astype(int) - 2, 0)
    high = np.minimum(np.ceil(mapped.max(axis=0)).astype(int) + 3, segmentation.GetSize())
    if np.any(high <= low):
        raise ValueError("The region around the CGPS1 LV lies outside the segmentation.")
    return segmentation[int(low[0]) : int(high[0]), int(low[1]) : int(high[1]), int(low[2]) : int(high[2])]


def label_distance(
    segmentation: sitk.Image, label: int, grid: Grid, transform: sitk.Transform | None = None
) -> np.ndarray:
    """Signed distance in mm to the edge of one label on a grid, negative inside, clipped at ``DISTANCE_CLIP_MM``.

    Args:
        segmentation: Label map.
        label: Label value.
        grid: Grid to compute the distance on.
        transform: Transform taking grid points to the segmentation's physical points (default: identity).

    Returns:
        (z, y, x) float32 distances, ``DISTANCE_CLIP_MM`` everywhere when the label is missing on the grid. The
        distance maps of the label and of its outside are averaged, so the zero lies on the edge between voxels.
    """
    mask = sitk.Cast(segmentation == label, sitk.sitkFloat32)
    transform = transform if transform is not None else sitk.Transform(3, sitk.sitkIdentity)
    inside = sitk.Resample(mask, grid.image(), transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32) > 0.5
    count = int(np.count_nonzero(sitk.GetArrayViewFromImage(inside)))
    if count in (0, int(np.prod(grid.size))):
        return np.full(grid.shape, DISTANCE_CLIP_MM if count == 0 else -DISTANCE_CLIP_MM, dtype=np.float32)
    options = dict(insideIsPositive=False, squaredDistance=False, useImageSpacing=True)
    to_edge = sitk.SignedMaurerDistanceMap(inside, **options) - sitk.SignedMaurerDistanceMap(inside == 0, **options)
    distance = 0.5 * sitk.GetArrayFromImage(to_edge)
    return np.clip(distance, -DISTANCE_CLIP_MM, DISTANCE_CLIP_MM).astype(np.float32)


def warp(image: np.ndarray, field: np.ndarray, spacing: float) -> np.ndarray:
    """Image sampled at every grid point moved by a displacement field, image(x + field(x)).

    Args:
        image: (z, y, x) image.
        field: (3, z, y, x) displacement in mm along the z, y and x axes.
        spacing: Voxel size in mm.

    Returns:
        The warped (z, y, x) image.
    """
    coordinates = np.indices(image.shape, dtype=np.float64) + field / spacing
    return map_coordinates(image, coordinates, order=1, mode="nearest")


def demons(
    fixed: list[np.ndarray],
    moving: list[np.ndarray],
    spacing: float,
    iterations: int,
    stiffness_mm: float,
    field: np.ndarray | None = None,
) -> np.ndarray:
    """Multichannel demons registration: a smooth displacement field with moving(x + field(x)) close to fixed(x).

    Every step moves each voxel along the mean gradient of the fixed and the warped moving image of all channels
    together (symmetric forces), by at most half a voxel. The step is smoothed over ``UPDATE_SIGMA_VOXELS`` and the
    whole field over ``stiffness_mm``, which keeps the deformation smooth.

    Args:
        fixed: Fixed (z, y, x) images, one per channel, e.g. signed distance maps.
        moving: Moving images on the same grid, in the same order.
        spacing: Voxel size in mm.
        iterations: Number of steps.
        stiffness_mm: Gaussian width in mm of the smoothing of the field after every step.
        field: (3, z, y, x) start field in mm along the z, y and x axes (default: zero).

    Returns:
        (3, z, y, x) displacement field in mm along the z, y and x axes.
    """
    shape = fixed[0].shape
    field = np.zeros((3, *shape)) if field is None else field.astype(np.float64)
    grid = np.indices(shape, dtype=np.float64)
    fixed_gradients = [np.array(np.gradient(channel.astype(np.float64), spacing)) for channel in fixed]
    step_limit = 1 / spacing**2
    update_sigma = (0, *[UPDATE_SIGMA_VOXELS] * 3)
    field_sigma = (0, *[stiffness_mm / spacing] * 3)
    for _ in range(iterations):
        coordinates = grid + field / spacing
        numerator = np.zeros_like(field)
        denominator = np.zeros(shape)
        for fixed_channel, fixed_gradient, moving_channel in zip(fixed, fixed_gradients, moving):
            warped = map_coordinates(moving_channel.astype(np.float64), coordinates, order=1, mode="nearest")
            difference = warped - fixed_channel
            gradient = 0.5 * (fixed_gradient + np.array(np.gradient(warped, spacing)))
            numerator += difference * gradient
            denominator += np.sum(gradient**2, axis=0) + step_limit * difference**2
        update = gaussian_filter(-numerator / np.maximum(denominator, 1e-9), update_sigma)
        field = gaussian_filter(field + update, field_sigma)
    return field


def upsample(field: np.ndarray, spacing: float, shape: tuple[int, int, int], new_spacing: float) -> np.ndarray:
    """Displacement field moved to a finer grid with the same first voxel.

    Args:
        field: (3, z, y, x) displacement in mm.
        spacing: Voxel size of ``field`` in mm.
        shape: Shape (z, y, x) of the new grid.
        new_spacing: Voxel size of the new grid in mm.

    Returns:
        (3, *shape) displacement in mm.
    """
    coordinates = np.indices(shape, dtype=np.float64) * (new_spacing / spacing)
    return np.array([map_coordinates(component, coordinates, order=1, mode="nearest") for component in field])


def min_jacobian(field: np.ndarray, spacing: float) -> float:
    """Smallest Jacobian determinant of the mapping x + field(x); 0 or less where the deformation folds."""
    derivatives = np.stack([np.stack(np.gradient(component, spacing), axis=-1) for component in field], axis=-2)
    return float(np.linalg.det(derivatives + np.eye(3)).min())


def dice(first: np.ndarray, second: np.ndarray) -> float:
    """Dice overlap of two masks, NaN when both are empty."""
    total = int(first.sum()) + int(second.sum())
    return float(2 * np.logical_and(first, second).sum() / total) if total else np.nan


def deformation_field(
    fixed: sitk.Image, moving: sitk.Image, matrix: np.ndarray, stiffness_mm: float = STIFFNESS_MM
) -> tuple[Grid, np.ndarray, dict[str, float]]:
    """Deformation of the rigidly registered CGPS10 label maps onto the CGPS1 ones, on a grid around the CGPS1 LV.

    The labels of ``DEFORMABLE_LABELS`` (LV cavity, left atrium and aorta, not the myocardium) of both segmentations
    become signed distance maps on grids around the CGPS1 LV, from coarse to fine (``DEFORMABLE_LEVELS_MM``), which
    ``demons`` matches level by level.

    Args:
        fixed: CGPS1 heart-chambers segmentation.
        moving: CGPS10 heart-chambers segmentation.
        matrix: 4x4 rigid registration taking CGPS10 physical points to CGPS1 physical points.
        stiffness_mm: Gaussian width in mm of the smoothing of the deformation.

    Returns:
        The finest grid, the (3, z, y, x) displacement field on it in mm along the grid's z, y and x axes, which takes
        each CGPS1 point to its partner in the rigidly registered CGPS10 frame, and the LV cavity Dice before and after
        the deformation and the smallest Jacobian determinant.
    """
    lower, direction, extent = region_box(fixed, ROI_MARGIN_MM)
    to_moving = affine_transform(np.linalg.inv(matrix))
    finest = Grid.covering(lower, direction, extent, DEFORMABLE_LEVELS_MM[-1])
    fixed = crop_to_grid(fixed, finest, affine_transform(np.eye(4)))
    moving = crop_to_grid(moving, finest, to_moving)
    field, previous = None, None
    for spacing, iterations in zip(DEFORMABLE_LEVELS_MM, DEFORMABLE_ITERATIONS):
        grid = Grid.covering(lower, direction, extent, spacing)
        fixed_maps = [label_distance(fixed, label, grid) for label in DEFORMABLE_LABELS.values()]
        moving_maps = [label_distance(moving, label, grid, to_moving) for label in DEFORMABLE_LABELS.values()]
        start = None if field is None else upsample(field, previous, grid.shape, spacing)
        field = demons(fixed_maps, moving_maps, spacing, iterations, stiffness_mm, start)
        previous = spacing
    cavity = list(DEFORMABLE_LABELS).index("LV cavity")
    quality = {
        "cavity_dice_rigid": dice(fixed_maps[cavity] < 0, moving_maps[cavity] < 0),
        "cavity_dice_deformable": dice(fixed_maps[cavity] < 0, warp(moving_maps[cavity], field, spacing) < 0),
        "min_jacobian": min_jacobian(field, spacing),
    }
    return grid, field, quality


def deform(
    fixed: sitk.Image, moving: sitk.Image, matrix: np.ndarray, points: np.ndarray, stiffness_mm: float = STIFFNESS_MM
) -> tuple[np.ndarray, dict[str, float]]:
    """The deformation of ``deformation_field`` evaluated at CGPS1 points.

    Args:
        fixed: CGPS1 heart-chambers segmentation.
        moving: CGPS10 heart-chambers segmentation.
        matrix: 4x4 rigid registration taking CGPS10 physical points to CGPS1 physical points.
        points: (N, 3) CGPS1 physical points to evaluate the deformation at, e.g. the endocardial vertices.
        stiffness_mm: Gaussian width in mm of the smoothing of the deformation.

    Returns:
        (N, 3) displacements in mm taking each point to its partner in the rigidly registered CGPS10 frame, and the
        quality measures of ``DEFORMATION_QC``.
    """
    grid, field, quality = deformation_field(fixed, moving, matrix, stiffness_mm)
    displacement = grid.displacement_at(field, points)
    size = np.linalg.norm(displacement, axis=1)
    quality |= {"deformation_median_mm": float(np.median(size)), "deformation_p95_mm": float(np.percentile(size, 95))}
    return displacement, quality


def oriented_surface(mesh: vtk.vtkPolyData) -> tuple[vtk.vtkPolyData, np.ndarray, np.ndarray]:
    """Triangulated copy of a closed surface with consistent point and cell normals pointing out of the enclosed cavity.

    Args:
        mesh: Surface mesh; its points and point data are kept.

    Returns:
        The triangulated mesh, its (N, 3) unit point normals and its (C, 3) unit cell normals.
    """
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputData(mesh)
    triangles.PassVertsOff()
    triangles.PassLinesOff()
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(triangles.GetOutputPort())
    normals.ComputePointNormalsOn()
    normals.ComputeCellNormalsOn()
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.Update()
    surface = normals.GetOutput()
    points = mesh_points(surface)
    centre = points.mean(axis=0)
    cell_centres = points[vtk_to_numpy(surface.GetPolys().GetConnectivityArray()).reshape(-1, 3)].mean(axis=1)
    point_normals = vtk_to_numpy(surface.GetPointData().GetNormals()).astype(np.float64)
    cell_normals = vtk_to_numpy(surface.GetCellData().GetNormals()).astype(np.float64)
    return surface, _outwards(point_normals, points - centre), _outwards(cell_normals, cell_centres - centre)


def _outwards(normals: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Normals flipped when most of them point towards the centre they are offset from (VTK can return point and
    cell normals of opposite sign)."""
    return -normals if np.mean(np.sum(normals * offsets, axis=1)) < 0 else normals


def smooth_directions(
    points: np.ndarray, directions: np.ndarray, neighbours: int = NORMAL_NEIGHBOURS, iterations: int = NORMAL_ITERATIONS
) -> np.ndarray:
    """Unit directions averaged over the nearest vertices, like the pipeline's smoothing of its thickness vectors.

    Each pass replaces every direction by the mean of the directions of its ``neighbours - 1`` nearest other vertices, so
    neighbouring lines run almost parallel and do not cross close to the wall.

    Args:
        points: (N, 3) vertices.
        directions: (N, 3) directions at the vertices, e.g. the normals.
        neighbours: Neighbourhood size, the vertex itself included.
        iterations: Number of passes.

    Returns:
        (N, 3) smoothed unit directions.
    """
    k = min(neighbours, len(points))
    _, ids = cKDTree(points).query(points, k=k)
    ids = ids.reshape(len(points), -1)
    weights = (ids != np.arange(len(points))[:, None]).astype(np.float64)
    counts = weights.sum(axis=1, keepdims=True)
    smoothed = directions.astype(np.float64)
    for _ in range(iterations):
        mean = np.einsum("nk,nkd->nd", weights, smoothed[ids]) / np.maximum(counts, 1)
        smoothed = np.where(counts > 0, mean, smoothed)
    length = np.linalg.norm(smoothed, axis=1, keepdims=True)
    return np.where(length > 1e-9, smoothed / np.maximum(length, 1e-12), directions)


def barycentric_weights(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Weights of the three corners of each triangle that interpolate to a point on it.

    Args:
        points: (H, 3) points on the triangles.
        corners: (H, 3, 3) corner coordinates of each triangle.

    Returns:
        (H, 3) non-negative weights summing to one (equal weights for a degenerate triangle).
    """
    first = corners[:, 0]
    edge_1, edge_2, offset = corners[:, 1] - first, corners[:, 2] - first, points - first
    d11 = np.sum(edge_1 * edge_1, axis=1)
    d12 = np.sum(edge_1 * edge_2, axis=1)
    d22 = np.sum(edge_2 * edge_2, axis=1)
    d01 = np.sum(offset * edge_1, axis=1)
    d02 = np.sum(offset * edge_2, axis=1)
    denominator = d11 * d22 - d12**2
    valid = denominator > 1e-12
    safe = np.where(valid, denominator, 1.0)
    second = (d22 * d01 - d12 * d02) / safe
    third = (d11 * d02 - d12 * d01) / safe
    weights = np.clip(np.stack([1 - second - third, second, third], axis=1), 0, None)
    weights = np.where(valid[:, None], weights, 1.0)
    return weights / weights.sum(axis=1, keepdims=True)


def line_crossings(
    surface: vtk.vtkPolyData, cell_normals: np.ndarray, origins: np.ndarray, directions: np.ndarray, max_distance: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest crossing of a surface facing the same way along the line through each origin, in both directions.

    Crossings of surface parts facing the other way (the cavity's opposite side or a wall seen from behind) are ignored.

    Args:
        surface: Triangulated surface.
        cell_normals: (C, 3) normals of the surface's triangles, oriented like ``directions``.
        origins: (N, 3) points the lines go through.
        directions: (N, 3) unit directions of the lines.
        max_distance: Largest distance from the origin searched in each direction.

    Returns:
        (N,) distance from the origin to the crossing, (N, 3) crossing points and (N,) crossed triangle ids; NaN and -1
        where the line does not cross within ``max_distance``.
    """
    locator = vtk.vtkCellLocator()
    locator.SetDataSet(surface)
    locator.BuildLocator()
    distance = np.full(len(origins), np.nan)
    crossing = np.full((len(origins), 3), np.nan)
    cells = np.full(len(origins), -1, dtype=np.int64)
    found_points, found_cells = vtk.vtkPoints(), vtk.vtkIdList()
    starts = origins - max_distance * directions
    ends = origins + max_distance * directions
    for i in range(len(origins)):
        found_points.Reset()
        found_cells.Reset()
        locator.IntersectWithLine(starts[i].tolist(), ends[i].tolist(), 1e-6, found_points, found_cells)
        count = min(found_points.GetNumberOfPoints(), found_cells.GetNumberOfIds())
        if count == 0:
            continue
        hit_cells = np.array([found_cells.GetId(j) for j in range(count)])
        facing = cell_normals[hit_cells] @ directions[i] > 0
        if not facing.any():
            continue
        hit_points = np.array([found_points.GetPoint(j) for j in range(count)])[facing]
        along = np.abs((hit_points - origins[i]) @ directions[i])
        best = int(np.argmin(along))
        distance[i] = along[best]
        crossing[i] = hit_points[best]
        cells[i] = hit_cells[facing][best]
    return distance, crossing, cells


def transfer_thickness(
    fixed: vtk.vtkPolyData, moving: vtk.vtkPolyData, max_distance: float, origins: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Value of the moving surface where a straight line through each fixed vertex crosses it.

    The line follows the fixed vertex's normal averaged over its neighbours (``smooth_directions``), both into the
    cavity and out into the wall. The nearest crossing of the moving surface facing the same way gives the value,
    interpolated between the corners of the crossed triangle.

    Args:
        fixed: Surface whose vertices get the values (CGPS1 endocardium).
        moving: Registered surface carrying the values as active point scalars (CGPS10 endocardium).
        max_distance: Largest distance in mm searched along the line in each direction.
        origins: (N, 3) points the lines go through instead of the fixed vertices, e.g. the vertices moved by a
            deformation onto their partners.

    Returns:
        (N,) transferred values and (N,) distances along the line to the crossing, both NaN where there is none.
    """
    _, fixed_normals, _ = oriented_surface(fixed)
    fixed_points = mesh_points(fixed)
    if len(fixed_normals) != len(fixed_points):
        raise ValueError("The normals filter changed the number of vertices of the fixed surface.")
    directions = smooth_directions(fixed_points, fixed_normals)
    cleaner = vtk.vtkCleanPolyData()
    cleaner.SetInputData(moving)
    cleaner.Update()
    surface, _, cell_normals = oriented_surface(cleaner.GetOutput())
    starts = fixed_points if origins is None else origins
    distance, crossing, cells = line_crossings(surface, cell_normals, starts, directions, max_distance)
    values = np.full(len(fixed_points), np.nan)
    hit = cells >= 0
    if hit.any():
        faces = vtk_to_numpy(surface.GetPolys().GetConnectivityArray()).reshape(-1, 3)
        moving_values = vtk_to_numpy(surface.GetPointData().GetScalars()).astype(np.float64)
        corners = faces[cells[hit]]
        weights = barycentric_weights(crossing[hit], mesh_points(surface)[corners])
        values[hit] = np.sum(weights * moving_values[corners], axis=1)
    return values, distance


def with_arrays(mesh: vtk.vtkPolyData, arrays: dict[str, np.ndarray], scalars: str) -> vtk.vtkPolyData:
    """Copy of a mesh with point arrays added (as float32) and one of them made the active scalars.

    Args:
        mesh: Mesh to copy.
        arrays: Array name to its (N,) values.
        scalars: Name of the array to make the active scalars, which the bullseye projection reads.

    Returns:
        The new mesh.
    """
    copy = vtk.vtkPolyData()
    copy.DeepCopy(mesh)
    data = copy.GetPointData()
    for name, values in arrays.items():
        array = numpy_to_vtk(np.asarray(values, dtype=np.float32), deep=True)
        array.SetName(name)
        if name == scalars:
            data.SetScalars(array)
        else:
            data.AddArray(array)
    return copy


def delta_mesh(
    fixed_dir: Path,
    moving_dir: Path,
    registration: Registration,
    max_distance: float,
    displacement: np.ndarray | None = None,
) -> vtk.vtkPolyData:
    """CGPS1 endocardial mesh with the thickness at both examinations and their difference per vertex.

    Args:
        fixed_dir: Pipeline output folder of the CGPS1 scan.
        moving_dir: Pipeline output folder of the CGPS10 scan.
        registration: Registration of CGPS10 onto CGPS1; its match statistics are filled in.
        max_distance: Largest distance in mm searched along each CGPS1 vertex's line in each direction.
        displacement: (N, 3) deformation moving each CGPS1 vertex to its partner in the rigidly registered CGPS10
            frame; the lines then start there (deformable matching).

    Returns:
        The CGPS1 mesh with the point arrays ``thickness_CGPS1``, ``thickness_CGPS10``, ``match_distance_mm`` (along the
        line), with a displacement also ``deformation_mm`` (its size), and the active scalars ``delta_mm`` (CGPS10 -
        CGPS1); thickness_CGPS10, match_distance_mm and delta_mm are NaN where unmatched.
    """
    fixed = utils.read_vtk_mesh(str(fixed_dir / THICKNESS_MESH))
    moving = transformed_mesh(utils.read_vtk_mesh(str(moving_dir / THICKNESS_MESH)), np.array(registration.matrix))
    fixed_values = vtk_to_numpy(fixed.GetPointData().GetScalars()).astype(np.float64)
    origins = None if displacement is None else mesh_points(fixed) + displacement
    moved_values, distance = transfer_thickness(fixed, moving, max_distance, origins)
    delta = moved_values - fixed_values
    matched = np.isfinite(distance)
    registration.matched_fraction = float(np.isfinite(delta).mean())
    registration.median_match_mm = float(np.median(distance[matched])) if matched.any() else np.nan
    arrays = {
        "thickness_CGPS1": fixed_values,
        "thickness_CGPS10": moved_values,
        "match_distance_mm": distance,
        "delta_mm": delta,
    }
    if displacement is not None:
        arrays["deformation_mm"] = np.linalg.norm(displacement, axis=1)
    return with_arrays(fixed, arrays, "delta_mm")


def write_binary_mesh(mesh: vtk.vtkPolyData, path: Path) -> None:
    """Write a mesh as a binary legacy VTK file, roughly half the size of the ASCII files of the pipeline."""
    writer = vtk.vtkPolyDataWriter()
    writer.SetInputData(mesh)
    writer.SetFileTypeToBinary()
    writer.SetFileVersion(42)
    writer.SetFileName(str(path))
    if not writer.Write():
        raise OSError(f"Mesh not written: {path}")


def is_current(saved: dict, matching: Matching) -> bool:
    """Whether a saved registration's difference mesh was made with these matching settings."""
    same = saved.get("max_distance_mm") == matching.max_distance_mm and saved.get("match_method") == matching.method
    return same and (matching.method != "deformable" or saved.get("stiffness_mm") == matching.stiffness_mm)


def rigid_registration(fixed_dir: Path, moving_dir: Path, saved: dict | None, rigid_path: Path | None) -> Registration:
    """The rigid registration saved for the subject in this run, else in another run (``rigid_path``), else a new ICP.

    Args:
        fixed_dir: Pipeline output folder of the CGPS1 scan.
        moving_dir: Pipeline output folder of the CGPS10 scan.
        saved: The subject's saved registration of this run, if any.
        rigid_path: registration.json of the subject in the normal_line run, reused by the deformable run.

    Returns:
        The rigid registration, without match statistics.
    """
    if saved is None and rigid_path is not None and rigid_path.is_file():
        saved = json.loads(rigid_path.read_text())
    if saved is None:
        return register(fixed_dir, moving_dir)
    return Registration(**{field: saved[field] for field in RIGID_FIELDS})


def subject_deformation(
    work_dir: Path,
    dirs: tuple[Path, Path],
    segmentations: tuple[Path, Path],
    registration: Registration,
    stiffness_mm: float,
    overwrite: bool,
) -> np.ndarray:
    """Deformation of one subject at its CGPS1 endocardial vertices, filling in the registration's quality measures.

    A saved ``DEFORMATION_FILE`` is reused unless ``overwrite`` or it was made with another rigid registration,
    stiffness or mesh. Before a new deformation, both endocardial meshes are checked against their segmentations.

    Args:
        work_dir: Folder for this subject's results.
        dirs: Pipeline output folders of the CGPS1 and the CGPS10 scan.
        segmentations: Heart-chambers segmentations of the CGPS1 and the CGPS10 scan.
        registration: Rigid registration of CGPS10 onto CGPS1.
        stiffness_mm: Gaussian width in mm of the smoothing of the deformation.
        overwrite: Remake a saved deformation.

    Returns:
        (N, 3) displacement of every CGPS1 endocardial vertex.
    """
    path = work_dir / DEFORMATION_FILE
    matrix = np.array(registration.matrix)
    points = mesh_points(utils.read_vtk_mesh(str(dirs[0] / THICKNESS_MESH)))
    displacement = None
    if not overwrite and path.is_file():
        with np.load(path) as saved:
            if (
                saved["displacement"].shape == points.shape
                and float(saved["stiffness_mm"]) == stiffness_mm
                and np.allclose(saved["matrix"], matrix)
            ):
                displacement = saved["displacement"]
                quality = {key: float(saved[key]) for key in DEFORMATION_QC}
    if displacement is None:
        images = [sitk.ReadImage(str(segmentation)) for segmentation in segmentations]
        check_mesh_fits(images[0], points)
        check_mesh_fits(images[1], mesh_points(utils.read_vtk_mesh(str(dirs[1] / THICKNESS_MESH))))
        displacement, quality = deform(images[0], images[1], matrix, points, stiffness_mm)
        np.savez_compressed(path, displacement=displacement, matrix=matrix, stiffness_mm=stiffness_mm, **quality)
    registration.stiffness_mm = stiffness_mm
    for key, value in quality.items():
        setattr(registration, key, value)
    return displacement


def process_subject(
    fixed_dir: Path,
    moving_dir: Path,
    work_dir: Path,
    matching: Matching,
    overwrite: bool,
    segmentations: tuple[Path, Path] | None = None,
    rigid_path: Path | None = None,
) -> dict:
    """Register and compute the difference mesh of one subject, reusing saved results where possible.

    A saved registration is reused unless ``overwrite``; the difference mesh is remade when it is missing or was made
    with other matching settings. The deformable matching reuses the rigid registration of ``rigid_path``.

    Args:
        fixed_dir: Pipeline output folder of the CGPS1 scan.
        moving_dir: Pipeline output folder of the CGPS10 scan.
        work_dir: Folder for this subject's results.
        matching: Matching method and its settings.
        overwrite: Also redo the registration (and the deformation).
        segmentations: Heart-chambers segmentations of the CGPS1 and the CGPS10 scan (deformable matching).
        rigid_path: The subject's registration.json in the normal_line run (deformable matching).

    Returns:
        The registration as a dictionary, without the matrix.

    Raises:
        ValueError: If the deformable matching is asked for without the segmentations.
    """
    mesh_path = work_dir / DELTA_MESH
    registration_path = work_dir / REGISTRATION_FILE
    saved = None if overwrite or not registration_path.is_file() else json.loads(registration_path.read_text())
    if saved is not None and is_current(saved, matching) and mesh_path.is_file():
        registration = Registration(**saved)
    else:
        work_dir.mkdir(parents=True, exist_ok=True)
        registration = rigid_registration(fixed_dir, moving_dir, saved, None if overwrite else rigid_path)
        registration.max_distance_mm = matching.max_distance_mm
        registration.match_method = matching.method
        displacement = None
        if matching.method == "deformable":
            if segmentations is None:
                raise ValueError("The deformable matching needs the segmentations of both scans.")
            dirs = (fixed_dir, moving_dir)
            displacement = subject_deformation(
                work_dir, dirs, segmentations, registration, matching.stiffness_mm, overwrite
            )
        mesh = delta_mesh(fixed_dir, moving_dir, registration, matching.max_distance_mm, displacement)
        write_binary_mesh(mesh, mesh_path)
        registration_path.write_text(json.dumps(asdict(registration), indent=2))
    summary = asdict(registration)
    summary.pop("matrix")
    return summary


def segmentation_file(source: DataSource, patient_id: str) -> Path:
    """A patient's heart-chambers segmentation.

    Raises:
        FileNotFoundError: If there is none.
    """
    path = Path(source.segmentation_path(patient_id))
    if not path.is_file():
        raise FileNotFoundError(f"No segmentation of {patient_id}: {path}")
    return path


def segmentation_sources() -> dict[str, DataSource]:
    """Where each dataset's heart-chambers segmentations are, from ``<dataset>_SEGMENTATION_FOLDER`` and
    ``<dataset>_SEGMENTATION_PATTERN`` (e.g. ``CGPS1_SEGMENTATION_FOLDER``) in the environment or .env.

    Raises:
        SystemExit: If a variable is missing.
    """
    names = {dataset: [f"{dataset}_{variable}" for variable in SEGMENTATION_VARIABLES] for dataset in DATASETS}
    missing = [name for pair in names.values() for name in pair if not os.environ.get(name)]
    if missing:
        raise SystemExit(f"--match deformable needs {', '.join(missing)} in the .env (see .env.example).")
    return {
        dataset: DataSource("", os.environ[folder], segmentation_pattern=os.environ[pattern])
        for dataset, (folder, pattern) in names.items()
    }


def mesh_task(
    cgps1: str,
    cgps10: str,
    folders: dict[str, Path],
    run_folder: Path,
    matching: Matching,
    overwrite: bool,
    sources: dict[str, DataSource] | None = None,
    rigid_folder: Path | None = None,
) -> dict:
    """``process_subject`` for one linked subject, with the ids added to its summary.

    Args:
        cgps1: CGPS1 patient id.
        cgps10: CGPS10 patient id.
        folders: Dataset name to its pipeline run folder.
        run_folder: Run folder of this matching method.
        matching: Matching method and its settings.
        overwrite: Also redo the registration (and the deformation).
        sources: Dataset name to where its segmentations are (deformable matching).
        rigid_folder: Run folder of the normal_line matching, whose rigid registrations are reused.

    Returns:
        The subject's ids and registration summary.
    """
    pair = f"{cgps1}_{cgps10}"
    segmentations = None
    if sources is not None:
        segmentations = (segmentation_file(sources["CGPS1"], cgps1), segmentation_file(sources["CGPS10"], cgps10))
    rigid_path = None if rigid_folder is None else rigid_folder / pair / REGISTRATION_FILE
    summary = process_subject(
        folders["CGPS1"] / cgps1,
        folders["CGPS10"] / cgps10,
        run_folder / pair,
        matching,
        overwrite,
        segmentations,
        rigid_path,
    )
    return {"CGPS1": cgps1, "CGPS10": cgps10, **summary}


def _run_safely(task: Callable[[str, str], dict], cgps1: str, cgps10: str) -> dict:
    """Run a subject task in a worker process, returning the error instead of raising it."""
    try:
        return task(cgps1, cgps10)
    except Exception as error:
        return {"CGPS1": cgps1, "CGPS10": cgps10, "error": f"{type(error).__name__}: {error}"}


def run_subjects(
    task: Callable[[str, str], dict], pairs: list[tuple[str, str]], workers: int, describe: Callable[[dict], str]
) -> list[dict]:
    """Run a task for every subject in parallel processes, printing one line per finished subject.

    Args:
        task: Picklable function (e.g. a ``functools.partial`` of a module-level function) taking the CGPS1 and
            CGPS10 ids and returning a dictionary with ``CGPS1`` and ``CGPS10``.
        pairs: (CGPS1 id, CGPS10 id) of the subjects.
        workers: Number of parallel processes.
        describe: Text printed after a subject's ids for its result.

    Returns:
        The results of the subjects that succeeded; failures are printed.
    """
    print(f"Processing {len(pairs)} subjects with {workers} worker(s).")
    results, failed = [], []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_run_safely, task, cgps1, cgps10) for cgps1, cgps10 in pairs]
        for number, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            label = f"[{number}/{len(pairs)}] {result['CGPS1']} / {result['CGPS10']}"
            if "error" in result:
                failed.append(result)
                print(f"{label} [WARN] skipped: {result['error']}")
            else:
                results.append(result)
                print(f"{label}: {describe(result)}")
    if failed:
        print(f"[WARN] {len(failed)} subjects failed: {', '.join(r['CGPS1'] + '/' + r['CGPS10'] for r in failed)}")
    return results


def available_subjects(links: pd.DataFrame, folders: dict[str, Path]) -> pd.DataFrame:
    """Linked subjects whose pipeline run finished at both examinations."""
    pairs = links[list(DATASETS)].drop_duplicates()
    finished = np.ones(len(pairs), dtype=bool)
    for dataset, folder in folders.items():
        finished &= pairs[dataset].map(lambda patient: (folder / patient / DONE_MARKER).is_file()).to_numpy()
    return pairs[finished].reset_index(drop=True)


def choose_subjects(subjects: pd.DataFrame, n: int, seed: int, ids: list[str] | None) -> pd.DataFrame:
    """The subjects given by CGPS1 id, or ``n`` random ones (the same for the same ``n``, ``seed`` and subjects)."""
    if ids:
        return subjects[subjects["CGPS1"].isin(ids)]
    return subjects.sample(n=min(n, len(subjects)), random_state=seed)


def run_name(match: str) -> str:
    """Run folder name of a matching method; normal_line keeps the original name."""
    return RUN_NAME if match == MATCH_METHOD else f"{RUN_NAME}_{match}"


def match_suffix(match: str) -> str:
    """Suffix of the figure and table names of a matching method, empty for normal_line."""
    return "" if match == MATCH_METHOD else f"_{match}"


def match_run_folder(root: str, match: str) -> Path:
    """Run folder of the difference meshes of a matching method."""
    return Path(run_output_dir(root, run_name(match), AORTA_EXCLUSION_MM))


def add_match_argument(parser: argparse.ArgumentParser) -> None:
    """Add the choice of matching method, which picks the run folder of the difference meshes."""
    parser.add_argument(
        "--match",
        choices=MATCH_METHODS,
        default=MATCH_METHOD,
        help="normal_line: rigid ICP only (default); deformable: rigid ICP, then a deformation of the LV cavity, left "
        "atrium and aorta. Each has its own run folder.",
    )


def add_subject_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the subject choice and parallelism arguments shared by the three mesh delta scripts."""
    parser.add_argument("--n", type=int, default=20, help="Number of random subjects (default 20).")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the random subject choice.")
    parser.add_argument("--subjects", nargs="+", help="CGPS1 ids to use instead of a random choice.")
    parser.add_argument("--all", action="store_true", help="Process every available subject.")
    parser.add_argument("--workers", type=int, default=1, help="Number of subjects processed in parallel.")


def setup_subjects(args: argparse.Namespace) -> tuple[str, dict[str, Path], Path, pd.DataFrame, pd.DataFrame]:
    """Environment, folders and subjects of a run of one of the three mesh delta scripts.

    Args:
        args: Parsed arguments with the options of ``add_subject_arguments``.

    Returns:
        Project root, dataset name to its pipeline run folder, the run folder of the difference meshes, the subjects
        to process (all with ``--all``) and the chosen ones (``--n`` random or ``--subjects``).
    """
    root, _ = load_environment()
    links = read_ids(Path(root) / "df" / LINKS_FILE, list(DATASETS))
    folders = {dataset: Path(run_output_dir(root, dataset, AORTA_EXCLUSION_MM)) for dataset in DATASETS}
    subjects = available_subjects(links, folders)
    print(f"{len(subjects)} of {len(links)} linked subjects have a finished pipeline run at both examinations.")
    chosen = choose_subjects(subjects, args.n, args.seed, args.subjects)
    run_folder = match_run_folder(root, getattr(args, "match", MATCH_METHOD))
    return root, folders, run_folder, subjects if args.all else chosen, chosen


def pair_list(table: pd.DataFrame) -> list[tuple[str, str]]:
    """(CGPS1 id, CGPS10 id) of every row of a subject table."""
    return list(table[list(DATASETS)].itertuples(index=False, name=None))


def describe_registration(result: dict) -> str:
    """One line summary of a subject's registration, with the deformation's quality when there is one."""
    text = (
        f"start {result['start']}, rotation {result['rotation_deg']:.1f} deg, wall distance "
        f"{result['mean_distance_mm']:.2f} mm, matched {100 * result['matched_fraction']:.0f}%"
    )
    if np.isfinite(result.get("cavity_dice_deformable", np.nan)):
        text += (
            f", LV cavity Dice {result['cavity_dice_rigid']:.3f} to {result['cavity_dice_deformable']:.3f}, "
            f"deformation P95 {result['deformation_p95_mm']:.1f} mm, min Jacobian {result['min_jacobian']:.2f}"
        )
    return text


def parse_args() -> argparse.Namespace:
    """Command line arguments."""
    parser = argparse.ArgumentParser(description="Per-subject CGPS10 - CGPS1 wall thickness difference meshes.")
    add_subject_arguments(parser)
    add_match_argument(parser)
    parser.add_argument(
        "--stiffness-mm",
        type=float,
        default=STIFFNESS_MM,
        help="Gaussian width in mm of the smoothing of the deformation (--match deformable); larger is stiffer.",
    )
    parser.add_argument(
        "--max-distance-mm",
        type=float,
        default=MAX_DISTANCE_MM,
        help="Largest distance searched along each CGPS1 vertex's line, in each direction.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Also redo the registration of saved subjects.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    root, folders, run_folder, to_process, _ = setup_subjects(args)
    deformable = args.match == "deformable"
    task = partial(
        mesh_task,
        folders=folders,
        run_folder=run_folder,
        matching=Matching(args.match, args.max_distance_mm, args.stiffness_mm),
        overwrite=args.overwrite,
        sources=segmentation_sources() if deformable else None,
        rigid_folder=match_run_folder(root, MATCH_METHOD) if deformable else None,
    )
    rows = run_subjects(task, pair_list(to_process), args.workers, describe_registration)
    if not rows:
        raise SystemExit("No subject could be processed.")

    qc_path = run_folder / QC_FILE
    qc = pd.DataFrame(rows)
    if qc_path.is_file():
        old = read_ids(qc_path, list(DATASETS))
        qc = pd.concat([old, qc]).drop_duplicates(list(DATASETS), keep="last")
    qc.to_csv(qc_path, index=False)
    print(f"Difference meshes saved in: {run_folder}")
    print(f"Registration QC saved to: {qc_path}")
