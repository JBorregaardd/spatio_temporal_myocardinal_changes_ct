#################################################################################################################################################
# This script exports a subject's CGPS1 and CGPS10 surfaces on top of each other, the CGPS10 ones moved by the ICP registration of
# mesh_delta.py (and with --match deformable also by its deformation), so the alignment and the change of the wall can be looked at
# in 3D Slicer (e.g. where the basal septum ends).
# For each chosen subject it writes to <PROJECT_ROOT>/output/CGPS1_CGPS10_mesh_delta_0mm/<CGPS1 id>_<CGPS10 id>/slicer/:
#   CGPS1_myocardium.vtk and CGPS10_myocardium_registered.vtk: the whole myocardium surfaces (the ones ICP aligned),
#   CGPS1_endocardium_thickness.vtk and CGPS10_endocardium_thickness_registered.vtk: the endocardium with the wall thickness
#     (scalars "Distance", in mm) of each examination,
#   CGPS10_to_CGPS1.tfm: the ICP registration as an ITK transform, to put the CGPS10 CT (or anything else of CGPS10) in place,
#   load_in_slicer.py: loads all of it (and the subject's delta_mesh.vtk) with colours: CGPS1 blue, CGPS10 red.
# With --match deformable it writes to the subject's folder in <PROJECT_ROOT>/output/CGPS1_CGPS10_mesh_delta_deformable_0mm/ and adds
#   CGPS10_myocardium_deformed.vtk and CGPS10_endocardium_thickness_deformed.vtk: the CGPS10 surfaces after the ICP and the
#     deformation, i.e. moved onto the CGPS1 places mesh_delta.py matched them with (shown in orange),
#   CGPS10_deformation.h5: the deformation as an ITK displacement field, under which the loader puts CGPS10_to_CGPS1, so a CGPS10
#     CT is deformed too. It exists only in the box around the CGPS1 LV it was computed in; outside it only the ICP moves the CT.
# mesh_delta.py saves the deformation only at the CGPS1 endocardial vertices, so it is computed again (about 5 s per subject) from
# the saved rigid registration and stiffness and the heart-chambers segmentations (CGPS1_/CGPS10_SEGMENTATION_FOLDER and
# _PATTERN in .env); the printed difference to the saved displacement should be about 0 mm.
# All files are in the physical (LPS) space of the CGPS1 scan, so they line up with the CGPS1 CT without a transform.
# In Slicer: View > Python Console, then  p = r"<folder>/load_in_slicer.py"; exec(open(p).read(), {"__file__": p})
# The CT paths can be set at the top of load_in_slicer.py first. The slice views show where the surfaces cut the slice.
# It needs the registrations of mesh_delta.py (registration.json) and both datasets' pipeline folders.
# e.g. uv run repeated_measures/bullseye/slicer_overlay.py --subjects <CGPS1 id> <CGPS1 id>
#      uv run repeated_measures/bullseye/slicer_overlay.py --match deformable --subjects <CGPS1 id>
#################################################################################################################################################

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mesh_delta import (  # noqa: E402
    DEFORMATION_FILE,
    DELTA_MESH,
    REGISTRATION_FILE,
    REGISTRATION_MESH,
    STIFFNESS_MM,
    THICKNESS_MESH,
    Grid,
    add_match_argument,
    add_subject_arguments,
    deformation_field,
    mesh_points,
    pair_list,
    run_subjects,
    segmentation_file,
    segmentation_sources,
    setup_subjects,
    transformed_mesh,
)
from utils import utils  # noqa: E402

SLICER_FOLDER = "slicer"
TRANSFORM_FILE = "CGPS10_to_CGPS1.tfm"
DEFORMATION_TRANSFORM_FILE = "CGPS10_deformation.h5"
LOADER_FILE = "load_in_slicer.py"
SURFACES = {
    "CGPS1_myocardium.vtk": ("CGPS1", REGISTRATION_MESH),
    "CGPS10_myocardium_registered.vtk": ("CGPS10", REGISTRATION_MESH),
    "CGPS1_endocardium_thickness.vtk": ("CGPS1", THICKNESS_MESH),
    "CGPS10_endocardium_thickness_registered.vtk": ("CGPS10", THICKNESS_MESH),
}
DEFORMED_SURFACES = {
    "CGPS10_myocardium_deformed.vtk": REGISTRATION_MESH,
    "CGPS10_endocardium_thickness_deformed.vtk": THICKNESS_MESH,
}
INVERSE_ITERATIONS = 50
INVERSE_TOLERANCE_MM = 0.01
LOADER = """# Loads one subject's CGPS1 surfaces (blue) and registered CGPS10 surfaces into 3D Slicer, made by
# repeated_measures/bullseye/slicer_overlay.py. In Slicer: View > Python Console, then
#   p = r"<this folder>/load_in_slicer.py"; exec(open(p).read(), {{"__file__": p}})
# The myocardium surfaces are shown, also as outlines in the slice views: CGPS10 after the ICP in red or, when the folder
# has the surfaces of the deformable matching, CGPS10 after the ICP and the deformation in orange (the red ICP-only one
# is then loaded hidden). The endocardium coloured by wall thickness (0-15 mm) of each examination and the thickness
# change (delta_mesh.vtk, -3 to 3 mm) are loaded hidden: switch them on with the eye icon in the Data or Models module.
# All surfaces are in the CGPS1 scan's space: a CGPS1 CT lines up as it is, a CGPS10 CT is put under the transform
# CGPS10_to_CGPS1, which sits under the CGPS10 deformation when there is one (drag CGPS10_to_CGPS1 out from under it in
# the Data module to see the CT after the ICP only). Set the CT paths below to load them too.
import os

import slicer

CGPS1_CT = r""
CGPS10_CT = r""
FOLDER = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else r"{folder}"
SUBJECT = "{subject}"
DEFORMED = os.path.isfile(os.path.join(FOLDER, "CGPS10_myocardium_deformed.vtk"))


def colour_table(*names):
    for name in names:
        node = slicer.mrmlScene.GetNodeByID(f"vtkMRMLColorTableNodeFile{{name}}.txt")
        if node is not None:
            return node.GetID()
    return None


def load(path, name, visible):
    node = slicer.util.loadModel(path)
    node.SetName(f"{{SUBJECT}} {{name}}")
    display = node.GetDisplayNode()
    display.SetVisibility(visible)
    return display


for file, name, colour, visible in [
    ("CGPS1_myocardium.vtk", "CGPS1 myocardium", (0.15, 0.4, 1.0), True),
    ("CGPS10_myocardium_registered.vtk", "CGPS10 myocardium (ICP)", (1.0, 0.25, 0.15), not DEFORMED),
    ("CGPS10_myocardium_deformed.vtk", "CGPS10 myocardium (deformed)", (1.0, 0.6, 0.0), True),
]:
    path = os.path.join(FOLDER, file)
    if not os.path.isfile(path):
        continue
    display = load(path, name, visible)
    display.SetScalarVisibility(False)
    display.SetColor(*colour)
    display.SetOpacity(0.45)
    display.SetVisibility2D(True)
    display.SetSliceIntersectionThickness(2)

for file, name, scalars, value_range, tables in [
    ("CGPS1_endocardium_thickness.vtk", "CGPS1 thickness", "Distance", (0, 15), ("Viridis", "Rainbow")),
    ("CGPS10_endocardium_thickness_registered.vtk", "CGPS10 thickness (ICP)", "Distance", (0, 15), ("Viridis", "Rainbow")),
    ("CGPS10_endocardium_thickness_deformed.vtk", "CGPS10 thickness (deformed)", "Distance", (0, 15),
     ("Viridis", "Rainbow")),
    (os.path.join(os.pardir, "delta_mesh.vtk"), "change CGPS10 - CGPS1 (mm)", "delta_mm", (-3, 3),
     ("DivergingBlueRed", "ColdToHotRainbow")),
]:
    path = os.path.normpath(os.path.join(FOLDER, file))
    if not os.path.isfile(path):
        if "deformed" not in file:
            print(f"Not found, skipped: {{path}}")
        continue
    display = load(path, name, False)
    display.SetActiveScalarName(scalars)
    display.SetScalarVisibility(True)
    display.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseManualScalarRange)
    display.SetScalarRange(*value_range)
    table = colour_table(*tables)
    if table is not None:
        display.SetAndObserveColorNodeID(table)

transform = slicer.util.loadTransform(os.path.join(FOLDER, "{transform}"))
transform.SetName(f"{{SUBJECT}} CGPS10_to_CGPS1")
deformation_path = os.path.join(FOLDER, "{deformation}")
if os.path.isfile(deformation_path):
    deformation = slicer.util.loadTransform(deformation_path)
    deformation.SetName(f"{{SUBJECT}} CGPS10 deformation")
    transform.SetAndObserveTransformNodeID(deformation.GetID())
if CGPS1_CT:
    slicer.util.loadVolume(CGPS1_CT)
if CGPS10_CT:
    slicer.util.loadVolume(CGPS10_CT).SetAndObserveTransformNodeID(transform.GetID())
print(f"Loaded {{SUBJECT}}: CGPS1 blue, CGPS10 " + ("after ICP and deformation orange." if DEFORMED else "after ICP red."))
"""


def saved_registration(work_dir: Path) -> dict:
    """The subject's registration.json of mesh_delta.py, with the 4x4 ICP ``matrix`` taking CGPS10 physical points to
    CGPS1 physical points.

    Raises:
        FileNotFoundError: If the subject has not been registered.
    """
    path = work_dir / REGISTRATION_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} (run mesh_delta.py first)")
    return json.loads(path.read_text())


def moved_mesh(mesh: vtk.vtkPolyData, matrix: np.ndarray) -> vtk.vtkPolyData:
    """Copy of a mesh moved by a rigid 4x4 matrix, with its ``Normals`` (if any) rotated along so the shading is right."""
    moved = transformed_mesh(mesh, matrix)
    normals = moved.GetPointData().GetArray("Normals")
    if normals is not None:
        rotated = numpy_to_vtk(vtk_to_numpy(normals).astype(np.float64) @ matrix[:3, :3].T, deep=True)
        rotated.SetName("Normals")
        moved.GetPointData().SetNormals(rotated)
    return moved


def deformed_mesh(mesh: vtk.vtkPolyData, points: np.ndarray) -> vtk.vtkPolyData:
    """Copy of a mesh with new vertex positions; its normals, if it has any, are computed again from the new shape."""
    deformed = vtk.vtkPolyData()
    deformed.DeepCopy(mesh)
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(np.ascontiguousarray(points, dtype=np.float64), deep=True))
    deformed.SetPoints(vtk_points)
    if deformed.GetPointData().GetNormals() is None:
        return deformed
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(deformed)
    normals.SplittingOff()
    normals.ComputeCellNormalsOff()
    normals.Update()
    return normals.GetOutput()


def undeformed_points(
    grid: Grid,
    field: np.ndarray,
    points: np.ndarray,
    iterations: int = INVERSE_ITERATIONS,
    tolerance: float = INVERSE_TOLERANCE_MM,
) -> tuple[np.ndarray, float]:
    """The points x that a displacement field moves onto the given points, x + field(x) = points.

    The field takes CGPS1 points to their partners in the rigidly registered CGPS10 frame, so this puts rigidly
    registered CGPS10 points on their CGPS1 partners. It is solved by the fixed-point iteration x = points - field(x),
    which converges for a smooth field (gradient below 1).

    Args:
        grid: Grid of the field.
        field: (3, z, y, x) displacement in mm along the grid's z, y and x axes.
        points: (N, 3) physical points.
        iterations: Largest number of iterations.
        tolerance: Largest remaining error in mm at which the iteration stops.

    Returns:
        (N, 3) points and the largest remaining error |x + field(x) - points| in mm.
    """
    found = np.array(points, dtype=np.float64)
    for _ in range(iterations):
        error = found + grid.displacement_at(field, found) - points
        found -= error
        if np.abs(error).max() < tolerance:
            break
    error = np.linalg.norm(found + grid.displacement_at(field, found) - points, axis=1)
    return found, float(error.max())


def slicer_transform(matrix: np.ndarray) -> sitk.AffineTransform:
    """ITK transform for Slicer that puts CGPS10 data in CGPS1 space.

    ITK (and so Slicer, when it reads the file) stores the resampling direction, from the CGPS1 space to the CGPS10 space,
    which is the inverse of the ICP matrix.

    Args:
        matrix: 4x4 matrix taking CGPS10 physical points to CGPS1 physical points.

    Returns:
        The transform taking CGPS1 physical points to CGPS10 physical points.
    """
    inverse = np.linalg.inv(matrix)
    transform = sitk.AffineTransform(3)
    transform.SetMatrix(inverse[:3, :3].ravel().tolist())
    transform.SetTranslation(inverse[:3, 3].tolist())
    return transform


def displacement_transform(grid: Grid, field: np.ndarray) -> sitk.DisplacementFieldTransform:
    """ITK displacement field transform of a deformation, for Slicer.

    As ``slicer_transform`` it is the resampling direction: it takes a CGPS1 physical point to its partner in the
    rigidly registered CGPS10 frame, so Slicer moves data under it from that frame onto CGPS1. Outside the grid ITK takes
    the displacement as zero.

    Args:
        grid: Grid of the field.
        field: (3, z, y, x) displacement in mm along the grid's z, y and x axes.

    Returns:
        The transform.
    """
    vectors = np.moveaxis(field[::-1], 0, -1) @ grid.direction.T
    image = sitk.GetImageFromArray(np.ascontiguousarray(vectors, dtype=np.float64), isVector=True)
    image.SetOrigin(grid.origin.tolist())
    image.SetSpacing([grid.spacing] * 3)
    image.SetDirection(grid.direction.flatten().tolist())
    return sitk.DisplacementFieldTransform(image)


def write_slicer_mesh(mesh: vtk.vtkPolyData, path: Path) -> None:
    """Write a mesh as a binary legacy VTK file marked as LPS, the coordinate system Slicer then reads it in."""
    writer = vtk.vtkPolyDataWriter()
    writer.SetInputData(mesh)
    writer.SetHeader("CGPS1 physical space SPACE=LPS")
    writer.SetFileTypeToBinary()
    writer.SetFileVersion(42)
    writer.SetFileName(str(path))
    if not writer.Write():
        raise OSError(f"Mesh not written: {path}")


def export_deformation(
    dirs: tuple[Path, Path], work_dir: Path, folder: Path, registration: dict, segmentations: tuple[Path, Path]
) -> dict[str, float]:
    """Write the CGPS10 surfaces after the ICP and the deformation, and the deformation as an ITK transform.

    The deformation is computed again with the subject's saved rigid registration and stiffness and compared with the
    displacement mesh_delta.py saved at the CGPS1 endocardial vertices.

    Args:
        dirs: Pipeline output folders of the CGPS1 and the CGPS10 scan.
        work_dir: The subject's folder of mesh_delta.py --match deformable.
        folder: Folder to write to.
        registration: The subject's saved registration.
        segmentations: Heart-chambers segmentations of the CGPS1 and the CGPS10 scan.

    Returns:
        ``saved_difference_mm``, the largest distance between the new and the saved displacement (NaN without a saved
        one), and ``inverse_error_mm``, the largest error of ``undeformed_points`` over the surfaces.
    """
    matrix = np.array(registration["matrix"])
    stiffness = registration.get("stiffness_mm")
    stiffness = STIFFNESS_MM if stiffness is None or not np.isfinite(stiffness) else float(stiffness)
    images = [sitk.ReadImage(str(segmentation)) for segmentation in segmentations]
    grid, field, _ = deformation_field(images[0], images[1], matrix, stiffness)
    result = {"saved_difference_mm": np.nan, "inverse_error_mm": 0.0}
    saved_path = work_dir / DEFORMATION_FILE
    if saved_path.is_file():
        points = mesh_points(utils.read_vtk_mesh(str(dirs[0] / THICKNESS_MESH)))
        with np.load(saved_path) as saved:
            if saved["displacement"].shape == points.shape:
                difference = grid.displacement_at(field, points) - saved["displacement"]
                result["saved_difference_mm"] = float(np.linalg.norm(difference, axis=1).max())
    for name, source in DEFORMED_SURFACES.items():
        mesh = transformed_mesh(utils.read_vtk_mesh(str(dirs[1] / source)), matrix)
        points, error = undeformed_points(grid, field, mesh_points(mesh))
        write_slicer_mesh(deformed_mesh(mesh, points), folder / name)
        result["inverse_error_mm"] = max(result["inverse_error_mm"], error)
    sitk.WriteTransform(displacement_transform(grid, field), str(folder / DEFORMATION_TRANSFORM_FILE))
    return result


def export_subject(
    fixed_dir: Path, moving_dir: Path, work_dir: Path, segmentations: tuple[Path, Path] | None = None
) -> dict:
    """Write one subject's surfaces, transforms and Slicer loader to ``work_dir/slicer``.

    Args:
        fixed_dir: Pipeline output folder of the CGPS1 scan.
        moving_dir: Pipeline output folder of the CGPS10 scan.
        work_dir: The subject's folder of mesh_delta.py, with ``registration.json``.
        segmentations: Heart-chambers segmentations of the CGPS1 and the CGPS10 scan, to also write the deformed
            surfaces and the deformation (``--match deformable``).

    Returns:
        ``folder``, the folder written to, and with segmentations the checks of ``export_deformation``.
    """
    registration = saved_registration(work_dir)
    matrix = np.array(registration["matrix"])
    folder = work_dir / SLICER_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    for name, (dataset, source) in SURFACES.items():
        mesh = utils.read_vtk_mesh(str((fixed_dir if dataset == "CGPS1" else moving_dir) / source))
        write_slicer_mesh(mesh if dataset == "CGPS1" else moved_mesh(mesh, matrix), folder / name)
    sitk.WriteTransform(slicer_transform(matrix), str(folder / TRANSFORM_FILE))
    result = {"folder": str(folder)}
    if segmentations is not None:
        result |= export_deformation((fixed_dir, moving_dir), work_dir, folder, registration, segmentations)
    loader = LOADER.format(
        folder=folder.resolve(), subject=work_dir.name, transform=TRANSFORM_FILE, deformation=DEFORMATION_TRANSFORM_FILE
    )
    (folder / LOADER_FILE).write_text(loader)
    if not (work_dir / DELTA_MESH).is_file():
        print(f"[WARN] {work_dir.name}: no {DELTA_MESH}; the loader skips the change.")
    return result


def export_task(
    cgps1: str, cgps10: str, folders: dict[str, Path], run_folder: Path, sources: dict | None = None
) -> dict:
    """``export_subject`` for one linked subject.

    Args:
        cgps1: CGPS1 patient id.
        cgps10: CGPS10 patient id.
        folders: Dataset name to its pipeline run folder.
        run_folder: Run folder of mesh_delta.py.
        sources: Dataset name to where its segmentations are, to also export the deformation.

    Returns:
        The ids and the result of ``export_subject``.
    """
    work_dir = run_folder / f"{cgps1}_{cgps10}"
    segmentations = None
    if sources is not None:
        segmentations = (segmentation_file(sources["CGPS1"], cgps1), segmentation_file(sources["CGPS10"], cgps10))
    result = export_subject(folders["CGPS1"] / cgps1, folders["CGPS10"] / cgps10, work_dir, segmentations)
    return {"CGPS1": cgps1, "CGPS10": cgps10, **result}


def describe_export(result: dict) -> str:
    """One line summary of a subject's export, with the checks of the deformation when there is one."""
    text = result["folder"]
    if "inverse_error_mm" in result:
        text += (
            f" (deformation remade, at most {result['saved_difference_mm']:.3f} mm from the saved one; surfaces "
            f"deformed to within {result['inverse_error_mm']:.3f} mm)"
        )
    return text


def parse_args() -> argparse.Namespace:
    """Command line arguments."""
    parser = argparse.ArgumentParser(description="CGPS1 and registered (and deformed) CGPS10 surfaces for 3D Slicer.")
    add_subject_arguments(parser)
    add_match_argument(parser)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    _, folders, run_folder, to_process, _ = setup_subjects(args)
    sources = segmentation_sources() if args.match == "deformable" else None
    task = partial(export_task, folders=folders, run_folder=run_folder, sources=sources)
    results = run_subjects(task, pair_list(to_process), args.workers, describe_export)
    if results:
        loader = Path(results[0]["folder"]) / LOADER_FILE
        print(f'In Slicer\'s Python console: p = r"{loader}"; exec(open(p).read(), {{"__file__": p}})')
