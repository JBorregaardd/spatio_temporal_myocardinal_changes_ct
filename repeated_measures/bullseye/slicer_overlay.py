#################################################################################################################################################
# This script exports a subject's CGPS1 and CGPS10 surfaces on top of each other, the CGPS10 ones moved by the ICP registration of
# mesh_delta.py, so the alignment and the change of the wall can be looked at in 3D Slicer (e.g. where the basal septum ends).
# For each chosen subject it writes to <PROJECT_ROOT>/output/CGPS1_CGPS10_mesh_delta_0mm/<CGPS1 id>_<CGPS10 id>/slicer/:
#   CGPS1_myocardium.vtk and CGPS10_myocardium_registered.vtk: the whole myocardium surfaces (the ones ICP aligned),
#   CGPS1_endocardium_thickness.vtk and CGPS10_endocardium_thickness_registered.vtk: the endocardium with the wall thickness
#     (scalars "Distance", in mm) of each examination,
#   CGPS10_to_CGPS1.tfm: the ICP registration as an ITK transform, to put the CGPS10 CT (or anything else of CGPS10) in place,
#   load_in_slicer.py: loads all of it (and the subject's delta_mesh.vtk) with colours: CGPS1 blue, CGPS10 red.
# All files are in the physical (LPS) space of the CGPS1 scan, so they line up with the CGPS1 CT without a transform.
# In Slicer: View > Python Console, then  p = r"<folder>/load_in_slicer.py"; exec(open(p).read(), {"__file__": p})
# The CT paths can be set at the top of load_in_slicer.py first. The slice views show where the surfaces cut the slice.
# It needs the registrations of mesh_delta.py (registration.json) and both datasets' pipeline folders.
# e.g. uv run repeated_measures/bullseye/slicer_overlay.py --subjects <CGPS1 id> <CGPS1 id>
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
    DELTA_MESH,
    REGISTRATION_FILE,
    REGISTRATION_MESH,
    THICKNESS_MESH,
    add_subject_arguments,
    pair_list,
    run_subjects,
    setup_subjects,
    transformed_mesh,
)
from utils import utils  # noqa: E402

SLICER_FOLDER = "slicer"
TRANSFORM_FILE = "CGPS10_to_CGPS1.tfm"
LOADER_FILE = "load_in_slicer.py"
SURFACES = {
    "CGPS1_myocardium.vtk": ("CGPS1", REGISTRATION_MESH),
    "CGPS10_myocardium_registered.vtk": ("CGPS10", REGISTRATION_MESH),
    "CGPS1_endocardium_thickness.vtk": ("CGPS1", THICKNESS_MESH),
    "CGPS10_endocardium_thickness_registered.vtk": ("CGPS10", THICKNESS_MESH),
}
LOADER = """# Loads one subject's CGPS1 surfaces (blue) and ICP-registered CGPS10 surfaces (red) into 3D Slicer, made by
# repeated_measures/bullseye/slicer_overlay.py. In Slicer: View > Python Console, then
#   p = r"<this folder>/load_in_slicer.py"; exec(open(p).read(), {{"__file__": p}})
# The myocardium surfaces are shown, also as outlines in the slice views. The endocardium coloured by wall thickness
# (0-15 mm) of each examination and the thickness change (delta_mesh.vtk, -3 to 3 mm) are loaded hidden: switch them on
# with the eye icon in the Data or Models module. All surfaces are in the CGPS1 scan's space: a CGPS1 CT lines up as it
# is, a CGPS10 CT is put under the transform CGPS10_to_CGPS1. Set the CT paths below to load them too.
import os

import slicer

CGPS1_CT = r""
CGPS10_CT = r""
FOLDER = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else r"{folder}"
SUBJECT = "{subject}"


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


for file, name, colour in [
    ("CGPS1_myocardium.vtk", "CGPS1 myocardium", (0.15, 0.4, 1.0)),
    ("CGPS10_myocardium_registered.vtk", "CGPS10 myocardium (ICP)", (1.0, 0.25, 0.15)),
]:
    display = load(os.path.join(FOLDER, file), name, True)
    display.SetScalarVisibility(False)
    display.SetColor(*colour)
    display.SetOpacity(0.45)
    display.SetVisibility2D(True)
    display.SetSliceIntersectionThickness(2)

for file, name, scalars, value_range, tables in [
    ("CGPS1_endocardium_thickness.vtk", "CGPS1 thickness", "Distance", (0, 15), ("Viridis", "Rainbow")),
    ("CGPS10_endocardium_thickness_registered.vtk", "CGPS10 thickness (ICP)", "Distance", (0, 15), ("Viridis", "Rainbow")),
    (os.path.join(os.pardir, "delta_mesh.vtk"), "change CGPS10 - CGPS1 (mm)", "delta_mm", (-3, 3),
     ("DivergingBlueRed", "ColdToHotRainbow")),
]:
    path = os.path.normpath(os.path.join(FOLDER, file))
    if not os.path.isfile(path):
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
if CGPS1_CT:
    slicer.util.loadVolume(CGPS1_CT)
if CGPS10_CT:
    slicer.util.loadVolume(CGPS10_CT).SetAndObserveTransformNodeID(transform.GetID())
print(f"Loaded {{SUBJECT}}: CGPS1 blue, CGPS10 after ICP red.")
"""


def registration_matrix(work_dir: Path) -> np.ndarray:
    """4x4 ICP matrix taking CGPS10 physical points to CGPS1 physical points, from mesh_delta.py's registration.json.

    Raises:
        FileNotFoundError: If the subject has not been registered.
    """
    path = work_dir / REGISTRATION_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} (run mesh_delta.py first)")
    return np.array(json.loads(path.read_text())["matrix"])


def moved_mesh(mesh: vtk.vtkPolyData, matrix: np.ndarray) -> vtk.vtkPolyData:
    """Copy of a mesh moved by a rigid 4x4 matrix, with its ``Normals`` (if any) rotated along so the shading is right."""
    moved = transformed_mesh(mesh, matrix)
    normals = moved.GetPointData().GetArray("Normals")
    if normals is not None:
        rotated = numpy_to_vtk(vtk_to_numpy(normals).astype(np.float64) @ matrix[:3, :3].T, deep=True)
        rotated.SetName("Normals")
        moved.GetPointData().SetNormals(rotated)
    return moved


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


def export_subject(fixed_dir: Path, moving_dir: Path, work_dir: Path) -> Path:
    """Write one subject's surfaces, transform and Slicer loader to ``work_dir/slicer``.

    Args:
        fixed_dir: Pipeline output folder of the CGPS1 scan.
        moving_dir: Pipeline output folder of the CGPS10 scan.
        work_dir: The subject's folder of mesh_delta.py, with ``registration.json``.

    Returns:
        The folder written to.
    """
    matrix = registration_matrix(work_dir)
    folder = work_dir / SLICER_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    for name, (dataset, source) in SURFACES.items():
        mesh = utils.read_vtk_mesh(str((fixed_dir if dataset == "CGPS1" else moving_dir) / source))
        write_slicer_mesh(mesh if dataset == "CGPS1" else moved_mesh(mesh, matrix), folder / name)
    sitk.WriteTransform(slicer_transform(matrix), str(folder / TRANSFORM_FILE))
    loader = LOADER.format(folder=folder.resolve(), subject=work_dir.name, transform=TRANSFORM_FILE)
    (folder / LOADER_FILE).write_text(loader)
    if not (work_dir / DELTA_MESH).is_file():
        print(f"[WARN] {work_dir.name}: no {DELTA_MESH}; the loader skips the change.")
    return folder


def export_task(cgps1: str, cgps10: str, folders: dict[str, Path], run_folder: Path) -> dict:
    """``export_subject`` for one linked subject."""
    work_dir = run_folder / f"{cgps1}_{cgps10}"
    folder = export_subject(folders["CGPS1"] / cgps1, folders["CGPS10"] / cgps10, work_dir)
    return {"CGPS1": cgps1, "CGPS10": cgps10, "folder": str(folder)}


def parse_args() -> argparse.Namespace:
    """Command line arguments."""
    parser = argparse.ArgumentParser(description="CGPS1 and ICP-registered CGPS10 surfaces for 3D Slicer.")
    add_subject_arguments(parser)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    _, folders, run_folder, to_process, _ = setup_subjects(args)
    task = partial(export_task, folders=folders, run_folder=run_folder)
    results = run_subjects(task, pair_list(to_process), args.workers, lambda result: result["folder"])
    if results:
        loader = Path(results[0]["folder"]) / LOADER_FILE
        print(f'In Slicer\'s Python console: p = r"{loader}"; exec(open(p).read(), {{"__file__": p}})')
