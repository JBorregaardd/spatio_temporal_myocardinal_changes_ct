"""Add phases of multiphase CFA-2 scans to the blinded valve dataset, for labelling and training.

The classifier was trained on CGPS10 best phases, where valve state and cardiac phase almost always go together, and
it fails on the CFA-2 phases around ED and ES. This script adds those phases to the training data: it draws ``--n``
CFA-2 patients (with a volume curve from ``cfa/volume_curves.py`` and segmentations of all chosen phases, and not in
the evaluation run ``--exclude-run`` or already in the key) and takes per patient the grid phases at ED, ED+5, ED+10,
ES-5, ES, ES+5, ES+10 and ED-10 (ED and ES are the largest and smallest LV volume; duplicates count once).

The scans get new blinded ids after the highest id in ``blinded_key.csv`` (in random order, so the id says nothing
about patient or phase), are symlinked to ``<VALVE_DATA_DIR>/blinded/images`` and ``blinded/segmentations``, and get
their valve planes and labelling images in the planes folder (``VALVE_PLANES_DIR``). The key gets one row per scan
with the CFA-2 patient id and the phase as ``CFA_<pct>``. The new ids are written to
``results/cfa_labelling/cfa_to_label.txt`` for ``label_valves.py --only``.

Example:
    uv run side_project/valve_planes/add_cfa_scans.py --n 30 --dry-run
    uv run side_project/valve_planes/add_cfa_scans.py --n 30 --workers 8
    uv run side_project/valve_planes/label_valves.py <planes folder> --only side_project/valve_planes/results/cfa_labelling/cfa_to_label.txt
"""
from __future__ import annotations

import csv
import os
import random
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from dotenv import load_dotenv

from blind_phase_dataset import KEY_COLUMNS, assign_scan_ids
from make_phase_dataset import place_scan
from valve import REPO_ROOT, console, load_paths
from valve_cycle import read_classifications
from valve_planes import resolve_segmentation

PHASE_PREFIX = "CFA_"
ED_OFFSETS = (0, 5, 10, -10)
ES_OFFSETS = (-5, 0, 5, 10)
LABELLING_FOLDER = "cfa_labelling"
IDS_FILE = "cfa_to_label.txt"

app = typer.Typer(help=__doc__.splitlines()[0], add_completion=False)


def select_phases(curve: pd.DataFrame) -> list[float]:
    """Grid phases around ED and ES of one patient's LV volume curve.

    Args:
        curve: The patient's grid rows of ``volume_curves.csv`` with ``phase_pct`` and ``lv_volume_ml``.

    Returns:
        The sorted phases at ED, ED+5, ED+10, ED-10, ES-5, ES, ES+5 and ES+10 that exist in the curve.
    """
    curve = curve.dropna(subset=["lv_volume_ml"])
    if curve.empty:
        return []
    ed = curve.loc[curve["lv_volume_ml"].idxmax(), "phase_pct"]
    es = curve.loc[curve["lv_volume_ml"].idxmin(), "phase_pct"]
    wanted = {(ed + offset) % 100 for offset in ED_OFFSETS} | {(es + offset) % 100 for offset in ES_OFFSETS}
    return sorted(phase for phase in wanted if phase in set(curve["phase_pct"]))


def cfa_phase(phase: float) -> str:
    """Phase label of a CFA-2 grid phase in the key, e.g. ``CFA_35``."""
    return f"{PHASE_PREFIX}{phase:02.0f}"


def choose_scans(
    curves: pd.DataFrame,
    excluded: set[str],
    n: int,
    seed: int,
    image_path: Callable[[str], str],
    segmentation_path: Callable[[str], str],
) -> list[dict[str, str]]:
    """Draw patients and list the CFA-2 scans of their chosen phases.

    Args:
        curves: ``volume_curves.csv``.
        excluded: Patient ids not to draw.
        n: Number of patients.
        seed: Seed of the draw.
        image_path: Function from scan id (``CFA-2_<id>_<phase>``) to the CT path.
        segmentation_path: Function from scan id to the segmentation path.

    Returns:
        One row per scan with ``patient_id``, ``phase`` (``CFA_<pct>``), ``image`` and ``segmentation``; patients
        with a missing CT or segmentation of a chosen phase are skipped.
    """
    grid = curves[curves["series"] == "grid"]
    patients = sorted(set(grid["patient_id"]) - excluded)
    random.Random(seed).shuffle(patients)
    rows: list[dict[str, str]] = []
    chosen = 0
    for patient_id in patients:
        if chosen == n:
            break
        scans = []
        for phase in select_phases(grid[grid["patient_id"] == patient_id]):
            scan_id = f"{patient_id}_{phase:02.0f}"
            image, segmentation = image_path(scan_id), segmentation_path(scan_id)
            if not (os.path.isfile(image) and os.path.isfile(segmentation)):
                scans = []
                break
            scans.append(
                {"patient_id": patient_id, "phase": cfa_phase(phase), "image": image, "segmentation": segmentation}
            )
        if scans:
            rows.extend(scans)
            chosen += 1
    return rows


def make_planes(scan_id: str, image: str, segmentation: str, planes_folder: str) -> Optional[str]:
    """Locate the valve planes of one blinded scan and save its labelling images; ``None`` or the error message."""
    from valve_planes import process_scan

    if os.path.isfile(os.path.join(planes_folder, f"{scan_id}_valves.json")):
        return None
    try:
        process_scan(scan_id, image, segmentation, planes_folder)
        return None
    except Exception as error:
        return f"{type(error).__name__}: {error}"


def read_key(path: Path) -> list[dict[str, str]]:
    """Rows of ``blinded_key.csv``; empty if it does not exist."""
    if not path.is_file():
        return []
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


@app.command()
def main(
    n: int = typer.Option(30, help="Number of CFA-2 patients to add."),
    seed: int = typer.Option(0, help="Seed of the patient draw and of the blinded ids."),
    curves: Optional[str] = typer.Option(
        None, help="volume_curves.csv of cfa/volume_curves.py; default <PROJECT_ROOT>/df/cfa/volume_curves.csv."
    ),
    exclude_run: Optional[str] = typer.Option(
        "CFA", help="Classify run whose patients are kept out (for evaluation); empty for none."
    ),
    workers: int = typer.Option(min(8, os.cpu_count() or 1), min=1, help="Parallel processes for the valve planes."),
    dry_run: bool = typer.Option(False, help="Only show the selection; write nothing."),
) -> None:
    """Draw CFA-2 patients, add their phases around ED and ES blinded to the valve dataset and make their planes."""
    paths = load_paths()
    load_dotenv(REPO_ROOT / ".env")
    image_dir, segmentation_dir = os.environ.get("CFA_IMAGE_FOLDER"), os.environ.get("CFA_SEGMENTATION_FOLDER")
    if not image_dir or not segmentation_dir:
        console.print("[red]Set CFA_IMAGE_FOLDER and CFA_SEGMENTATION_FOLDER in .env (see .env.example).[/red]")
        raise typer.Exit(1)
    image_pattern = os.environ.get("CFA_IMAGE_PATTERN") or "{id}.nii.gz"
    segmentation_pattern = os.environ.get("CFA_SEGMENTATION_PATTERN") or "{id}.heart.nii.gz"
    curves_path = (
        Path(curves)
        if curves
        else Path(os.environ.get("PROJECT_ROOT") or REPO_ROOT) / "df" / "cfa" / "volume_curves.csv"
    )
    if not curves_path.is_file():
        console.print(f"[red]{curves_path} not found. Run cfa/volume_curves.py first.[/red]")
        raise typer.Exit(1)

    key_path = paths.data_dir / "blinded_key.csv"
    key = read_key(key_path)
    excluded = {row["patient_id"] for row in key if row["phase"].startswith(PHASE_PREFIX)}
    if exclude_run:
        for path in (
            paths.classify_results(exclude_run) / f"{exclude_run}.csv",
            paths.data_dir / "classify" / exclude_run / f"{exclude_run}.csv",
        ):
            if path.is_file():
                held_out = set(read_classifications(path)["patient_id"])
                console.print(f"Keeping the {len(held_out)} patients of the classify run {exclude_run} out")
                excluded |= held_out
                break

    rows = choose_scans(
        pd.read_csv(curves_path),
        excluded,
        n,
        seed,
        lambda scan_id: os.path.join(image_dir, image_pattern.replace("{id}", scan_id)),
        lambda scan_id: resolve_segmentation(segmentation_dir, segmentation_pattern, scan_id),
    )
    n_patients = len({row["patient_id"] for row in rows})
    console.print(f"{len(rows)} scans of {n_patients} patients chosen")
    if n_patients < n:
        console.print(f"[yellow]Only {n_patients} of {n} patients have a curve and all chosen phases.[/yellow]")
    if dry_run or not rows:
        phases = pd.Series([row["phase"] for row in rows]).value_counts().sort_index()
        console.print(f"Scans per phase:\n{phases.to_string()}" if len(phases) else "Nothing to add.")
        return

    sources = {(row["patient_id"], row["phase"]): row for row in rows}
    full_key = assign_scan_ids(rows, seed, key)
    new = [row for row in full_key if (row["patient_id"], row["phase"]) in sources and row not in key]
    blinded = paths.data_dir / "blinded"
    for folder in ("images", "segmentations"):
        (blinded / folder).mkdir(parents=True, exist_ok=True)
    jobs = []
    for row in new:
        source = sources[(row["patient_id"], row["phase"])]
        image = blinded / "images" / f"{row['scan_id']}.nii.gz"
        segmentation = blinded / "segmentations" / f"{row['scan_id']}.heart.nii.gz"
        place_scan(os.path.abspath(source["image"]), str(image), False)
        place_scan(os.path.abspath(source["segmentation"]), str(segmentation), False)
        jobs.append((row["scan_id"], str(image), str(segmentation), str(paths.planes_dir)))
    with open(key_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=KEY_COLUMNS)
        writer.writeheader()
        writer.writerows(full_key)
    console.print(f"{len(new)} scans added to {key_path} as {new[0]['scan_id']}..{new[-1]['scan_id']}")

    paths.planes_dir.mkdir(parents=True, exist_ok=True)
    if workers <= 1:
        errors = [make_planes(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            errors = list(pool.map(make_planes, *zip(*jobs)))
    failed = [(job[0], error) for job, error in zip(jobs, errors) if error]
    for scan_id, error in failed:
        console.print(f"[yellow]{scan_id}: no valve planes - {error}[/yellow]")

    ids_dir = paths.results_dir / LABELLING_FOLDER
    ids_dir.mkdir(parents=True, exist_ok=True)
    ids_path = ids_dir / IDS_FILE
    done = sorted(job[0] for job, error in zip(jobs, errors) if not error)
    ids_path.write_text("".join(f"{scan_id}\n" for scan_id in done))
    console.print(f"{len(done)} scans ready to label: {ids_path}")
    console.print(f"Label: uv run side_project/valve_planes/label_valves.py {paths.planes_dir} --only {ids_path}")


if __name__ == "__main__":
    app()
