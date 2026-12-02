"""Measure the image noise of every phase of the multiphase CFA-2 scans, to see whether the systolic phases are noisier.

With ECG dose modulation the tube current is lowered outside the diastolic window, so thin structures such as closed
valve leaflets can disappear in the noise of the systolic phases. Per scan the noise is the SD of the HU values inside
the LV and LA blood pool of the TotalSegmentator heartchambers_highres segmentation, eroded by ``--erode`` voxels so
that edges and papillary muscles do not count, with the mean HU (the contrast) and their ratio (SNR). The scanner's
high-res best phase of each patient is measured too, for comparison.

The grid phases are read with the ``CFA_*`` variables of ``.env`` (as ``valve.py classify --env-prefix CFA``), the best
phases from ``${CFA_DIR}/NIFTI_highres`` and ``${CFA_DIR}/TotalSegmentator_highres``. Writes to
``results/cfa_noise/`` of the side project (``VALVE_RESULTS_DIR``):

    phase_noise.csv   one row per scan: patient, series (grid or best), phase and per chamber the mean HU, SD and SNR
    phase_noise.png   LV blood pool noise (SD) over the R-R interval, one line per patient with the median over the
                      patients, and the best phases as rings

Example:
    uv run side_project/valve_planes/phase_noise.py --n 10 --workers 8
"""
from __future__ import annotations

import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import SimpleITK as sitk
import typer
from dotenv import load_dotenv

from valve import REPO_ROOT, console, load_paths
from valve_planes import find_scans, resolve_segmentation
from valve_plots import INK_MUTED, INK_SECONDARY, SERIES, plt

CHAMBERS = {"lv": 3, "la": 2}
SCAN_ID = re.compile(r"(?P<patient_id>CFA-2_\d+)_(?P<phase_pct>\d+(?:\.\d+)?)%?")
NOISE_FOLDER = "cfa_noise"
HIGHRES_SEGMENTATION_PATTERN = "{id}/segmentations/heartchambers_highres/heartchambers_highres.nii.gz"

app = typer.Typer(help=__doc__.splitlines()[0], add_completion=False)


def chamber_noise(image: sitk.Image, segmentation: sitk.Image, label: int, erode: int) -> dict[str, float]:
    """Mean, SD and SNR of the HU values inside one eroded chamber of a segmentation.

    Args:
        image: CT image.
        segmentation: Segmentation on the same grid (resampled to the image if not).
        label: Label of the chamber.
        erode: Erosion radius in voxels.

    Returns:
        ``mean_hu``, ``sd_hu``, ``snr`` (mean / SD) and ``n_voxels``; NaN with fewer than 100 voxels left.
    """
    if segmentation.GetSize() != image.GetSize() or segmentation.GetSpacing() != image.GetSpacing():
        segmentation = sitk.Resample(segmentation, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    mask = segmentation == label
    if erode > 0:
        mask = sitk.BinaryErode(mask, [erode] * 3)
    values = sitk.GetArrayViewFromImage(image)[sitk.GetArrayViewFromImage(mask) > 0].astype(np.float64)
    if len(values) < 100:
        return {"mean_hu": np.nan, "sd_hu": np.nan, "snr": np.nan, "n_voxels": len(values)}
    mean, sd = float(values.mean()), float(values.std())
    return {"mean_hu": mean, "sd_hu": sd, "snr": mean / sd if sd > 0 else np.nan, "n_voxels": len(values)}


def measure_scan(scan_id: str, image_path: str, segmentation_path: str, series: str, erode: int) -> dict[str, object]:
    """Noise of the LV and LA blood pool of one scan.

    Args:
        scan_id: Scan id, ``CFA-2_<id>_<phase>`` or ``CFA-2_<id>_<phase>%``.
        image_path: CT file.
        segmentation_path: TotalSegmentator heartchambers_highres segmentation.
        series: ``grid`` or ``best``.
        erode: Erosion radius in voxels.

    Returns:
        Row with ``patient_id``, ``series``, ``phase_pct``, ``slice_spacing_mm`` and ``<chamber>_<measure>``;
        ``error`` is set and the measures are missing if the scan could not be read.
    """
    match = SCAN_ID.fullmatch(scan_id)
    row: dict[str, object] = {
        "scan_id": scan_id,
        "patient_id": match["patient_id"] if match else scan_id,
        "series": series,
        "phase_pct": float(match["phase_pct"]) if match else np.nan,
        "error": "",
    }
    try:
        image = sitk.ReadImage(image_path)
        segmentation = sitk.ReadImage(segmentation_path)
        row["slice_spacing_mm"] = image.GetSpacing()[2]
        for chamber, label in CHAMBERS.items():
            row |= {
                f"{chamber}_{key}": value for key, value in chamber_noise(image, segmentation, label, erode).items()
            }
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"
    return row


def plot_noise(table: pd.DataFrame, path: Path) -> None:
    """Plot the LV blood pool noise over the R-R interval per patient, the median over patients and the best phases.

    Args:
        table: Rows of ``measure_scan``.
        path: Output PNG.
    """
    grid = table[(table["series"] == "grid") & table["lv_sd_hu"].notna()]
    best = table[(table["series"] == "best") & table["lv_sd_hu"].notna()]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for _, rows in grid.groupby("patient_id"):
        rows = rows.sort_values("phase_pct")
        ax.plot(rows["phase_pct"], rows["lv_sd_hu"], color=INK_MUTED, lw=0.8, alpha=0.5)
    median = grid.groupby("phase_pct")["lv_sd_hu"].median()
    ax.plot(
        median.index, median.to_numpy(), color=SERIES[0], lw=2.5, marker="o", ms=4, label="median, grid phases (1 mm)"
    )
    if len(best):
        ax.scatter(
            best["phase_pct"],
            best["lv_sd_hu"],
            s=40,
            facecolors="none",
            edgecolors=SERIES[1],
            lw=1.3,
            label="best phase (high-res)",
            zorder=3,
        )
    ax.plot([], [], color=INK_MUTED, lw=0.8, label="one patient")
    ax.set(xlabel="Point in the R-R interval (%)", ylabel="SD of HU in the LV blood pool", xlim=(-2.5, 100))
    ax.set_title(f"Image noise over the cardiac cycle ({grid['patient_id'].nunique()} CFA-2 patients)")
    ax.grid(axis="y", color="#e4e3df", lw=0.6)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.tick_params(colors=INK_SECONDARY)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def env_folder(value: Optional[str], name: str, default: Optional[str] = None) -> Optional[str]:
    """Return the option value, else the environment variable, else the default."""
    return value or os.environ.get(name) or default


@app.command()
def main(
    images: Optional[str] = typer.Option(None, help="Grid-phase CT folder; default CFA_IMAGE_FOLDER."),
    image_pattern: Optional[str] = typer.Option(None, help="Grid-phase CT pattern; default CFA_IMAGE_PATTERN."),
    segmentations: Optional[str] = typer.Option(
        None, help="Grid-phase segmentations; default CFA_SEGMENTATION_FOLDER."
    ),
    segmentation_pattern: Optional[str] = typer.Option(
        None, help="Grid-phase segmentation pattern; default CFA_SEGMENTATION_PATTERN."
    ),
    highres_images: Optional[str] = typer.Option(None, help="Best-phase CT folder; default ${CFA_DIR}/NIFTI_highres."),
    highres_segmentations: Optional[str] = typer.Option(
        None, help="Best-phase segmentations; default ${CFA_DIR}/TotalSegmentator_highres."
    ),
    patients: Optional[list[str]] = typer.Option(None, "--patient", help="Patient ids to measure; repeatable."),
    n: int = typer.Option(10, help="Without --patient: measure the first N patients (0 measures all)."),
    erode: int = typer.Option(2, min=0, help="Erosion of the blood pool masks in voxels."),
    workers: int = typer.Option(min(8, os.cpu_count() or 1), min=1, help="Parallel processes (~1 GB RAM each)."),
    output: Optional[str] = typer.Option(None, help="Output folder; default results/cfa_noise."),
) -> None:
    """Measure the blood pool noise of every grid phase and the best phase of CFA-2 patients and plot it."""
    paths = load_paths()
    load_dotenv(REPO_ROOT / ".env")
    cfa_dir = os.environ.get("CFA_DIR")
    image_dir = env_folder(images, "CFA_IMAGE_FOLDER")
    segmentation_dir = env_folder(segmentations, "CFA_SEGMENTATION_FOLDER")
    if not image_dir or not segmentation_dir:
        console.print("[red]Set CFA_IMAGE_FOLDER and CFA_SEGMENTATION_FOLDER in .env (see .env.example).[/red]")
        raise typer.Exit(1)
    image_pattern = env_folder(image_pattern, "CFA_IMAGE_PATTERN", "{id}.nii.gz")
    segmentation_pattern = env_folder(segmentation_pattern, "CFA_SEGMENTATION_PATTERN", HIGHRES_SEGMENTATION_PATTERN)

    grid_scans = find_scans(image_dir, image_pattern)
    available = list(
        dict.fromkeys(SCAN_ID.fullmatch(scan)["patient_id"] for scan in grid_scans if SCAN_ID.fullmatch(scan))
    )
    chosen = set(patients or (available[:n] if n > 0 else available))
    jobs = [
        (scan, path, resolve_segmentation(segmentation_dir, segmentation_pattern, scan), "grid", erode)
        for scan, path in grid_scans.items()
        if SCAN_ID.fullmatch(scan) and SCAN_ID.fullmatch(scan)["patient_id"] in chosen
    ]
    highres_dir = highres_images or (f"{cfa_dir}/NIFTI_highres" if cfa_dir else None)
    highres_seg_dir = highres_segmentations or (f"{cfa_dir}/TotalSegmentator_highres" if cfa_dir else None)
    if highres_dir and highres_seg_dir and Path(highres_dir).is_dir():
        for scan, path in find_scans(highres_dir, "{id}.nii.gz").items():
            match = SCAN_ID.fullmatch(scan)
            if match and match["patient_id"] in chosen:
                segmentation = resolve_segmentation(highres_seg_dir, HIGHRES_SEGMENTATION_PATTERN, scan)
                jobs.append((scan, path, segmentation, "best", erode))
    if not jobs:
        console.print(f"[red]No CFA-2 scans of the chosen patients in {image_dir}.[/red]")
        raise typer.Exit(1)
    console.print(f"Measuring {len(jobs)} scans of {len(chosen)} patients with {workers} workers")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(measure_scan, *zip(*jobs)))
    table = pd.DataFrame(rows).sort_values(["patient_id", "series", "phase_pct"], ignore_index=True)
    failed = table[table["error"] != ""]
    if len(failed):
        console.print(f"[yellow]{len(failed)} scans could not be measured, e.g. {failed['error'].iloc[0]}[/yellow]")

    out_dir = Path(output) if output else paths.results_dir / NOISE_FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "phase_noise.csv", index=False)
    plot_noise(table, out_dir / "phase_noise.png")
    grid = table[table["series"] == "grid"]
    by_phase = grid.groupby("phase_pct")[["lv_sd_hu", "lv_mean_hu", "lv_snr", "la_sd_hu"]].median().round(1)
    console.print(f"Median over patients per phase:\n{by_phase.to_string()}")
    best = table[table["series"] == "best"]
    if len(best):
        console.print(f"Best phase (high-res) median LV SD: {best['lv_sd_hu'].median():.1f} HU")
    console.print(f"Saved phase_noise.csv and phase_noise.png in {out_dir}")


if __name__ == "__main__":
    app()
