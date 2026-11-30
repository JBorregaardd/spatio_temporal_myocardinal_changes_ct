"""Tests for the blood pool noise per phase of the CFA-2 scans."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
from typer.testing import CliRunner

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "side_project" / "valve_planes"))

import phase_noise  # noqa: E402
from phase_noise import chamber_noise, measure_scan  # noqa: E402

SEGMENTATION = Path("segmentations", "heartchambers_highres", "heartchambers_highres.nii.gz")


def write_scan(image_dir: Path, segmentation_dir: Path, scan_id: str, sd: float, seed: int) -> None:
    """Write a CT with an LV blood pool (label 3) of 400 HU plus noise of the given SD, and its segmentation."""
    rng = np.random.default_rng(seed)
    labels = np.zeros((24, 24, 24), dtype=np.uint8)
    labels[2:22, 2:12, 2:22] = 3
    labels[2:22, 13:22, 2:22] = 2
    ct = np.where(labels > 0, 400.0, 0.0) + rng.normal(0, sd, labels.shape)
    image_dir.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(sitk.GetImageFromArray(ct.astype(np.int16)), str(image_dir / f"{scan_id}.nii.gz"))
    path = segmentation_dir / scan_id / SEGMENTATION
    path.parent.mkdir(parents=True)
    sitk.WriteImage(sitk.GetImageFromArray(labels), str(path))


def test_chamber_noise_measures_the_sd_inside_the_eroded_mask() -> None:
    labels = np.zeros((20, 20, 20), dtype=np.uint8)
    labels[2:18, 2:18, 2:18] = 3
    ct = np.where(labels == 3, 300.0, -1000.0) + np.random.default_rng(0).normal(0, 20, labels.shape)
    result = chamber_noise(sitk.GetImageFromArray(ct), sitk.GetImageFromArray(labels), 3, erode=2)
    assert result["mean_hu"] == pytest.approx(300, abs=2)
    assert result["sd_hu"] == pytest.approx(20, abs=1.5)
    assert result["n_voxels"] == 12**3


def test_measure_scan_reports_unreadable_scans(tmp_path: Path) -> None:
    row = measure_scan("CFA-2_0001_81%", str(tmp_path / "missing.nii.gz"), str(tmp_path / "x.nii.gz"), "best", 2)
    assert row["phase_pct"] == 81 and row["patient_id"] == "CFA-2_0001" and row["error"]


def test_cli_measures_grid_and_best_phases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for phase, sd in ((0, 10.0), (35, 30.0), (75, 10.0)):
        write_scan(tmp_path / "NIFTI", tmp_path / "TotalSegmentator", f"CFA-2_0001_{phase:02d}", sd, phase)
    write_scan(tmp_path / "NIFTI_highres", tmp_path / "TotalSegmentator_highres", "CFA-2_0001_74%", 12.0, 1)
    monkeypatch.setattr(phase_noise, "load_dotenv", lambda *args, **kwargs: None)
    for name, value in {
        "VALVE_DATA_DIR": tmp_path,
        "GLOVITA_DIR": tmp_path,
        "VALVE_RESULTS_DIR": tmp_path / "results",
        "CFA_DIR": tmp_path,
        "CFA_IMAGE_FOLDER": tmp_path / "NIFTI",
        "CFA_IMAGE_PATTERN": "{id}.nii.gz",
        "CFA_SEGMENTATION_FOLDER": tmp_path / "TotalSegmentator",
        "CFA_SEGMENTATION_PATTERN": "{id}/segmentations/heartchambers_highres/heartchambers_highres.nii.gz",
    }.items():
        monkeypatch.setenv(name, str(value))
    result = CliRunner().invoke(phase_noise.app, ["--workers", "1"])
    assert result.exit_code == 0, result.output
    table = pd.read_csv(tmp_path / "results" / "cfa_noise" / "phase_noise.csv").set_index("scan_id")
    assert len(table) == 4
    assert table.loc["CFA-2_0001_35", "lv_sd_hu"] > 2 * table.loc["CFA-2_0001_00", "lv_sd_hu"]
    assert table.loc["CFA-2_0001_74%", "series"] == "best"
    assert (tmp_path / "results" / "cfa_noise" / "phase_noise.png").is_file()
