"""Tests for adding CFA-2 phases around ED and ES to the blinded valve dataset."""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "side_project" / "valve_planes"))

import add_cfa_scans  # noqa: E402
import make_phase_dataset  # noqa: E402
import valve_planes  # noqa: E402
from add_cfa_scans import choose_scans, select_phases  # noqa: E402

PHASES = np.arange(0, 100, 5.0)


def curve(patient_id: str, es: float) -> pd.DataFrame:
    """Grid LV volume curve with ED at 0% and ES at ``es``."""
    lv = np.where(PHASES <= es, 150 - 80 * PHASES / es, 70 + 75 * (PHASES - es) / (95 - es))
    return pd.DataFrame({"patient_id": patient_id, "series": "grid", "phase_pct": PHASES, "lv_volume_ml": lv})


def write_cfa(tmp_path: Path, patients: dict[str, float]) -> pd.DataFrame:
    """Write empty CT and segmentation files of every grid phase and return the volume curves."""
    for patient_id in patients:
        for phase in PHASES:
            scan_id = f"{patient_id}_{phase:02.0f}"
            (tmp_path / "NIFTI").mkdir(exist_ok=True)
            (tmp_path / "NIFTI" / f"{scan_id}.nii.gz").write_text("ct")
            seg = tmp_path / "TS" / scan_id / "heart.nii.gz"
            seg.parent.mkdir(parents=True)
            seg.write_text("seg")
    return pd.concat([curve(patient_id, es) for patient_id, es in patients.items()], ignore_index=True)


def test_select_phases_around_ed_and_es() -> None:
    assert select_phases(curve("p", 35.0)) == [0, 5, 10, 30, 35, 40, 45, 90]
    assert select_phases(curve("p", 10.0)) == [0, 5, 10, 15, 20, 90]


def test_choose_scans_skips_excluded_and_incomplete_patients(tmp_path: Path) -> None:
    curves = write_cfa(tmp_path, {"CFA-2_0001": 35.0, "CFA-2_0002": 30.0, "CFA-2_0003": 40.0})
    (tmp_path / "TS" / "CFA-2_0002_30" / "heart.nii.gz").unlink()
    rows = choose_scans(
        curves,
        {"CFA-2_0003"},
        n=5,
        seed=0,
        image_path=lambda scan: str(tmp_path / "NIFTI" / f"{scan}.nii.gz"),
        segmentation_path=lambda scan: str(tmp_path / "TS" / scan / "heart.nii.gz"),
    )
    assert {row["patient_id"] for row in rows} == {"CFA-2_0001"}
    assert [row["phase"] for row in rows] == [
        "CFA_00",
        "CFA_05",
        "CFA_10",
        "CFA_30",
        "CFA_35",
        "CFA_40",
        "CFA_45",
        "CFA_90",
    ]


def test_cli_adds_blinded_scans_after_the_existing_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    curves = write_cfa(tmp_path, {"CFA-2_0001": 35.0, "CFA-2_0002": 30.0})
    curves.to_csv(tmp_path / "volume_curves.csv", index=False)
    data = tmp_path / "data"
    data.mkdir()
    (data / "blinded_key.csv").write_text("scan_id,patient_id,phase\nS001,0730,ED\nS002,0730,ES\n")
    made = []

    def fake_process_scan(scan_id: str, image: str, segmentation: str, folder: str) -> list:
        made.append(scan_id)
        Path(folder, f"{scan_id}_valves.json").write_text("{}")
        return []

    monkeypatch.setattr(valve_planes, "process_scan", fake_process_scan)
    monkeypatch.setattr(
        add_cfa_scans, "place_scan", lambda source, target, copy: make_phase_dataset.place_scan(source, target, True)
    )
    monkeypatch.setattr(add_cfa_scans, "load_dotenv", lambda *args, **kwargs: None)
    for name, value in {
        "VALVE_DATA_DIR": data,
        "GLOVITA_DIR": tmp_path,
        "VALVE_RESULTS_DIR": tmp_path / "results",
        "CFA_IMAGE_FOLDER": tmp_path / "NIFTI",
        "CFA_IMAGE_PATTERN": "{id}.nii.gz",
        "CFA_SEGMENTATION_FOLDER": tmp_path / "TS",
        "CFA_SEGMENTATION_PATTERN": "{id}/heart.nii.gz",
    }.items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.delenv("VALVE_PLANES_DIR", raising=False)

    args = ["--n", "1", "--curves", str(tmp_path / "volume_curves.csv"), "--workers", "1", "--exclude-run", ""]
    result = CliRunner().invoke(add_cfa_scans.app, args)
    assert result.exit_code == 0, result.output
    with open(data / "blinded_key.csv", newline="") as file:
        key = list(csv.DictReader(file))
    assert key[:2] == [
        {"scan_id": "S001", "patient_id": "0730", "phase": "ED"},
        {"scan_id": "S002", "patient_id": "0730", "phase": "ES"},
    ]
    new = key[2:]
    assert len(new) == 8 and {row["phase"][:4] for row in new} == {"CFA_"}
    assert [row["scan_id"] for row in new] == [f"S{i:03d}" for i in range(3, 11)]
    assert sorted(made) == [row["scan_id"] for row in new]
    assert (data / "blinded" / "images" / "S003.nii.gz").read_text() == "ct"
    ids = (tmp_path / "results" / "cfa_labelling" / "cfa_to_label.txt").read_text().split()
    assert ids == [row["scan_id"] for row in new]

    again = CliRunner().invoke(add_cfa_scans.app, args)
    assert again.exit_code == 0, again.output
    with open(data / "blinded_key.csv", newline="") as file:
        assert len({row["patient_id"] for row in csv.DictReader(file)} - {"0730"}) == 2
