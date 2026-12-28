"""Tests for the end-systolic lookup and incremental update of main_statistics_df.py and the table of main_all_df.py."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "measurements"))
sys.path.insert(0, str(REPO_ROOT / "LVM_thickness"))

from main_all_df import ROW_LABELS, all_table  # noqa: E402
from main_statistics_df import (  # noqa: E402
    FINISHED_MARKER,
    PATIENT_CSV,
    PATIENT_FIELDS,
    SEGMENT_CSV,
    SEGMENT_FIELDS,
    es_segmentation_path,
    load_previous_tables,
    patients_to_measure,
)
from pipeline import DataSource  # noqa: E402

PATTERN = "CGPS_{id}_*/heart.nii.gz"


@pytest.fixture
def data(tmp_path: Path) -> DataSource:
    return DataSource(str(tmp_path), str(tmp_path / "ED"), "{id}.nii.gz", PATTERN)


def test_es_segmentation_path_found_missing_and_unset(
    tmp_path: Path, data: DataSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    es_file = tmp_path / "ES" / "CGPS_0001_SERIES2" / "heart.nii.gz"
    es_file.parent.mkdir(parents=True)
    es_file.write_bytes(b"")
    monkeypatch.delenv("ES_SEGMENTATION_FOLDER", raising=False)
    assert es_segmentation_path(data, "0001") is None
    monkeypatch.setenv("ES_SEGMENTATION_FOLDER", str(tmp_path / "ES"))
    assert es_segmentation_path(data, "0001") == str(es_file)
    assert es_segmentation_path(data, "0002") is None


def test_es_segmentation_path_with_two_matches_is_none(
    tmp_path: Path, data: DataSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    for series in ("SERIES2", "SERIES3"):
        path = tmp_path / "ES" / f"CGPS_0001_{series}" / "heart.nii.gz"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"")
    monkeypatch.setenv("ES_SEGMENTATION_FOLDER", str(tmp_path / "ES"))
    assert es_segmentation_path(data, "0001") is None


def test_all_table_gives_partial_rows_their_own_n() -> None:
    data = pd.DataFrame({"patient_id": ["1", "2", "3"], "sex": [0, 1, 1]})
    for key in ROW_LABELS:
        data[key] = [1.0, 2.0, 3.0]
    data["ejection_fraction"] = [50.0, 60.0, np.nan]
    data["lv_esv_ml"] = np.nan
    column = all_table({"All": data})["All"]
    assert column["LV ejection fraction (%)"] == "55.00 ± 7.07 (n=2)"
    assert column["LV end-systolic volume (mL)"] == ""
    assert column["Mass (g)"] == "2.00 ± 1.00"


def write_tables(folder: Path, patient_ids: list[str], esv: list[float]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    patients = pd.DataFrame({field: [1.0] * len(patient_ids) for field in PATIENT_FIELDS})
    patients["patient_id"] = patient_ids
    patients["lv_esv_ml"] = esv
    segments = pd.DataFrame({field: [1.0] * len(patient_ids) for field in SEGMENT_FIELDS})
    segments["patient_id"] = patient_ids
    patients.to_csv(folder / PATIENT_CSV, index=False)
    segments.to_csv(folder / SEGMENT_CSV, index=False)


def test_load_previous_tables_keeps_ids_and_drops_derived(tmp_path: Path) -> None:
    assert load_previous_tables(str(tmp_path)) is None
    write_tables(tmp_path, ["0001", "0002"], [10.0, np.nan])
    segments, patients, _ = load_previous_tables(str(tmp_path))
    assert list(patients["patient_id"]) == ["0001", "0002"]
    assert "bsa_m2" not in patients.columns and "SLVDVI" not in segments.columns


def test_load_previous_tables_without_a_new_derived_column(tmp_path: Path) -> None:
    write_tables(tmp_path, ["0001"], [10.0])
    patients = pd.read_csv(tmp_path / PATIENT_CSV, dtype={"patient_id": str})
    patients.drop(columns=["lvm_index_g_m2"]).to_csv(tmp_path / PATIENT_CSV, index=False)
    segments, patients, _ = load_previous_tables(str(tmp_path))
    assert list(patients["patient_id"]) == ["0001"]
    assert "lvm_g" in patients.columns and "lvm_index_g_m2" not in patients.columns


def test_load_previous_tables_with_old_columns_is_none(tmp_path: Path) -> None:
    write_tables(tmp_path, ["0001"], [10.0])
    pd.read_csv(tmp_path / PATIENT_CSV).drop(columns=["lv_esv_ml"]).to_csv(tmp_path / PATIENT_CSV, index=False)
    assert load_previous_tables(str(tmp_path)) is None


def test_patients_to_measure_new_rerun_and_es_added(tmp_path: Path) -> None:
    ids = ["0001", "0002", "0003", "0004"]
    dirs = []
    for pid in ids:
        (tmp_path / pid).mkdir()
        (tmp_path / pid / FINISHED_MARKER).write_text("{}")
        os.utime(tmp_path / pid / FINISHED_MARKER, (100, 100))
        dirs.append(str(tmp_path / pid))
    os.utime(tmp_path / "0002" / FINISHED_MARKER, (300, 300))
    write_tables(tmp_path / "statistics", ["0001", "0002", "0003"], [10.0, 10.0, np.nan])
    segments, patients, _ = load_previous_tables(str(tmp_path / "statistics"))
    reasons = patients_to_measure(ids, dirs, [None, None, "es.nii.gz", None], patients, segments, 200.0)
    assert reasons == {"0002": "pipeline rerun", "0003": "ES segmentation added", "0004": "new"}
