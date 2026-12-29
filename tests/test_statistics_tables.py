"""Tests for the ES lookup, demographics and incremental update of main_statistics_df.py and main_all_df.py."""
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
    DEMOGRAPHIC_FIELDS,
    FINISHED_MARKER,
    PATIENT_CSV,
    PATIENT_FIELDS,
    SEGMENT_CSV,
    SEGMENT_FIELDS,
    demographics_coverage,
    es_segmentation_folder,
    es_segmentation_path,
    load_demographics,
    load_previous_tables,
    match_demographics,
    patients_to_measure,
)
from pipeline import DataSource, dataset_inputs  # noqa: E402

PATTERN = "CGPS_{id}_*/heart.nii.gz"


@pytest.fixture
def data(tmp_path: Path) -> DataSource:
    return DataSource(str(tmp_path), str(tmp_path / "ED"), "{id}.nii.gz", PATTERN)


def test_es_segmentation_path_found_missing_and_unset(tmp_path: Path, data: DataSource) -> None:
    es_file = tmp_path / "ES" / "CGPS_0001_SERIES2" / "heart.nii.gz"
    es_file.parent.mkdir(parents=True)
    es_file.write_bytes(b"")
    assert es_segmentation_path(data, "0001", None) is None
    assert es_segmentation_path(data, "0001", str(tmp_path / "ES")) == str(es_file)
    assert es_segmentation_path(data, "0002", str(tmp_path / "ES")) is None


def test_es_segmentation_path_with_two_matches_is_none(tmp_path: Path, data: DataSource) -> None:
    for series in ("SERIES2", "SERIES3"):
        path = tmp_path / "ES" / f"CGPS_0001_{series}" / "heart.nii.gz"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"")
    assert es_segmentation_path(data, "0001", str(tmp_path / "ES")) is None


def test_es_segmentation_folder_prefers_the_dataset_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CGPS10_ES_SEGMENTATION_FOLDER", "ES_SEGMENTATION_FOLDER"):
        monkeypatch.delenv(name, raising=False)
    assert es_segmentation_folder("CGPS10") is None
    monkeypatch.setenv("ES_SEGMENTATION_FOLDER", "/es/generic")
    assert es_segmentation_folder("CGPS10") == "/es/generic"
    monkeypatch.setenv("CGPS10_ES_SEGMENTATION_FOLDER", "/es/cgps10")
    assert es_segmentation_folder("CGPS10") == "/es/cgps10"


def test_dataset_inputs_uses_the_dataset_variables_only_when_all_are_set(
    data: DataSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ("IMAGE_FOLDER", "IMAGE_PATTERN", "SEGMENTATION_FOLDER", "SEGMENTATION_PATTERN")
    for name in names:
        monkeypatch.setenv(f"CGPS1_{name}", f"/cgps1/{name.lower()}")
    assert dataset_inputs("CGPS1", data).segmentation_folder == "/cgps1/segmentation_folder"
    monkeypatch.delenv("CGPS1_SEGMENTATION_PATTERN")
    assert dataset_inputs("CGPS1", data) == data


def test_match_demographics_ignores_leading_zeros_and_keeps_run_ids() -> None:
    demographics = pd.DataFrame(
        {
            "patient_id": ["0001", "0002"],
            "sex": pd.array([1, 0], dtype="Int64"),
            "age": [55.0, 60.0],
            "height_cm": [np.nan, 180.0],
            "weight_kg": [np.nan, 80.0],
            "bsa_m2": [np.nan, 2.0],
        }
    )
    table = match_demographics(["00001", "00002", "00003"], demographics, "CGPS1").set_index("patient_id")
    assert list(table.columns) == DEMOGRAPHIC_FIELDS
    assert table.loc["00001", "age"] == 55.0 and np.isnan(table.loc["00001", "height_cm"])
    assert table.loc["00002", "height_cm"] == 180.0
    assert table.loc["00003"].isna().all()
    assert demographics_coverage(table) == "sex 2/3, age 2/3, height_cm 1/3, weight_kg 1/3, bsa_m2 1/3"


def test_load_demographics_stops_on_the_other_datasets_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pd.DataFrame(
        {"pseudonymized_id": ["CGPS-10y-august-2026_0730_SERIES0004"], "PatientSize": [1.7], "PatientWeight": [70.0]}
    ).to_csv(tmp_path / "cgps10_meta.csv", index=False)
    pd.DataFrame(
        {
            "pseudonymized_id": ["CGPS-1-august-2026_00001_SERIES0005", "CGPS-1-august-2026_00002_SERIES0005"],
            "PatientSize": [1.8, np.nan],
            "PatientWeight": [80.0, np.nan],
        }
    ).to_csv(tmp_path / "cgps1_meta.csv", index=False)
    pd.DataFrame(
        {
            "CGPS-1-august-2026": ["CGPS-1-august-2026_00001", "CGPS-1-august-2026_00002"],
            "CGPS-1-august-2026-PatientSex": ["F", "M"],
            "CGPS-1-august-2026-PatientAgeCompletedYears": ["55", "60"],
        }
    ).to_csv(tmp_path / "translation.csv", index=False)
    monkeypatch.setenv("TRANSLATION_DATA_FILE", str(tmp_path / "translation.csv"))
    monkeypatch.setenv("META_DATA_FILE", str(tmp_path / "cgps10_meta.csv"))
    monkeypatch.setenv("CGPS1_META_DATA_FILE", "")
    with pytest.raises(SystemExit, match="Set CGPS1_META_DATA_FILE"):
        load_demographics("CGPS1")

    monkeypatch.setenv("CGPS1_META_DATA_FILE", str(tmp_path / "cgps1_meta.csv"))
    table = match_demographics(["00001", "00002"], load_demographics("CGPS1"), "CGPS1").set_index("patient_id")
    assert table.loc["00001", "height_cm"] == pytest.approx(180.0)
    assert table.loc["00002", "age"] == 60.0 and np.isnan(table.loc["00002", "height_cm"])


def test_match_demographics_without_any_matching_patient_raises() -> None:
    demographics = pd.DataFrame({"patient_id": ["0730"], "sex": [1], "age": [70.0]})
    for field in ("height_cm", "weight_kg", "bsa_m2"):
        demographics[field] = np.nan
    with pytest.raises(ValueError, match="None of the 2 CGPS1 patients"):
        match_demographics(["00001", "00002"], demographics, "CGPS1")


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
    patients.drop(columns=["LVMI"]).to_csv(tmp_path / PATIENT_CSV, index=False)
    segments, patients, _ = load_previous_tables(str(tmp_path))
    assert list(patients["patient_id"]) == ["0001"]
    assert "lvm_g" in patients.columns and "LVMI" not in patients.columns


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
