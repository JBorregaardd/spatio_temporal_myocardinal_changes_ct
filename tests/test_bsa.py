"""Tests for the body surface area from the DICOM metadata table."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "measurements"))

from BSA import (  # noqa: E402
    body_surface_area,
    calculate_bsa,
    dataset_metadata,
    demographics_table,
    gender_and_age,
    id_key,
    load_metadata_file,
)


def test_du_bois_reference_value() -> None:
    assert calculate_bsa(70.0, 175.0) == pytest.approx(1.85, abs=0.01)


def test_one_row_per_patient_with_first_valid_height_and_weight() -> None:
    metadata = pd.DataFrame(
        {
            "pseudonymized_id": [
                "CGPS-10y-august-2026_0000_SERIES0001",
                "CGPS-10y-august-2026_0000_SERIES0013",
                "CGPS-10y-august-2026_0001_SERIES0002",
                "CGPS-10y-august-2026_0002_SERIES0005",
            ],
            "PatientSize": [0.0, 1.75, 1.60, np.nan],
            "PatientWeight": [70.0, 0.0, 55.0, 80.0],
        }
    )
    patients = body_surface_area(metadata).set_index("patient_id")

    assert list(patients.index) == ["0000", "0001", "0002"]
    assert patients.loc["0000", "height_cm"] == pytest.approx(175.0)
    assert patients.loc["0000", "PatientWeight"] == pytest.approx(70.0)
    assert patients.loc["0000", "BSA"] == pytest.approx(calculate_bsa(70.0, 175.0))
    assert patients.loc["0001", "BSA"] == pytest.approx(calculate_bsa(55.0, 160.0))
    assert np.isnan(patients.loc["0002", "BSA"])


def test_gender_and_age_strips_prefix_and_codes_sex() -> None:
    transdata = pd.DataFrame(
        {
            "CGPS-10y-august-2026": ["CGPS-10y-august-2026_0000", "CGPS-10y-august-2026_0001", np.nan],
            "CGPS-10y-august-2026-PatientSex": ["M", "F", "M"],
            "CGPS-10y-august-2026-PatientAgeCompletedYears": ["65", "72", "50"],
        }
    )
    patients = gender_and_age(transdata, "CGPS10").set_index("patient_id")

    assert list(patients.index) == ["0000", "0001"]
    assert patients.loc["0000", "sex"] == 0
    assert patients.loc["0001", "sex"] == 1
    assert patients.loc["0001", "age"] == 72


def test_gender_and_age_keeps_binary_sex_codes() -> None:
    transdata = pd.DataFrame(
        {
            "CGPS-10y-august-2026": [
                "CGPS-10y-august-2026_0000",
                "CGPS-10y-august-2026_0001",
                "CGPS-10y-august-2026_0002",
                "CGPS-10y-august-2026_0003",
            ],
            "CGPS-10y-august-2026-PatientSex": ["0", "1", "0.0", "1.0"],
            "CGPS-10y-august-2026-PatientAgeCompletedYears": ["65", "72", "50", "80"],
        }
    )
    patients = gender_and_age(transdata, "CGPS10").set_index("patient_id")

    assert list(patients["sex"]) == [0, 1, 0, 1]


def test_gender_and_age_uses_baseline_columns_for_cgps1() -> None:
    transdata = pd.DataFrame(
        {
            "CGPS-1-august-2026": ["CGPS-1-august-2026_0000"],
            "CGPS-1-august-2026-PatientSex": ["F"],
            "CGPS-1-august-2026-PatientAgeCompletedYears": ["55"],
            "CGPS-10y-august-2026": ["CGPS-10y-august-2026_0000"],
            "CGPS-10y-august-2026-PatientSex": ["F"],
            "CGPS-10y-august-2026-PatientAgeCompletedYears": ["65"],
        }
    )
    assert gender_and_age(transdata, "CGPS1").set_index("patient_id").loc["0000", "age"] == 55
    assert gender_and_age(transdata, "CGPS10").set_index("patient_id").loc["0000", "age"] == 65


def test_gender_and_age_rejects_unknown_dataset() -> None:
    with pytest.raises(ValueError):
        gender_and_age(pd.DataFrame(), "ImageCAS_1-200")


def cgps_metadata() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pseudonymized_id": [
                "CGPS-1-august-2026_00001_SERIES0005",
                "CGPS-1-august-2026_00002_SERIES0003",
                "CGPS-10y-august-2026_0730_SERIES0004",
            ],
            "PatientSize": [1.80, np.nan, 1.70],
            "PatientWeight": [80.0, np.nan, 70.0],
        }
    )


def test_dataset_metadata_keeps_only_the_rows_of_the_dataset() -> None:
    assert list(dataset_metadata(cgps_metadata(), "CGPS1")["PatientWeight"].fillna(0)) == [80.0, 0.0]
    assert list(dataset_metadata(cgps_metadata(), "CGPS10")["PatientWeight"]) == [70.0]


def test_dataset_metadata_of_the_other_dataset_raises() -> None:
    cgps10_only = cgps_metadata().iloc[[2]]
    with pytest.raises(ValueError, match="no CGPS1 scans.*CGPS-10y-august-2026"):
        dataset_metadata(cgps10_only, "CGPS1")


def test_load_metadata_file_prefers_the_dataset_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("META_DATA_FILE", "/meta/generic.csv")
    monkeypatch.setenv("CGPS1_META_DATA_FILE", "")
    assert load_metadata_file("CGPS1") == "/meta/generic.csv"
    monkeypatch.setenv("CGPS1_META_DATA_FILE", "/meta/cgps1.csv")
    assert load_metadata_file("CGPS1") == "/meta/cgps1.csv"
    assert load_metadata_file() == "/meta/generic.csv"


def test_body_surface_area_reads_text_values_as_missing() -> None:
    metadata = pd.DataFrame(
        {
            "pseudonymized_id": ["CGPS-1-august-2026_00001_SERIES0005", "CGPS-1-august-2026_00002_SERIES0005"],
            "PatientSize": ["1.8", "unknown"],
            "PatientWeight": ["80", ""],
        }
    )
    patients = body_surface_area(metadata).set_index("patient_id")
    assert patients.loc["00001", "height_cm"] == pytest.approx(180.0)
    assert np.isnan(patients.loc["00002", "height_cm"]) and np.isnan(patients.loc["00002", "BSA"])


def test_demographics_table_keeps_sex_and_age_without_metadata_and_ignores_leading_zeros() -> None:
    sex_and_age = pd.DataFrame(
        {"patient_id": ["0001", "0002", "0003"], "sex": pd.array([1, 0, 1], dtype="Int64"), "age": [55.0, 60.0, 65.0]}
    )
    body = body_surface_area(dataset_metadata(cgps_metadata(), "CGPS1"))
    table = demographics_table(sex_and_age, body).set_index("patient_id")

    assert list(table.columns) == ["sex", "age", "height_cm", "weight_kg", "bsa_m2"]
    assert table.loc["0001", "height_cm"] == pytest.approx(180.0)
    assert table.loc["0001", "bsa_m2"] == pytest.approx(calculate_bsa(80.0, 180.0))
    assert np.isnan(table.loc["0002", "height_cm"]) and table.loc["0002", "age"] == 60.0
    assert table.loc["0003", "sex"] == 1 and np.isnan(table.loc["0003", "weight_kg"])


def test_id_key_strips_leading_zeros_of_numbers_only() -> None:
    assert id_key("00730") == id_key("0730") == id_key(730) == "730"
    assert id_key("0000") == "0"
    assert id_key(" A01 ") == "A01"
