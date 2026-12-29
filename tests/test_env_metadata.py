"""Checks that the repo-root .env sets the files and folders of both CGPS datasets at once, so it is never switched.

Run on the machine with the CGPS data before main_statistics_df.py, e.g. uv run pytest tests/test_env_metadata.py -v -rs
Each test is skipped when its variables are not set (e.g. locally with only ImageCAS).
"""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "measurements"))
sys.path.insert(0, str(REPO_ROOT / "LVM_thickness"))

from BSA import (  # noqa: E402
    SEX_CODES,
    TRANSLATION_ID_COLUMNS,
    body_surface_area,
    dataset_metadata,
    gender_and_age,
    load_metadata_file,
    load_translationtable_file,
)

load_dotenv(REPO_ROOT / ".env")

DATASETS = ("CGPS1", "CGPS10")
FILE_VARIABLES = [
    "TRANSLATION_DATA_FILE",
    "COMPARISON_DATA_FILE",
    *[f"{dataset}_META_DATA_FILE" for dataset in DATASETS],
]
FOLDER_VARIABLES = [
    "PROJECT_ROOT",
    *[f"{dataset}_{kind}_FOLDER" for dataset in DATASETS for kind in ("IMAGE", "SEGMENTATION")],
    "CGPS10_ES_SEGMENTATION_FOLDER",
]


def require_variable(name: str) -> str:
    """Value of an environment variable, skipping the test if it is not set.

    Args:
        name: Name of the environment variable.

    Returns:
        The value of the variable.
    """
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"{name} is not set in {REPO_ROOT / '.env'} or the environment.")
    return value


def require_metadata_file(dataset: str) -> str:
    """The dataset's metadata file as main_statistics_df.py reads it, skipping the test if none is set.

    Args:
        dataset: Dataset name, ``CGPS1`` or ``CGPS10``.

    Returns:
        ``<dataset>_META_DATA_FILE``, else ``META_DATA_FILE``.
    """
    if not (os.environ.get(f"{dataset}_META_DATA_FILE") or os.environ.get("META_DATA_FILE")):
        pytest.skip(f"Neither {dataset}_META_DATA_FILE nor META_DATA_FILE is set in {REPO_ROOT / '.env'}.")
    return load_metadata_file(dataset)


def test_env_file_exists() -> None:
    assert (REPO_ROOT / ".env").is_file(), f"No .env file in the repo root {REPO_ROOT}."


@pytest.mark.parametrize("name", FILE_VARIABLES)
def test_file_in_env_exists(name: str) -> None:
    path = require_variable(name)
    assert path == path.strip().strip("\"'"), f"{name} has surrounding spaces or quotes: {path!r}"
    assert os.path.isfile(path), f"{name} points to a file that does not exist: {path!r}"
    assert os.access(path, os.R_OK), f"{name} points to a file that cannot be read: {path!r}"


@pytest.mark.parametrize("name", FOLDER_VARIABLES)
def test_folder_in_env_exists(name: str) -> None:
    path = require_variable(name)
    assert os.path.isdir(path), f"{name} points to a folder that does not exist: {path!r}"


@pytest.mark.parametrize("dataset", DATASETS)
def test_metadata_loader_prefers_the_dataset_variable(dataset: str) -> None:
    path = require_variable(f"{dataset}_META_DATA_FILE")
    assert load_metadata_file(dataset) == path
    assert load_translationtable_file() == require_variable("TRANSLATION_DATA_FILE")


@pytest.mark.parametrize("dataset", DATASETS)
def test_metadata_has_the_datasets_scans_and_bsa(dataset: str) -> None:
    metadata_file = require_metadata_file(dataset)
    metadata = pd.read_csv(metadata_file, low_memory=False)
    missing = {"pseudonymized_id", "PatientSize", "PatientWeight"} - set(metadata.columns)
    assert not missing, f"Metadata file {metadata_file} is missing the columns {sorted(missing)}."
    try:
        rows = dataset_metadata(metadata, dataset)
    except ValueError as error:
        pytest.fail(f"{error} Set {dataset}_META_DATA_FILE to the {dataset} metadata file (now {metadata_file}).")

    patients = body_surface_area(rows)
    assert len(patients) > 0
    assert patients["BSA"].notna().any(), f"No {dataset} patient has a valid BSA."


@pytest.mark.parametrize("dataset", DATASETS)
def test_translation_table_gives_sex_and_age(dataset: str) -> None:
    transdata = pd.read_csv(require_variable("TRANSLATION_DATA_FILE"), dtype=str)
    id_column = TRANSLATION_ID_COLUMNS[dataset]
    expected = {id_column, f"{id_column}-PatientSex", f"{id_column}-PatientAgeCompletedYears"}
    missing = expected - set(transdata.columns)
    assert not missing, f"Translation table is missing the columns {sorted(missing)}."

    sex_and_age = gender_and_age(transdata, dataset)
    assert len(sex_and_age) > 0
    raw_sex = transdata[f"{id_column}-PatientSex"].dropna().str.strip().str.upper()
    unknown = sorted(set(raw_sex) - set(SEX_CODES))
    assert not unknown, f"Sex values in the translation table that are not in SEX_CODES: {unknown}"
    assert sex_and_age["sex"].notna().any(), f"No {dataset} patient has a sex."
    assert set(sex_and_age["sex"].dropna()) <= {0, 1}


@pytest.mark.parametrize("dataset", DATASETS)
def test_load_demographics_as_in_statistics_script(dataset: str) -> None:
    require_variable("TRANSLATION_DATA_FILE")
    require_metadata_file(dataset)
    from main_statistics_df import load_demographics

    demographics = load_demographics(dataset)
    assert len(demographics) > 0
    for column in ("sex", "age", "height_cm", "bsa_m2"):
        assert demographics[column].notna().any(), f"No {dataset} patient has a {column}."
