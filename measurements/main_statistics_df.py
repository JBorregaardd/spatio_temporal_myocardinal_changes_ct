#################################################################################################################################################
# This script creates two csv files with statistics per segment and per patient, from the outputs of the LVM thickness pipeline.
# It reads the run folder <output>/<dataset>_<aorta-exclusion-mm> written by main_pipeline.py and saves the results to CSV files in
# <run folder>/statistics. Thickness and segment volumes come from the run folder, and the LV myocardial volume and mass, the LV blood pool
# volume and the sphericity index from the TotalSegmentator heart segmentation. Height, weight and BSA come from the metadata file via BSA.py,
# and the LV mass and blood pool volume are indexed to the BSA (lvm_index_g_m2 = lvm_g / bsa_m2 in g/m^2, LVDVI in mL/m^2).
# For CGPS10, set ES_SEGMENTATION_FOLDER to get the end-systolic LV volume and the ejection fraction; patients without an ES segmentation
# (and CGPS1, which has no ES scans) get NaN. The "ED" scans are mid-diastolic (~75% R-R), so ejection_fraction_mid_diastolic is the raw
# LVEF(75_35) and ejection_fraction is converted to end-diastole with LVEF = 0.782 * LVEF(75_35) + 20.76.
# By default the existing tables are updated: patients already in both CSVs are kept and only the missing ones are measured, plus those
# whose done.json is newer than the tables (pipeline rerun) and those without an ESV for whom an ES segmentation now exists. Patients
# whose folder is no longer finished are dropped, and the demographics, LV mass index, LVDVI and SLVDVI are taken again for all, so tables
# from before a new derived column are updated without measuring again. --overwrite measures all.
# e.g. uv run measurements/main_statistics_df.py --dataset CGPS10 --aorta-exclusion-mm 0
#      uv run measurements/main_statistics_df.py --dataset CGPS10 --overwrite
#################################################################################################################################################

# Demographics data is only available for the CGPS dataset, so when --dataset ImageCAS_1-200 is used, the demographics columns will be empty.

import os
import sys
import json
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "measurements"))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))

from BSA import body_surface_area, gender_and_age, load_metadata_file, load_translationtable_file  # noqa: E402
from pipeline import AORTA_EXCLUSION_MM, DataSource, load_environment, run_output_dir  # noqa: E402
from sphericity_index import sphericity_index  # noqa: E402
from thickness import SEGMENTS, madwt, septal_lateral_ratio, thickness_per_segment  # noqa: E402
from volume import (  # noqa: E402
    blood_pool_volume,
    corrected_ejection_fraction,
    ejection_fraction,
    myocardium_volume,
    segment_volume,
)

DATASETS_WITHOUT_DEMOGRAPHICS = {"ImageCAS_1-200"}
FINISHED_MARKER = "done.json"
STATISTICS_FOLDER = "statistics"
WALL_THICKNESS_SEGMENTS = range(1, 17)
WORKERS = max(1, (os.cpu_count() or 2) - 1)

SEGMENT_FIELDS = [
    "patient_id",
    "segment",
    "median_thickness",
    "mean_thickness",
    "max_thickness",
    "std_thickness",
    "volume_ml",
    "mass_g",
    "BSA",
    "SLVDVI",
]

PATIENT_FIELDS = [
    "patient_id",
    "sex",
    "age",
    "height_cm",
    "weight_kg",
    "bsa_m2",
    "lvm_max_thickness_mm",
    "lvm_average_thickness_mm",
    "MadWT_mm",
    "SLR",
    "lvm_volume_ml",
    "lvm_g",
    "lvm_index_g_m2",
    "lv_blood_pool_volume_ml",
    "Sphericity_index",
    "LVDVI",
    "lv_esv_ml",
    "ejection_fraction_mid_diastolic",
    "ejection_fraction",
]

DERIVED_PATIENT_FIELDS = ["sex", "age", "height_cm", "weight_kg", "bsa_m2", "lvm_index_g_m2", "LVDVI"]
DERIVED_SEGMENT_FIELDS = ["BSA", "SLVDVI"]
SEGMENT_CSV = "statistics_thickness_per_segment.csv"
PATIENT_CSV = "statistics_patient_summary.csv"


def load_previous_tables(statistics_folder: str) -> tuple[pd.DataFrame, pd.DataFrame, float] | None:
    """The per-segment and per-patient tables of an earlier run, without the derived columns.

    Only the measured columns have to be in the tables: the derived ones are computed again, so a table from before a
    derived column was added is still used.

    Args:
        statistics_folder: The run's ``statistics`` folder.

    Returns:
        Tuple of (segment table, patient table, modification time of the older of the two files), or ``None`` if either
        file is missing or cannot be read.
    """
    segment_csv = os.path.join(statistics_folder, SEGMENT_CSV)
    patient_csv = os.path.join(statistics_folder, PATIENT_CSV)
    if not (os.path.isfile(segment_csv) and os.path.isfile(patient_csv)):
        return None
    try:
        segments = pd.read_csv(segment_csv, dtype={"patient_id": str})
        patients = pd.read_csv(patient_csv, dtype={"patient_id": str})
    except (OSError, ValueError, pd.errors.ParserError) as error:
        print(f"Could not read the existing tables, measuring all patients: {error}")
        return None
    measured_patient_fields = [field for field in PATIENT_FIELDS if field not in DERIVED_PATIENT_FIELDS]
    measured_segment_fields = [field for field in SEGMENT_FIELDS if field not in DERIVED_SEGMENT_FIELDS]
    if any(field not in patients.columns for field in measured_patient_fields) or any(
        field not in segments.columns for field in measured_segment_fields
    ):
        print("Existing tables lack columns of this version, measuring all patients.")
        return None
    segments = segments.drop(columns=DERIVED_SEGMENT_FIELDS, errors="ignore")
    patients = patients.drop(columns=DERIVED_PATIENT_FIELDS, errors="ignore")
    return segments, patients, min(os.path.getmtime(segment_csv), os.path.getmtime(patient_csv))


def patients_to_measure(
    patient_ids: list[str],
    patient_dirs: list[str],
    es_paths: list[str | None],
    previous_patients: pd.DataFrame,
    previous_segments: pd.DataFrame,
    tables_mtime: float,
) -> dict[str, str]:
    """The finished patients that have to be measured (again), with the reason.

    Args:
        patient_ids: Finished patients of the run folder.
        patient_dirs: Their folders, in the same order.
        es_paths: Their end-systolic segmentations (``None`` if missing), in the same order.
        previous_patients: Patient table of the earlier run.
        previous_segments: Segment table of the earlier run.
        tables_mtime: Modification time of the earlier tables.

    Returns:
        Patient id to reason (``new``, ``pipeline rerun`` or ``ES segmentation added``).
    """
    in_both = set(previous_patients["patient_id"]) & set(previous_segments["patient_id"])
    missing_esv = set(previous_patients.loc[previous_patients["lv_esv_ml"].isna(), "patient_id"])
    reasons = {}
    for patient_id, patient_dir, es_path in zip(patient_ids, patient_dirs, es_paths):
        if patient_id not in in_both:
            reasons[patient_id] = "new"
        elif os.path.getmtime(os.path.join(patient_dir, FINISHED_MARKER)) > tables_mtime:
            reasons[patient_id] = "pipeline rerun"
        elif es_path is not None and patient_id in missing_esv:
            reasons[patient_id] = "ES segmentation added"
    return reasons


def load_demographics(dataset: str) -> pd.DataFrame:
    """Sex, age, height, weight and BSA of each patient, via ``BSA.py``.

    Height, weight and BSA come from the metadata file, and sex (0 = man, 1 = woman) and age from the translation table
    at the examination of the dataset (``CGPS10``: 10-year follow-up, ``CGPS1``: baseline).

    Args:
        dataset: Dataset name, ``CGPS10`` or ``CGPS1``.

    Returns:
        One row per patient with ``patient_id``, ``sex``, ``age``, ``height_cm``, ``weight_kg`` and ``bsa_m2``.
    """
    patients = body_surface_area(pd.read_csv(load_metadata_file()))
    sex_and_age = gender_and_age(pd.read_csv(load_translationtable_file(), dtype=str), dataset)
    patients = patients.merge(sex_and_age, on="patient_id", how="left")
    return pd.DataFrame(
        {
            "patient_id": patients["patient_id"],
            "sex": patients["sex"],
            "age": patients["age"],
            "height_cm": patients["height_cm"],
            "weight_kg": patients["PatientWeight"],
            "bsa_m2": patients["BSA"],
        }
    )


def average_thickness(patient_dir: str) -> float:
    """Mean of all wall thickness measurements in AHA segments 1-16 of one patient.

    The apex (segment 17) is left out, as its thickness differs markedly from the other segments.

    Args:
        patient_dir: The patient's output folder from the LVM thickness pipeline.

    Returns:
        Average thickness in mm, NaN if there are no measurements.
    """
    with open(os.path.join(patient_dir, "thickness.json")) as f:
        thickness = {int(float(segment)): values for segment, values in json.load(f).items()}
    values = [value for segment in WALL_THICKNESS_SEGMENTS for value in thickness.get(segment, [])]
    return float(np.mean(values)) if values else np.nan


def recorded_segmentation_path(patient_dir: str) -> str | None:
    """The segmentation the patient's pipeline run was made from, as recorded in its done.json.

    Args:
        patient_dir: The patient's folder in the run folder.

    Returns:
        The path, or ``None`` for runs from before the inputs were recorded.
    """
    try:
        with open(os.path.join(patient_dir, FINISHED_MARKER)) as f:
            return json.load(f).get("segmentation")
    except (OSError, ValueError):
        return None


def es_segmentation_path(data: DataSource, patient_id: str) -> str | None:
    """The patient's end-systolic segmentation, from ``ES_SEGMENTATION_FOLDER`` with the ``SEGMENTATION_PATTERN``.

    Only CGPS10 has end-systolic scans, so the variable is only set for that dataset.

    Args:
        data: Location and naming of the (end-diastolic) segmentations.
        patient_id: Dataset id.

    Returns:
        The path, or ``None`` if ``ES_SEGMENTATION_FOLDER`` is not set or the patient has no single ES segmentation.
    """
    folder = os.environ.get("ES_SEGMENTATION_FOLDER")
    if not folder:
        return None
    try:
        path = replace(data, segmentation_folder=folder).segmentation_path(patient_id)
    except ValueError as error:
        print(f"Patient {patient_id}: no ES volume, {error}")
        return None
    return path if os.path.isfile(path) else None


def measure_patient(
    patient_id: str, patient_dir: str, segmentation_path: str, es_path: str | None = None
) -> tuple[list[dict], dict] | None:
    """Per-segment and patient-level measurements of one patient, without the demographics.

    Args:
        patient_id: Dataset id.
        patient_dir: The patient's output folder from the LVM thickness pipeline.
        segmentation_path: TotalSegmentator heart-chambers segmentation of the patient (end-diastolic for CGPS10).
        es_path: End-systolic segmentation of the patient; without it the ESV and ejection fraction are NaN.

    Returns:
        Tuple of (one row per segment, one patient row), or ``None`` if the patient could not be measured.
    """
    try:
        thickness = thickness_per_segment(patient_dir)
        volumes = segment_volume(os.path.join(patient_dir, "segmentations", "lv17", "lv17.nii.gz"))
        segment_rows = [
            {
                "patient_id": patient_id,
                "segment": segment,
                "median_thickness": thickness[f"segment_{segment}_median_mm"],
                "mean_thickness": thickness[f"segment_{segment}_mean_mm"],
                "max_thickness": thickness[f"segment_{segment}_max_mm"],
                "std_thickness": thickness[f"segment_{segment}_std_mm"],
                "volume_ml": volumes[f"segment_{segment}_volume_ml"],
                "mass_g": volumes[f"segment_{segment}_mass_g"],
            }
            for segment in SEGMENTS
        ]

        sphericity = sphericity_index(segmentation_path)
        myocardium = myocardium_volume(segmentation_path)
        blood_pool = blood_pool_volume(segmentation_path)
        esv = blood_pool_volume(es_path)["lv_blood_pool_volume_ml"] if es_path else np.nan
        mid_diastolic_ef = ejection_fraction(blood_pool["lv_blood_pool_volume_ml"], esv) if es_path else np.nan
        patient_row = {
            "patient_id": patient_id,
            "lvm_max_thickness_mm": np.nanmax(
                [thickness[f"segment_{segment}_median_mm"] for segment in WALL_THICKNESS_SEGMENTS]
            ),
            "lvm_average_thickness_mm": average_thickness(patient_dir),
            "MadWT_mm": madwt(patient_dir),
            "SLR": septal_lateral_ratio(patient_dir),
            "lvm_volume_ml": myocardium["lvm_volume_ml"],
            "lvm_g": myocardium["lvm_mass_g"],
            "lv_blood_pool_volume_ml": blood_pool["lv_blood_pool_volume_ml"],
            "Sphericity_index": sphericity["si_vol"],
            "lv_esv_ml": esv,
            "ejection_fraction_mid_diastolic": mid_diastolic_ef,
            "ejection_fraction": corrected_ejection_fraction(mid_diastolic_ef),
        }
        print(f"Patient {patient_id} done")
        return segment_rows, patient_row
    except Exception as error:
        print(f"Patient {patient_id} failed: {error}")
        return None


if __name__ == "__main__":
    root, data = load_environment()

    parser = argparse.ArgumentParser(description="Create the per-segment and per-patient statistics tables.")
    parser.add_argument(
        "--dataset", required=True, help="Dataset name of the pipeline run to analyse, as given to main_pipeline.py."
    )
    parser.add_argument(
        "--aorta-exclusion-mm",
        type=float,
        default=AORTA_EXCLUSION_MM,
        help=f"Aortic exclusion distance of the run to analyse (default: {AORTA_EXCLUSION_MM}).",
    )
    parser.add_argument(
        "--output-dir", default=None, help="Parent of the run folders (default: <PROJECT_ROOT>/output)."
    )
    parser.add_argument(
        "--workers", type=int, default=WORKERS, help=f"Patients analysed in parallel (default: {WORKERS})."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Measure every patient again instead of only those missing from (or outdated in) the existing tables.",
    )
    args = parser.parse_args()

    run_folder = run_output_dir(root, args.dataset, args.aorta_exclusion_mm, args.output_dir)
    if not os.path.isdir(run_folder):
        raise SystemExit(f"Run folder not found: {run_folder}")

    patient_ids = sorted(
        (name for name in os.listdir(run_folder) if os.path.isfile(os.path.join(run_folder, name, FINISHED_MARKER))),
        key=lambda pid: int(pid) if pid.isdigit() else float("inf"),
    )
    if not patient_ids:
        raise SystemExit(f"No finished patients ({FINISHED_MARKER}) found in {run_folder}.")

    patient_dirs = [os.path.join(run_folder, pid) for pid in patient_ids]
    es_paths = [es_segmentation_path(data, pid) for pid in patient_ids]
    statistics_folder = os.path.join(run_folder, STATISTICS_FOLDER)

    previous = None if args.overwrite else load_previous_tables(statistics_folder)
    if previous is None:
        reasons = {pid: "new" for pid in patient_ids}
        kept_segments, kept_patients = pd.DataFrame(), pd.DataFrame()
    else:
        previous_segments, previous_patients, tables_mtime = previous
        reasons = patients_to_measure(
            patient_ids, patient_dirs, es_paths, previous_patients, previous_segments, tables_mtime
        )
        keep = set(patient_ids) - set(reasons)
        dropped = sorted(set(previous_patients["patient_id"]) - set(patient_ids))
        kept_patients = previous_patients[previous_patients["patient_id"].isin(keep)]
        kept_segments = previous_segments[previous_segments["patient_id"].isin(keep)]
        print(f"Kept {len(kept_patients)} patient(s) from the existing tables; measuring {len(reasons)}:")
        for reason in ("new", "pipeline rerun", "ES segmentation added"):
            ids = [pid for pid, why in reasons.items() if why == reason]
            if ids:
                print(f"  {reason}: {len(ids)} ({', '.join(ids[:10])}{', ...' if len(ids) > 10 else ''})")
        if dropped:
            print(f"Dropped {len(dropped)} patient(s) no longer finished in the run folder: {', '.join(dropped)}")

    selected = [i for i, pid in enumerate(patient_ids) if pid in reasons]
    results = []
    if selected:
        segmentation_paths = [
            recorded_segmentation_path(patient_dirs[i]) or data.segmentation_path(patient_ids[i]) for i in selected
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = [
                result
                for result in executor.map(
                    measure_patient,
                    [patient_ids[i] for i in selected],
                    [patient_dirs[i] for i in selected],
                    segmentation_paths,
                    [es_paths[i] for i in selected],
                )
                if result is not None
            ]
    if not results and kept_patients.empty:
        raise SystemExit("No patients could be measured.")

    segments = pd.concat(
        [kept_segments, pd.DataFrame([row for segment_rows, _ in results for row in segment_rows])], ignore_index=True
    )
    patients = pd.concat([kept_patients, pd.DataFrame([patient_row for _, patient_row in results])], ignore_index=True)
    order = {pid: i for i, pid in enumerate(patient_ids)}
    patients = patients.sort_values("patient_id", key=lambda ids: ids.map(order)).reset_index(drop=True)
    segments = segments.sort_values(
        ["patient_id", "segment"], key=lambda col: col.map(order) if col.name == "patient_id" else col
    ).reset_index(drop=True)

    if args.dataset in DATASETS_WITHOUT_DEMOGRAPHICS:
        demographics = pd.DataFrame(columns=["patient_id", "sex", "age", "height_cm", "weight_kg", "bsa_m2"])
    else:
        demographics = load_demographics(args.dataset)
    patients = patients.merge(demographics, on="patient_id", how="left")
    patients["lvm_index_g_m2"] = patients["lvm_g"] / patients["bsa_m2"].astype(float)
    patients["LVDVI"] = patients["lv_blood_pool_volume_ml"] / patients["bsa_m2"].astype(float)

    segments = segments.merge(patients[["patient_id", "bsa_m2"]].rename(columns={"bsa_m2": "BSA"}), on="patient_id")
    segments["SLVDVI"] = segments["volume_ml"] / segments["BSA"].astype(float)

    os.makedirs(statistics_folder, exist_ok=True)
    segment_csv = os.path.join(statistics_folder, SEGMENT_CSV)
    patient_csv = os.path.join(statistics_folder, PATIENT_CSV)
    segments[SEGMENT_FIELDS].to_csv(segment_csv, index=False)
    patients[PATIENT_FIELDS].to_csv(patient_csv, index=False)
    print(f"Ejection fraction for {patients['ejection_fraction'].notna().sum()} of {len(patients)} patient(s)")
    print(f"Results for {len(patients)} of {len(patient_ids)} patient(s) saved to:")
    print(f"  {segment_csv}")
    print(f"  {patient_csv}")
