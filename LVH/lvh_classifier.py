#################################################################################################################################################
# This script classifies each CGPS1 (baseline) patient as having left ventricular hypertrophy (LVH) or not from the LV mass index (LVMI):
# the LV myocardial mass divided by the body surface area, lvm_index_g_m2 = lvm_g / bsa_m2 in g/m^2, from main_statistics_df.py. A patient
# has LVH when the LVMI is above the threshold of their sex, by default 115 g/m^2 for men and 95 g/m^2 for women (ASE/EACVI 2015, Lang et
# al.). Patients without an LVMI (no BSA) or sex get no class. Only CGPS1 is classified; the CGPS10 subjects get the class of their CGPS1
# scan via the links in spaghetti_plot.py.
# It reads <run folder>/statistics/statistics_patient_summary.csv, e.g. output/CGPS1_0mm/statistics/..., written by
# main_statistics_df.py, and saves one row per patient in <PROJECT_ROOT>/df/repeated_measures/CGPS1_LVH.csv.
# e.g. uv run LVH/lvh_classifier.py --threshold-men 115 --threshold-women 95
#################################################################################################################################################

import os
import sys
import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "measurements"))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))

from main_all_df import SEX_CODES  # noqa: E402
from pipeline import AORTA_EXCLUSION_MM, load_environment, run_output_dir  # noqa: E402

DATASET = "CGPS1"
INDEX_COLUMN = "lvm_index_g_m2"
THRESHOLDS_G_M2 = {"male": 115.0, "female": 95.0}
PATIENT_SUMMARY = os.path.join("statistics", "statistics_patient_summary.csv")
LVH_FOLDER = os.path.join("df", "repeated_measures")
LVH_FILE = "CGPS1_LVH.csv"


def classify_lvh(patients: pd.DataFrame, thresholds: dict[str, float] | None = None) -> pd.DataFrame:
    """Classify each patient as LVH when the LV mass index is above the threshold of their sex.

    Args:
        patients: One row per patient with ``patient_id``, ``sex`` (0 = man, 1 = woman) and ``lvm_index_g_m2``.
        thresholds: Sex (``male``, ``female``) to the LV mass index in g/m^2 it must be above for LVH
            (default: ``THRESHOLDS_G_M2``).

    Returns:
        One row per patient with ``patient_id``, ``sex``, ``lvm_index_g_m2`` and ``LVH`` (``True``/``False``, missing
        if the patient has no LV mass index or sex).
    """
    thresholds = THRESHOLDS_G_M2 if thresholds is None else thresholds
    table = patients[["patient_id", "sex", INDEX_COLUMN]].drop_duplicates("patient_id").reset_index(drop=True)
    threshold = table["sex"].map({SEX_CODES[sex]: value for sex, value in thresholds.items()})
    known = table[INDEX_COLUMN].notna() & threshold.notna()
    table["LVH"] = pd.Series(pd.NA, index=table.index, dtype="boolean")
    table.loc[known, "LVH"] = table.loc[known, INDEX_COLUMN] > threshold[known]
    return table


if __name__ == "__main__":
    root, _ = load_environment()

    parser = argparse.ArgumentParser(description="Classify the CGPS1 patients as LVH from the LV mass index.")
    parser.add_argument(
        "--threshold-men",
        type=float,
        default=THRESHOLDS_G_M2["male"],
        help=f"LVH when a man's LV mass index (g/m^2) is above this (default: {THRESHOLDS_G_M2['male']}).",
    )
    parser.add_argument(
        "--threshold-women",
        type=float,
        default=THRESHOLDS_G_M2["female"],
        help=f"LVH when a woman's LV mass index (g/m^2) is above this " f"(default: {THRESHOLDS_G_M2['female']}).",
    )
    parser.add_argument(
        "--aorta-exclusion-mm",
        type=float,
        default=AORTA_EXCLUSION_MM,
        help=f"Aortic exclusion distance of the run (default: {AORTA_EXCLUSION_MM}).",
    )
    parser.add_argument(
        "--output-dir", default=None, help="Parent of the run folders (default: <PROJECT_ROOT>/output)."
    )
    args = parser.parse_args()

    summary_csv = Path(run_output_dir(root, DATASET, args.aorta_exclusion_mm, args.output_dir)) / PATIENT_SUMMARY
    if not summary_csv.is_file():
        raise SystemExit(f"Patient summary not found: {summary_csv}\nRun main_statistics_df.py for {DATASET} first.")
    print(f"{DATASET}: {summary_csv}")
    summary = pd.read_csv(summary_csv, dtype={"patient_id": str})
    if INDEX_COLUMN not in summary.columns:
        raise SystemExit(
            f"No {INDEX_COLUMN} in {summary_csv}.\n"
            f"Run measurements/main_statistics_df.py --dataset {DATASET} again to add it."
        )

    thresholds = {"male": args.threshold_men, "female": args.threshold_women}
    table = classify_lvh(summary, thresholds)
    for sex, code in SEX_CODES.items():
        counts = table.loc[table["sex"] == code, "LVH"].value_counts()
        print(
            f"{sex.capitalize()} (LVMI > {thresholds[sex]:g} g/m^2): LVH {counts.get(True, 0)}, "
            f"no LVH {counts.get(False, 0)}"
        )
    print(f"Unknown (no LV mass index or sex): {table['LVH'].isna().sum()}")

    output_folder = Path(root) / LVH_FOLDER
    output_folder.mkdir(parents=True, exist_ok=True)
    table_path = output_folder / LVH_FILE
    table.to_csv(table_path, index=False)
    print(f"Table saved to: {table_path}")
