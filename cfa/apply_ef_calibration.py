#################################################################################################################################################
# This script applies our CFA-2 EF conversion (the volumes_plus model of cfa/ef_calibration.py) to the CGPS10 subjects and flags those
# whose corrected EF is below the low-EF cutoff.
# volumes_plus: EDV = a + b * V_best + c * best phase % R-R + d * LV myocardium volume, ESV = e + f * V_es + g * ES phase % R-R and
# EF = (EDV - ESV) / EDV. V_best, V_es and the myocardium volume come from the CGPS10 patient summary of main_statistics_df.py
# (lv_blood_pool_volume_ml, lv_esv_ml, lvm_volume_ml), the % R-R of the ED (best phase) and ES scans from df/cfa/scan_phases.csv
# (scan_phases.py), matched on patient_id, and the coefficients from df/cfa/ef_calibration_own/coefficients.csv.
# The cutoff is by default the EF threshold (50%) plus the lower limit of agreement of volumes_plus in CFA-2 (performance.csv, about
# 50 - 6.3 = 43.7%): a subject below it has a true EF below the threshold with about 97.5% probability (one-sided).
# Saves in <PROJECT_ROOT>/df/cfa/<dataset>_ef/: ef.csv (one row per subject with the inputs, the proxy, paper and volumes_plus EF, the
# predicted EDV and ESV and low_ef) and summary.csv (distribution of each EF, number flagged overall and per sex).
# e.g. uv run cfa/apply_ef_calibration.py
#      uv run cfa/apply_ef_calibration.py --cutoff 42.5
#################################################################################################################################################

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "measurements"))
sys.path.insert(0, os.path.join(REPO_ROOT, "cfa"))

from ef_calibration import EDV_FEATURES, RESULT_FOLDER, SCAN_PHASES_FILE, predict  # noqa: E402
from pipeline import load_environment, run_output_dir  # noqa: E402
from volume_curves import OUTPUT_FOLDER  # noqa: E402

MODEL = "volumes_plus"
EF_THRESHOLD = 50.0
SUMMARY_FILE = Path("statistics", "statistics_patient_summary.csv")
TERMS = [
    "edv_intercept",
    *(f"edv_{feature.removesuffix('_ml')}" for feature in EDV_FEATURES),
    "esv_intercept",
    "esv_v_es",
    "esv_es_phase_pct",
]


def normalize_id(value: object) -> str:
    """Patient id as a comparable string: stripped, and without leading zeros if it is a number (``0730`` -> ``730``)."""
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return (text.lstrip("0") or "0") if text.isdigit() else text


def load_coefficients(path: Path) -> np.ndarray:
    """The volumes_plus coefficients of ``ef_calibration.py``, in the order ``predict`` uses.

    Args:
        path: ``coefficients.csv`` of ``ef_calibration.py``.

    Returns:
        The estimates of ``TERMS``.

    Raises:
        ValueError: If the file does not hold exactly these terms (e.g. an older run with the LA volume).
    """
    table = pd.read_csv(path)
    rows = table[table["model"] == MODEL].set_index("term")["estimate"]
    if list(rows.index) != TERMS:
        raise ValueError(f"{path} has the {MODEL} terms {list(rows.index)}, expected {TERMS}; rerun ef_calibration.py.")
    return rows.to_numpy(dtype=float)


def scan_percent(phases: pd.DataFrame, group: str) -> pd.Series:
    """Point in the R-R interval of each patient's scan of one group, indexed by the normalized patient id.

    Args:
        phases: Table from ``scan_phases.py``.
        group: ``ED`` or ``ES``.

    Returns:
        ``rr_percent`` of the first scan with one per patient.
    """
    rows = phases[(phases["group"] == group) & phases["rr_percent"].notna() & phases["patient_id"].notna()]
    rows = rows.assign(key=rows["patient_id"].map(normalize_id)).drop_duplicates("key")
    return rows.set_index("key")["rr_percent"].astype(float)


def cgps10_table(summary: pd.DataFrame, phases: pd.DataFrame) -> pd.DataFrame:
    """The model inputs of each subject.

    Args:
        summary: Patient summary of ``main_statistics_df.py`` with ``lv_blood_pool_volume_ml``, ``lv_esv_ml``,
            ``lvm_volume_ml`` and ``ejection_fraction_mid_diastolic``.
        phases: Table from ``scan_phases.py`` with ``group``, ``patient_id`` and ``rr_percent``.

    Returns:
        ``summary`` with ``v_best_ml``, ``v_es_ml``, ``lvm_best_ml``, ``best_phase_pct`` and ``es_phase_pct`` (missing
        when the scan is not in ``phases``) and ``ef_proxy``.
    """
    keys = summary["patient_id"].map(normalize_id)
    return summary.assign(
        v_best_ml=summary["lv_blood_pool_volume_ml"],
        v_es_ml=summary["lv_esv_ml"],
        lvm_best_ml=summary["lvm_volume_ml"],
        best_phase_pct=keys.map(scan_percent(phases, "ED")).to_numpy(),
        es_phase_pct=keys.map(scan_percent(phases, "ES")).to_numpy(),
        ef_proxy=summary["ejection_fraction_mid_diastolic"],
    )


def apply_model(table: pd.DataFrame, coefficients: np.ndarray, cutoff: float) -> pd.DataFrame:
    """Corrected EF of each subject with all inputs and the low-EF flag.

    Args:
        table: Output of ``cgps10_table``.
        coefficients: Output of ``load_coefficients``.
        cutoff: Corrected EF (%) below which a subject is flagged.

    Returns:
        The subjects with all inputs, with ``ef_paper``, ``ef_volumes_plus``, ``edv_pred_ml``, ``esv_pred_ml`` and
        ``low_ef``.
    """
    inputs = ["v_es_ml", "es_phase_pct", "ef_proxy", *EDV_FEATURES]
    table = table.dropna(subset=inputs).copy()
    n_edv = 1 + len(EDV_FEATURES)
    table["edv_pred_ml"] = coefficients[0] + table[list(EDV_FEATURES)].to_numpy() @ coefficients[1:n_edv]
    esv = coefficients[n_edv:]
    table["esv_pred_ml"] = esv[0] + esv[1] * table["v_es_ml"] + esv[2] * table["es_phase_pct"]
    table["ef_paper"] = predict("paper", {}, table)
    table[f"ef_{MODEL}"] = predict(MODEL, {MODEL: coefficients}, table)
    table["low_ef"] = table[f"ef_{MODEL}"] < cutoff
    return table


def summarize(table: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """Distribution of the proxy, paper and volumes_plus EF and the number below the cutoff, overall and per sex.

    Args:
        table: Output of ``apply_model``.
        cutoff: Low-EF cutoff (%).

    Returns:
        One row per group (all, men, women) and EF with ``n``, ``mean``, ``sd``, ``p5``, ``median``, ``p95``,
        ``n_below_cutoff`` and ``pct_below_cutoff``.
    """
    groups = {"all": table}
    if "sex" in table.columns:
        groups |= {"men": table[table["sex"] == 0], "women": table[table["sex"] == 1]}
    rows = []
    for group, rows_in in groups.items():
        for column in ("ef_proxy", "ef_paper", f"ef_{MODEL}"):
            values = rows_in[column]
            below = int((values < cutoff).sum())
            rows.append(
                {
                    "group": group,
                    "ef": column,
                    "n": len(values),
                    "mean": values.mean(),
                    "sd": values.std(),
                    "p5": values.quantile(0.05),
                    "median": values.median(),
                    "p95": values.quantile(0.95),
                    "n_below_cutoff": below,
                    "pct_below_cutoff": 100 * below / len(values) if len(values) else np.nan,
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    root, _ = load_environment()

    parser = argparse.ArgumentParser(description="Apply the CFA-2 volumes_plus EF conversion to CGPS10.")
    parser.add_argument("--dataset", default="CGPS10", help="Dataset of the patient summary (default: CGPS10).")
    parser.add_argument(
        "--aorta-exclusion-mm", type=float, default=0.0, help="Run of the patient summary (default: 0)."
    )
    parser.add_argument("--summary", default=None, help="Patient summary CSV (default: from the dataset's run folder).")
    parser.add_argument("--es-timing", default="own", help="ef_calibration.py run to use (default: own).")
    parser.add_argument(
        "--scan-phases", default=None, help=f"scan_phases.py output (default: df/cfa/{SCAN_PHASES_FILE})."
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=None,
        help=f"Low-EF cutoff (%%) (default: {EF_THRESHOLD:g} + the lower limit of agreement of {MODEL} in CFA-2).",
    )
    args = parser.parse_args()

    cfa_dir = Path(root) / OUTPUT_FOLDER
    calibration_dir = cfa_dir / f"{RESULT_FOLDER}_{args.es_timing}"
    summary_path = (
        Path(args.summary)
        if args.summary
        else Path(run_output_dir(root, args.dataset, args.aorta_exclusion_mm, None)) / SUMMARY_FILE
    )
    phases_path = Path(args.scan_phases) if args.scan_phases else cfa_dir / SCAN_PHASES_FILE
    for path, script in (
        (calibration_dir / "coefficients.csv", "cfa/ef_calibration.py"),
        (summary_path, "measurements/main_statistics_df.py"),
        (phases_path, "cfa/scan_phases.py"),
    ):
        if not path.is_file():
            raise SystemExit(f"{path} not found. Run {script} first.")

    try:
        coefficients = load_coefficients(calibration_dir / "coefficients.csv")
    except ValueError as error:
        raise SystemExit(str(error))
    if args.cutoff is None:
        performance = pd.read_csv(calibration_dir / "performance.csv").set_index("model")
        loa_low = float(performance.loc[MODEL, "loa_low"])
        cutoff = EF_THRESHOLD + loa_low
        print(f"Cutoff {cutoff:.1f}% = {EF_THRESHOLD:g} + lower limit of agreement {loa_low:.2f} of {MODEL} in CFA-2")
    else:
        cutoff = args.cutoff
        print(f"Cutoff {cutoff:.1f}%")
    print("Coefficients: " + ", ".join(f"{term} {value:.3f}" for term, value in zip(TERMS, coefficients)))

    summary = pd.read_csv(summary_path, dtype={"patient_id": str})
    table = cgps10_table(summary, pd.read_csv(phases_path, dtype={"patient_id": str}, low_memory=False))
    print(
        f"\n{len(table)} subjects: {table['ef_proxy'].notna().sum()} with an ES volume, "
        f"{table['best_phase_pct'].notna().sum()} with the ED % R-R, {table['es_phase_pct'].notna().sum()} with the ES % R-R"
    )
    result = apply_model(table, coefficients, cutoff)
    print(f"{len(result)} subjects with all inputs")
    if result.empty:
        raise SystemExit(
            "No subject has all inputs; check that the patient ids of the summary and scan_phases.csv match."
        )

    calibration = (
        pd.read_csv(calibration_dir / "predictions.csv") if (calibration_dir / "predictions.csv").is_file() else None
    )
    if calibration is not None:
        for column in ("best_phase_pct", "lvm_best_ml", "v_best_ml"):
            low, high = calibration[column].min(), calibration[column].max()
            outside = (~result[column].between(low, high)).sum()
            print(
                f"  {column}: CGPS10 {result[column].min():.1f}-{result[column].max():.1f}, CFA-2 {low:.1f}-{high:.1f}, "
                f"{outside} outside"
            )

    stats = summarize(result, cutoff)
    output_dir = cfa_dir / f"{args.dataset}_ef"
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = [
        "patient_id",
        *[column for column in ("sex", "age") if column in result.columns],
        "v_best_ml",
        "best_phase_pct",
        "lvm_best_ml",
        "v_es_ml",
        "es_phase_pct",
        "edv_pred_ml",
        "esv_pred_ml",
        "ef_proxy",
        "ef_paper",
        f"ef_{MODEL}",
        "low_ef",
    ]
    result[columns].to_csv(output_dir / "ef.csv", index=False)
    stats.to_csv(output_dir / "summary.csv", index=False)

    print(f"\nEF distribution and subjects below {cutoff:.1f}%:\n{stats.round(1).to_string(index=False)}")
    flagged = result[result["low_ef"]].sort_values(f"ef_{MODEL}")
    print(f"\n{len(flagged)} of {len(result)} subjects ({100 * len(flagged) / len(result):.1f}%) flagged as low EF:")
    print(flagged[columns[:-1]].round(1).to_string(index=False))
    print(f"\nSaved in {output_dir}")
