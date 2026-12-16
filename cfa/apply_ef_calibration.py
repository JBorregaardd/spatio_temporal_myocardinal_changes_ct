#################################################################################################################################################
# This script applies our CFA-2 EF conversion (the volumes_plus model of cfa/ef_calibration.py) to the CGPS10 subjects and flags those
# whose corrected EF is below the low-EF cutoff.
# volumes_plus: EDV = a + b * V_best + c * best phase % R-R + d * LV myocardium volume, ESV = V_es (uncorrected) and
# EF = (EDV - ESV) / EDV. V_best, V_es and the myocardium volume come from the CGPS10 patient summary of main_statistics_df.py
# (lv_blood_pool_volume_ml, lv_esv_ml, lvm_volume_ml), the % R-R of the ED (best phase) scan from df/cfa/scan_phases.csv (group ED,
# matched on patient_id) and, for the subjects not in it, from CGPS10_rr_percent in df/CGPS1_CGPS10_links.csv (compare.py); the
# coefficients from df/cfa/ef_calibration_own/coefficients.csv.
# The cutoff is by default the EF threshold (50%) plus the lower limit of agreement of volumes_plus in CFA-2 (performance.csv, about
# 50 - 7.9 = 42.1%): a subject below it has a true EF below the threshold with about 97.5% probability (one-sided). With
# --segmentation-bias the TotalSegmentator underestimation of the EF against manual segmentation is subtracted as well.
# A negative corrected EF (ES volume larger than the predicted EDV) is not a valid EF: such subjects are not flagged but handled like the
# subjects without an ES scan, i.e. left out of ef.csv, the summary, the plot and the group analyses.
# Saves in <PROJECT_ROOT>/df/cfa/<dataset>_ef/: ef.csv (one row per subject with the inputs, the proxy, paper and volumes_plus EF, the
# predicted EDV and ESV and low_ef), summary.csv (distribution of each EF, number flagged overall and per sex) and ef_cutoff.png
# (histogram of the corrected EF with the cutoff and the 50% threshold; the subjects below the cutoff are highlighted), and no_ef.csv
# (the subjects of the patient summary without a valid EF, with the reason: no ES scan, negative EF or a missing input).
# For the dataset CGPS10 it also writes <PROJECT_ROOT>/df/CGPS1_CGPS10_links_low_ef.csv: the links (CGPS1 and CGPS10 ids as in the
# links table) of the flagged subjects with the reason, to remove them with
# uv run comparative_analysis/clean_links.py --exclude df/CGPS1_CGPS10_links_low_ef.csv --dry-run (then without --dry-run).
# e.g. uv run cfa/apply_ef_calibration.py
#      uv run cfa/apply_ef_calibration.py --cutoff 32.97
#      uv run cfa/apply_ef_calibration.py --segmentation-bias 9.13   (cutoff 50 + LoA - 9.13, about 32.97%)
#################################################################################################################################################

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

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
]
LINKS_FILE = Path("df", "CGPS1_CGPS10_links.csv")
LOW_EF_LINKS_FILE = Path("df", "CGPS1_CGPS10_links_low_ef.csv")
EF_COLOR = "#257de0"
LOW_COLOR = "#d95f30"
GREY = "#666666"
TEXT_COLOR = "#191919"
BIN_WIDTH = 2.0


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


def best_phase_percent(phases: pd.DataFrame | None, links: pd.DataFrame | None) -> pd.Series:
    """Point in the R-R interval of each patient's ED (best phase) scan, indexed by the normalized patient id.

    Args:
        phases: Table from ``scan_phases.py`` with ``group``, ``patient_id`` and ``rr_percent``, or ``None``.
        links: Links table from ``compare.py`` with ``CGPS10`` and ``CGPS10_rr_percent``, or ``None``; used for the
            patients not in ``phases``.

    Returns:
        The first R-R percentage found per patient.
    """
    sources = []
    if phases is not None:
        rows = phases[(phases["group"] == "ED") & phases["rr_percent"].notna() & phases["patient_id"].notna()]
        sources.append(pd.DataFrame({"key": rows["patient_id"], "rr": rows["rr_percent"]}))
    if links is not None:
        rows = links[links["CGPS10_rr_percent"].notna() & links["CGPS10"].notna()]
        sources.append(pd.DataFrame({"key": rows["CGPS10"], "rr": rows["CGPS10_rr_percent"]}))
    if not sources:
        return pd.Series(dtype=float)
    table = pd.concat(sources, ignore_index=True)
    table = table.assign(key=table["key"].map(normalize_id)).drop_duplicates("key")
    return table.set_index("key")["rr"].astype(float)


def cgps10_table(summary: pd.DataFrame, best_phase: pd.Series) -> pd.DataFrame:
    """The model inputs of each subject.

    Args:
        summary: Patient summary of ``main_statistics_df.py`` with ``lv_blood_pool_volume_ml``, ``lv_esv_ml``,
            ``lvm_volume_ml`` and ``ejection_fraction_mid_diastolic``.
        best_phase: Output of ``best_phase_percent``.

    Returns:
        ``summary`` with ``v_best_ml``, ``v_es_ml``, ``lvm_best_ml``, ``best_phase_pct`` (missing when the patient is not
        in ``best_phase``) and ``ef_proxy``.
    """
    keys = summary["patient_id"].map(normalize_id)
    return summary.assign(
        v_best_ml=summary["lv_blood_pool_volume_ml"],
        v_es_ml=summary["lv_esv_ml"],
        lvm_best_ml=summary["lvm_volume_ml"],
        best_phase_pct=keys.map(best_phase).to_numpy(),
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
    inputs = ["v_es_ml", "ef_proxy", *EDV_FEATURES]
    table = table.dropna(subset=inputs).copy()
    table["edv_pred_ml"] = coefficients[0] + table[list(EDV_FEATURES)].to_numpy() @ coefficients[1:]
    table["esv_pred_ml"] = table["v_es_ml"]
    table["ef_paper"] = predict("paper", {}, table)
    table[f"ef_{MODEL}"] = predict(MODEL, {MODEL: coefficients}, table)
    table["low_ef"] = table[f"ef_{MODEL}"] < cutoff
    return table


def low_ef_links(result: pd.DataFrame, links: pd.DataFrame, cutoff: float) -> tuple[pd.DataFrame, list[str]]:
    """The links of the subjects flagged as low EF, in the format of ``clean_links.py --exclude``.

    Args:
        result: Output of ``apply_model`` with the valid EFs.
        links: Links table with the CGPS1 and CGPS10 ids as strings.
        cutoff: Low-EF cutoff (%).

    Returns:
        One row per link of a flagged subject with ``CGPS1``, ``CGPS10`` (as in ``links``), ``ef_volumes_plus`` and
        ``reason``, and the flagged patient ids that are in no link.
    """
    flagged = result[result["low_ef"]]
    ef = dict(zip(flagged["patient_id"].map(normalize_id), flagged[f"ef_{MODEL}"]))
    keys = links["CGPS10"].map(normalize_id)
    table = links.loc[keys.isin(ef), ["CGPS1", "CGPS10"]].copy()
    table[f"ef_{MODEL}"] = keys[keys.isin(ef)].map(ef)
    table["reason"] = [f"low EF ({value:.2f}% < {cutoff:.2f}%)" for value in table[f"ef_{MODEL}"]]
    unlinked = sorted(set(ef) - set(keys))
    return table.reset_index(drop=True), unlinked


def no_ef_table(table: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """The subjects without a valid corrected EF and why.

    Args:
        table: Output of ``cgps10_table`` (all subjects of the patient summary).
        result: Output of ``apply_model``.

    Returns:
        One row per subject without a valid EF with ``patient_id``, ``ef_volumes_plus`` (when computed) and ``reason``:
        ``no ES scan``, ``negative EF`` or ``missing <inputs>``.
    """
    computed = result.set_index("patient_id")[f"ef_{MODEL}"]
    rows = []
    for _, row in table.iterrows():
        ef = computed.get(row["patient_id"], np.nan)
        if pd.isna(row["v_es_ml"]):
            reason = "no ES scan"
        elif np.isfinite(ef) and ef < 0:
            reason = "negative EF"
        elif np.isfinite(ef):
            continue
        else:
            missing = [column for column in ("ef_proxy", *EDV_FEATURES) if pd.isna(row[column])]
            reason = f"missing {', '.join(missing)}"
        rows.append({"patient_id": row["patient_id"], f"ef_{MODEL}": ef, "reason": reason})
    return pd.DataFrame(rows, columns=["patient_id", f"ef_{MODEL}", "reason"])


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


def plot_cutoff(
    table: pd.DataFrame, cutoff: float, loa_low: float, dataset: str, path: Path, segmentation_bias: float = 0.0
) -> None:
    """Histogram of the corrected EF with the cutoff used, the CFA-2 corrected threshold and the usual 50% threshold.

    The bins are aligned on the cutoff, so every bar is either fully below it (flagged) or above it. When the cutoff is
    the CFA-2 corrected threshold (the default), the two are drawn as one line.

    Args:
        table: Output of ``apply_model``.
        cutoff: Low-EF cutoff (%) used to flag the subjects.
        loa_low: Lower limit of agreement of the model in CFA-2 (EF points, negative).
        dataset: Dataset name for the title.
        path: Output PNG.
        segmentation_bias: TotalSegmentator bias (EF points) subtracted from the CFA-2 corrected threshold to give the
            cutoff; 0 when the cutoff was not made that way.
    """
    values = table[f"ef_{MODEL}"].to_numpy(dtype=float)
    corrected = EF_THRESHOLD + loa_low
    same = abs(cutoff - corrected) < 0.005
    low = cutoff - np.ceil((cutoff - np.nanpercentile(values, 0.2)) / BIN_WIDTH) * BIN_WIDTH
    high = cutoff + np.ceil((np.nanpercentile(values, 99.8) - cutoff) / BIN_WIDTH) * BIN_WIDTH
    low = min(low, cutoff - 3 * BIN_WIDTH, corrected - 3 * BIN_WIDTH)
    high = max(high, EF_THRESHOLD + 3 * BIN_WIDTH)
    bins = np.arange(low, high + BIN_WIDTH / 2, BIN_WIDTH)
    counts = np.histogram(np.clip(values, low, high - 1e-9), bins)[0]
    below = bins[:-1] < cutoff
    n_low = int((values < cutoff).sum())

    fig, ax = plt.subplots(figsize=(6.8, 4.9))
    ax.bar(
        bins[:-1],
        counts,
        width=BIN_WIDTH,
        align="edge",
        color=np.where(below, LOW_COLOR, EF_COLOR),
        alpha=0.75,
        edgecolor="white",
        linewidth=0.6,
    )
    ymax = 1.3 * max(counts.max(), 1)
    loa_text = f"{loa_low:+.2f}".replace("-", "−")
    lines = [
        (EF_THRESHOLD, GREY, "--", 0.97, "Usual threshold for a low EF"),
        (
            corrected,
            LOW_COLOR if same else TEXT_COLOR,
            "-" if same else "-.",
            0.89,
            f"{EF_THRESHOLD:g}% + CFA-2 limit of agreement ({loa_text}%)" + (", cutoff used" if same else ""),
        ),
    ]
    if not same:
        reason = (
            f"TotalSegmentator bias (−{segmentation_bias:.2f}%), cutoff used"
            if segmentation_bias and abs(cutoff - (corrected - segmentation_bias)) < 0.005
            else "Cutoff used"
        )
        lines.append((cutoff, LOW_COLOR, "-", 0.81, reason))
    for x, color, style, height, _ in lines:
        ax.axvline(x, color=color, linewidth=1.4 if color == LOW_COLOR else 1.1, linestyle=style)
        ax.text(x, height * ymax, f" {x:.2f}%" if x != EF_THRESHOLD else f" {x:g}%", color=TEXT_COLOR, fontsize=8)

    handles = [
        Patch(facecolor=LOW_COLOR, alpha=0.75),
        Patch(facecolor=EF_COLOR, alpha=0.75),
        *(
            Line2D([], [], color=color, linewidth=1.4 if color == LOW_COLOR else 1.1, linestyle=style)
            for _, color, style, _, _ in lines
        ),
    ]
    labels = [
        f"Low EF: {n_low} ({100 * n_low / len(values):.1f}%)",
        f"Normal EF: {len(values) - n_low}",
        *(label for *_, label in lines),
    ]
    ax.legend(
        handles,
        labels,
        frameon=False,
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(0.0, -0.16),
        borderaxespad=0.0,
        handlelength=1.8,
    )
    ax.set_xlim(low, high)
    ax.set_ylim(0, ymax * 1.05)
    ax.set_xlabel(r"Corrected ejection fraction, $EF_{corr}$ (%)", fontsize=9, color=TEXT_COLOR)
    ax.set_ylabel("Subjects", fontsize=9, color=TEXT_COLOR)
    ax.set_title(
        f"{dataset}: corrected EF (n = {len(values)}, {np.nanmean(values):.1f} ± {np.nanstd(values, ddof=1):.1f}%)",
        loc="left",
        fontsize=10,
        color=TEXT_COLOR,
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(labelsize=8, colors=GREY)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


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
        "--scan-phases", default=None, help=f"scan_phases.py output (default: df/cfa/{SCAN_PHASES_FILE}, if present)."
    )
    parser.add_argument("--links", default=None, help=f"compare.py links table (default: {LINKS_FILE}, if present).")
    parser.add_argument(
        "--cutoff",
        type=float,
        default=None,
        help=f"Low-EF cutoff (%%) (default: {EF_THRESHOLD:g} + the lower limit of agreement of {MODEL} in CFA-2).",
    )
    parser.add_argument(
        "--segmentation-bias",
        type=float,
        default=0.0,
        help="EF points by which TotalSegmentator underestimates the EF against manual segmentation (e.g. 9.13); "
        "subtracted from the default cutoff (default: 0).",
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
    links_path = Path(args.links) if args.links else Path(root) / LINKS_FILE
    for path, script in (
        (calibration_dir / "coefficients.csv", "cfa/ef_calibration.py"),
        (calibration_dir / "performance.csv", "cfa/ef_calibration.py"),
        (summary_path, "measurements/main_statistics_df.py"),
    ):
        if not path.is_file():
            raise SystemExit(f"{path} not found. Run {script} first.")
    phases = pd.read_csv(phases_path, dtype={"patient_id": str}, low_memory=False) if phases_path.is_file() else None
    links = pd.read_csv(links_path, dtype={"CGPS10": str}) if links_path.is_file() else None
    if phases is None and links is None:
        raise SystemExit(f"Neither {phases_path} nor {links_path} found; run cfa/scan_phases.py or compare.py first.")
    print(f"ED % R-R from: {', '.join(str(path) for path in (phases_path, links_path) if path.is_file())}")

    try:
        coefficients = load_coefficients(calibration_dir / "coefficients.csv")
    except ValueError as error:
        raise SystemExit(str(error))
    performance = pd.read_csv(calibration_dir / "performance.csv").set_index("model")
    loa_low = float(performance.loc[MODEL, "loa_low"])
    print(
        f"CFA-2 corrected threshold {EF_THRESHOLD + loa_low:.2f}% = {EF_THRESHOLD:g} + lower limit of agreement "
        f"{loa_low:.2f} of {MODEL}"
    )
    cutoff = EF_THRESHOLD + loa_low - args.segmentation_bias if args.cutoff is None else args.cutoff
    print(f"Cutoff {cutoff:.2f}%")
    print("Coefficients: " + ", ".join(f"{term} {value:.3f}" for term, value in zip(TERMS, coefficients)))

    summary = pd.read_csv(summary_path, dtype={"patient_id": str})
    table = cgps10_table(summary, best_phase_percent(phases, links))
    print(
        f"\n{len(table)} subjects: {table['ef_proxy'].notna().sum()} with an ES volume, "
        f"{table['best_phase_pct'].notna().sum()} with the ED % R-R"
    )
    result = apply_model(table, coefficients, cutoff)
    no_ef = no_ef_table(table, result)
    result = result[result[f"ef_{MODEL}"] >= 0]
    print(f"{len(result)} subjects with a valid EF; {len(no_ef)} without:")
    print(no_ef["reason"].value_counts().to_string())
    if result.empty:
        raise SystemExit(
            "No subject has all inputs; check that the patient ids of the summary match those of the ED % R-R sources."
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
        "edv_pred_ml",
        "esv_pred_ml",
        "ef_proxy",
        "ef_paper",
        f"ef_{MODEL}",
        "low_ef",
    ]
    result[columns].to_csv(output_dir / "ef.csv", index=False)
    stats.to_csv(output_dir / "summary.csv", index=False)
    no_ef.to_csv(output_dir / "no_ef.csv", index=False)
    if args.dataset == "CGPS10" and links_path.is_file():
        all_links = pd.read_csv(links_path, dtype={"CGPS1": str, "CGPS10": str}, keep_default_na=False)
        exclude, unlinked = low_ef_links(result, all_links, cutoff)
        exclude_path = Path(root) / LOW_EF_LINKS_FILE
        exclude.to_csv(exclude_path, index=False)
        print(f"\n{len(exclude)} links of low-EF subjects written to {exclude_path}")
        if unlinked:
            print(f"  {len(unlinked)} low-EF subjects are in no link: {', '.join(unlinked)}")
        print(f"  Remove them with: uv run comparative_analysis/clean_links.py --exclude {LOW_EF_LINKS_FILE} --dry-run")
    plot_cutoff(result, cutoff, loa_low, args.dataset, output_dir / "ef_cutoff.png", args.segmentation_bias)

    print(f"\nEF distribution and subjects below {cutoff:.2f}%:\n{stats.round(1).to_string(index=False)}")
    flagged = result[result["low_ef"]].sort_values(f"ef_{MODEL}")
    print(f"\n{len(flagged)} of {len(result)} subjects ({100 * len(flagged) / len(result):.1f}%) flagged as low EF:")
    print(flagged[columns[:-1]].round(1).to_string(index=False))
    print(f"\nSaved in {output_dir}")
