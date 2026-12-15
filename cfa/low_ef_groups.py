#################################################################################################################################################
# This script compares the CGPS10 subjects flagged as low EF by cfa/apply_ef_calibration.py with the rest (normal EF): demographics, wall
# thickness (average, maximum segment median, MadWT, SLR), LV myocardial volume and mass (also indexed to BSA), LV volumes, sphericity
# and EF.
# The groups come from <PROJECT_ROOT>/df/cfa/<dataset>_ef/ef.csv (low_ef) and the measurements from the dataset's patient summary of
# measurements/main_statistics_df.py, matched on patient_id.
# Per measurement and group it gives n, mean ± SD and median [IQR], the difference of the means (low - normal) with a 95% CI (Welch),
# Cohen's d, the p-values of Welch's t-test and the Mann-Whitney U test and the Holm-adjusted Mann-Whitney p-values; overall and per
# sex, as most LV measurements differ between men and women. The share of women is compared with Fisher's exact test.
# Saves in <PROJECT_ROOT>/df/cfa/<dataset>_ef/groups/: group_comparison.csv (one row per group of subjects (all, men, women) and
# measurement) and group_comparison.png (one panel per measurement: box plot and points of each EF group, men and women side by side).
# e.g. uv run cfa/low_ef_groups.py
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
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "measurements"))
sys.path.insert(0, os.path.join(REPO_ROOT, "cfa"))

from apply_ef_calibration import EF_COLOR, GREY, LOW_COLOR, MODEL, SUMMARY_FILE, TEXT_COLOR, normalize_id  # noqa: E402
from pipeline import load_environment, run_output_dir  # noqa: E402
from volume_curves import OUTPUT_FOLDER  # noqa: E402

MEASUREMENTS = {
    "age": "Age (years)",
    "bsa_m2": "BSA (m²)",
    f"ef_{MODEL}": r"Corrected EF, $EF_{corr}$ (%)",
    "lvm_average_thickness_mm": "Average wall thickness (mm)",
    "lvm_max_thickness_mm": "Max segment median thickness (mm)",
    "MadWT_mm": "MadWT (mm)",
    "SLR": "Septal-lateral ratio",
    "lvm_volume_ml": "LV myocardium volume (mL)",
    "lvm_g": "LV mass (g)",
    "lvm_index_g_m2": "LV mass index (g/m²)",
    "lv_blood_pool_volume_ml": "LV volume, best phase (mL)",
    "LVDVI": "LV volume index (mL/m²)",
    "lv_esv_ml": "LV end-systolic volume (mL)",
    "Sphericity_index": "Sphericity index",
}
GROUPS = {"normal": "Normal EF", "low": "Low EF"}
SEXES = {"all": None, "men": 0, "women": 1}


def load_groups(ef_path: Path, summary_path: Path) -> pd.DataFrame:
    """The subjects of ``ef.csv`` with their EF group and all measurements of the patient summary.

    Args:
        ef_path: ``ef.csv`` of ``apply_ef_calibration.py``.
        summary_path: Patient summary of ``main_statistics_df.py``.

    Returns:
        One row per subject with ``group`` (``low`` or ``normal``), ``sex``, ``lvm_index_g_m2`` and the columns of
        ``MEASUREMENTS``.
    """
    ef = pd.read_csv(ef_path, dtype={"patient_id": str})
    summary = pd.read_csv(summary_path, dtype={"patient_id": str})
    ef["key"] = ef["patient_id"].map(normalize_id)
    summary["key"] = summary["patient_id"].map(normalize_id)
    summary = summary.drop(columns=[column for column in summary.columns if column in ef.columns and column != "key"])
    table = ef.merge(summary, on="key", how="left")
    table["group"] = np.where(table["low_ef"].astype(bool), "low", "normal")
    table["lvm_index_g_m2"] = table["lvm_g"] / table["bsa_m2"]
    return table


def describe(values: pd.Series) -> dict[str, float]:
    """n, mean, SD, median and quartiles of one group.

    Args:
        values: Measurement of the subjects of the group.

    Returns:
        ``n``, ``mean``, ``sd``, ``median``, ``q1`` and ``q3``.
    """
    values = values.dropna()
    return {
        "n": len(values),
        "mean": values.mean(),
        "sd": values.std(),
        "median": values.median(),
        "q1": values.quantile(0.25),
        "q3": values.quantile(0.75),
    }


def compare(low: pd.Series, normal: pd.Series) -> dict[str, float]:
    """Difference between the low and normal EF group of one measurement.

    Args:
        low: Measurement of the low-EF subjects.
        normal: Measurement of the normal-EF subjects.

    Returns:
        ``diff`` (mean low - mean normal), ``ci_low``, ``ci_high`` (95% CI, Welch), ``cohens_d`` (pooled SD),
        ``p_welch`` and ``p_mannwhitney``; NaN when a group has fewer than two values.
    """
    low, normal = low.dropna().to_numpy(dtype=float), normal.dropna().to_numpy(dtype=float)
    if len(low) < 2 or len(normal) < 2:
        return dict.fromkeys(("diff", "ci_low", "ci_high", "cohens_d", "p_welch", "p_mannwhitney"), np.nan)
    diff = low.mean() - normal.mean()
    var_low, var_normal = low.var(ddof=1) / len(low), normal.var(ddof=1) / len(normal)
    se = np.sqrt(var_low + var_normal)
    dof = se**4 / (var_low**2 / (len(low) - 1) + var_normal**2 / (len(normal) - 1))
    margin = stats.t.ppf(0.975, dof) * se
    pooled = np.sqrt(
        ((len(low) - 1) * low.var(ddof=1) + (len(normal) - 1) * normal.var(ddof=1)) / (len(low) + len(normal) - 2)
    )
    return {
        "diff": diff,
        "ci_low": diff - margin,
        "ci_high": diff + margin,
        "cohens_d": diff / pooled if pooled > 0 else np.nan,
        "p_welch": stats.ttest_ind(low, normal, equal_var=False).pvalue,
        "p_mannwhitney": stats.mannwhitneyu(low, normal).pvalue,
    }


def holm(p_values: pd.Series) -> pd.Series:
    """Holm-adjusted p-values.

    Args:
        p_values: p-values of one family of tests; NaN values are left out.

    Returns:
        The adjusted p-values, with the index of ``p_values``.
    """
    valid = p_values.dropna().sort_values()
    m = len(valid)
    adjusted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * valid.to_numpy()))
    return pd.Series(adjusted, index=valid.index).reindex(p_values.index)


def comparison_table(table: pd.DataFrame) -> pd.DataFrame:
    """Statistics of every measurement per EF group, overall and per sex.

    Args:
        table: Output of ``load_groups``.

    Returns:
        One row per subject group (``all``, ``men``, ``women``) and measurement with the output of ``describe`` per EF
        group (prefix ``low_`` and ``normal_``), the output of ``compare`` and ``p_mannwhitney_holm`` (Holm over the
        measurements of the subject group).
    """
    rows = []
    for sex, code in SEXES.items():
        subjects = table if code is None else table[table["sex"] == code]
        if subjects.empty:
            continue
        low, normal = subjects[subjects["group"] == "low"], subjects[subjects["group"] == "normal"]
        block = []
        for column, label in MEASUREMENTS.items():
            if column not in subjects.columns:
                continue
            block.append(
                {
                    "subjects": sex,
                    "measurement": column,
                    "label": label,
                    **{f"low_{key}": value for key, value in describe(low[column]).items()},
                    **{f"normal_{key}": value for key, value in describe(normal[column]).items()},
                    **compare(low[column], normal[column]),
                }
            )
        block = pd.DataFrame(block)
        block["p_mannwhitney_holm"] = holm(block["p_mannwhitney"])
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


def sex_table(table: pd.DataFrame) -> str:
    """Number of women per EF group and Fisher's exact test.

    Args:
        table: Output of ``load_groups``.

    Returns:
        One line of text.
    """
    counts = pd.crosstab(table["group"], table["sex"]).reindex(index=list(GROUPS), columns=[0, 1], fill_value=0)
    p = stats.fisher_exact(counts.to_numpy()).pvalue
    parts = [
        f"{GROUPS[group]}: {counts.loc[group, 1]} of {counts.loc[group].sum()} women "
        f"({100 * counts.loc[group, 1] / max(counts.loc[group].sum(), 1):.0f}%)"
        for group in GROUPS
    ]
    return f"{'; '.join(parts)}; Fisher p = {p:.3g}"


def plot(table: pd.DataFrame, comparison: pd.DataFrame, dataset: str, path: Path) -> None:
    """Box plot and points of every measurement per EF group, men and women side by side.

    Args:
        table: Output of ``load_groups``.
        comparison: Output of ``comparison_table``.
        dataset: Dataset name for the title.
        path: Output PNG.
    """
    columns = [column for column in MEASUREMENTS if column in table.columns]
    n_cols = 4
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 2.6 * n_rows))
    rng = np.random.default_rng(0)
    colors = {"normal": EF_COLOR, "low": LOW_COLOR}
    positions = {("men", "normal"): 0.0, ("men", "low"): 0.8, ("women", "normal"): 2.0, ("women", "low"): 2.8}
    p_values = comparison.set_index(["subjects", "measurement"])["p_mannwhitney_holm"]
    for ax, column in zip(axes.flat, columns):
        for sex in ("men", "women"):
            for group in GROUPS:
                values = table.loc[(table["sex"] == SEXES[sex]) & (table["group"] == group), column].dropna()
                if values.empty:
                    continue
                x = positions[(sex, group)]
                ax.boxplot(
                    values,
                    positions=[x],
                    widths=0.6,
                    showfliers=False,
                    patch_artist=True,
                    boxprops={"facecolor": "none", "edgecolor": GREY, "linewidth": 0.9},
                    medianprops={"color": TEXT_COLOR, "linewidth": 1.4},
                    whiskerprops={"color": GREY, "linewidth": 0.9},
                    capprops={"color": GREY, "linewidth": 0.9},
                )
                alpha = 0.7 if group == "low" else max(0.08, min(0.4, 40 / len(values)))
                ax.scatter(
                    x + rng.uniform(-0.2, 0.2, len(values)),
                    values,
                    s=6,
                    color=colors[group],
                    alpha=alpha,
                    linewidths=0,
                    zorder=3,
                )
            p = p_values.get((sex, column), np.nan)
            if np.isfinite(p):
                ax.text(
                    np.mean([positions[(sex, group)] for group in GROUPS]),
                    1.0,
                    f"p = {p:.2g}" if p >= 0.001 else "p < 0.001",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color=TEXT_COLOR,
                )
        ax.set_xticks([0.4, 2.4], ["Men", "Women"])
        ax.set_title(MEASUREMENTS[column], fontsize=8.5, color=TEXT_COLOR, pad=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bbbbbb")
        ax.tick_params(labelsize=7.5, colors=GREY)
        ax.grid(axis="y", color="#eeeeee", linewidth=0.6)
        ax.set_axisbelow(True)
    for ax in axes.flat[len(columns) :]:
        ax.set_visible(False)
    counts = table["group"].value_counts()
    handles = [Patch(facecolor=colors[group], alpha=0.75) for group in GROUPS]
    labels = [f"{GROUPS[group]} (n = {counts.get(group, 0)})" for group in GROUPS]
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9, ncol=2)
    fig.suptitle(
        f"{dataset}: low vs normal EF (box: median and IQR; p: Mann-Whitney, Holm-adjusted per sex)",
        x=0.01,
        ha="left",
        fontsize=10,
        color=TEXT_COLOR,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    root, _ = load_environment()

    parser = argparse.ArgumentParser(
        description="Compare the low-EF and normal-EF subjects of apply_ef_calibration.py."
    )
    parser.add_argument(
        "--dataset", default="CGPS10", help="Dataset of the EF table and patient summary (default: CGPS10)."
    )
    parser.add_argument(
        "--aorta-exclusion-mm", type=float, default=0.0, help="Run of the patient summary (default: 0)."
    )
    parser.add_argument("--summary", default=None, help="Patient summary CSV (default: from the dataset's run folder).")
    args = parser.parse_args()

    ef_dir = Path(root) / OUTPUT_FOLDER / f"{args.dataset}_ef"
    ef_path = ef_dir / "ef.csv"
    summary_path = (
        Path(args.summary)
        if args.summary
        else Path(run_output_dir(root, args.dataset, args.aorta_exclusion_mm, None)) / SUMMARY_FILE
    )
    for path, script in (
        (ef_path, "cfa/apply_ef_calibration.py"),
        (summary_path, "measurements/main_statistics_df.py"),
    ):
        if not path.is_file():
            raise SystemExit(f"{path} not found. Run {script} first.")

    table = load_groups(ef_path, summary_path)
    if table["group"].nunique() < 2:
        raise SystemExit("Only one EF group; nothing to compare.")
    comparison = comparison_table(table)

    output_dir = ef_dir / "groups"
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_dir / "group_comparison.csv", index=False)
    plot(table, comparison, args.dataset, output_dir / "group_comparison.png")

    print(
        f"{len(table)} subjects: {(table['group'] == 'low').sum()} low EF, {(table['group'] == 'normal').sum()} normal"
    )
    if "sex" in table.columns:
        print(sex_table(table))
    for subjects, block in comparison.groupby("subjects", sort=False):
        print(f"\n{subjects}:")
        view = pd.DataFrame(
            {
                "measurement": block["measurement"],
                "low": [f"{m:.1f} ± {s:.1f} (n {n})" for m, s, n in block[["low_mean", "low_sd", "low_n"]].to_numpy()],
                "normal": [
                    f"{m:.1f} ± {s:.1f} (n {n})"
                    for m, s, n in block[["normal_mean", "normal_sd", "normal_n"]].to_numpy()
                ],
                "diff [95% CI]": [
                    f"{d:+.2f} [{lo:.2f}, {hi:.2f}]" for d, lo, hi in block[["diff", "ci_low", "ci_high"]].to_numpy()
                ],
                "d": block["cohens_d"].round(2),
                "p MW (Holm)": block["p_mannwhitney_holm"].map(lambda p: f"{p:.3g}"),
            }
        )
        print(view.to_string(index=False))
    print(f"\nSaved in {output_dir}")
