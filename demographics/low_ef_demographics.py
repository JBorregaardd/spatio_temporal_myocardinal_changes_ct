#################################################################################################################################################
# This script describes the demographics (sex, age, weight and height) of the linked cohort at CGPS10 before and after removing the
# subjects flagged as low EF by cfa/apply_ef_calibration.py, to see whether the removal changes the cohort.
# The cohort before removal is every link in df/CGPS1_CGPS10_links.csv (when it has the <dataset>_status columns, only links with both
# scans done) plus the links in df/CGPS1_CGPS10_links_low_ef.csv, so it is the same whether or not the low-EF links were already removed
# with clean_links.py. The cohort after removal leaves out the low-EF links. The demographics come from the metadata file
# (META_DATA_FILE, must be the CGPS10 one: height and weight) and the translation table (TRANSLATION_DATA_FILE: sex and age at CGPS10)
# via measurements/BSA.py, not from the patient summary, whose low-EF subjects are gone once clean_links.py has deleted their folders.
# Height and weight are missing for some subjects: every statistic uses the subjects with a value, the
# number missing is given per cohort, and whether the removed subjects miss them more often is tested with Fisher's exact test.
# Before and after share most subjects and cannot be tested against each other, so the change is given as the standardised mean
# difference (SMD, after - before; |SMD| < 0.1 is negligible), and the removed subjects are tested against the kept ones (Welch's t-test
# and Mann-Whitney U for the continuous variables, Fisher's exact test for sex); overall and per sex.
# Saves in <PROJECT_ROOT>/df/demographics/low_ef/: cohort.csv (one row per subject with low_ef and the demographics), descriptives.csv
# (n, n missing, mean, SD, median and IQR per cohort, sex group and variable), comparison.csv (SMD and removed vs kept tests), table1.csv
# (formatted Table 1) and demographics.png (box plots per cohort and sex, share of women per cohort; * marks a removed group that
# differs from the kept subjects: Mann-Whitney per sex, Fisher for the share of women).
# e.g. uv run demographics/low_ef_demographics.py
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

from apply_ef_calibration import EF_COLOR, GREY, LINKS_FILE, LOW_COLOR, LOW_EF_LINKS_FILE, TEXT_COLOR  # noqa: E402
from apply_ef_calibration import normalize_id  # noqa: E402
from BSA import TRANSLATION_ID_COLUMNS, load_metadata_file  # noqa: E402
from low_ef_groups import compare, describe, holm  # noqa: E402
from main_statistics_df import load_demographics  # noqa: E402
from pipeline import load_environment  # noqa: E402

DATASET = "CGPS10"
DATASETS = ("CGPS1", "CGPS10")
OUTPUT_DIR = Path("df", "demographics", "low_ef")
VARIABLES = {"age": "Age (years)", "weight_kg": "Weight (kg)", "height_cm": "Height (cm)"}
OUTLIER_IQR = 3.0
SIGNIFICANCE = ((0.001, "***"), (0.01, "**"), (0.05, "*"))
COHORTS = {"before": "Before removal", "after": "After removal", "removed": "Low EF (removed)"}
COHORT_COLORS = {"before": GREY, "after": EF_COLOR, "removed": LOW_COLOR}
SEXES = {"all": None, "men": 0, "women": 1}


def cohort_links(links: pd.DataFrame, low_ef: pd.DataFrame) -> pd.DataFrame:
    """The links of the cohort before removal, each with whether it is a low-EF link.

    Args:
        links: Links table with the ``CGPS1`` and ``CGPS10`` ids, optionally with ``<dataset>_status`` columns.
        low_ef: Low-EF links of ``apply_ef_calibration.py`` with the ``CGPS1`` and ``CGPS10`` ids.

    Returns:
        One row per CGPS10 subject with ``CGPS1``, ``CGPS10``, ``key`` (normalised CGPS10 id) and ``low_ef``.
    """
    status_columns = [f"{dataset}_status" for dataset in DATASETS]
    if all(column in links.columns for column in status_columns):
        links = links[(links[status_columns] == "done").all(axis=1)]
    table = pd.concat([links[list(DATASETS)], low_ef[list(DATASETS)]], ignore_index=True)
    table = table.dropna(subset=["CGPS10"]).astype(str)
    table["key"] = table["CGPS10"].map(normalize_id)
    table = table.drop_duplicates(subset="key").reset_index(drop=True)
    table["low_ef"] = table["key"].isin(set(low_ef["CGPS10"].astype(str).map(normalize_id)))
    return table


def load_cohort(links: pd.DataFrame, low_ef: pd.DataFrame, demographics: pd.DataFrame) -> pd.DataFrame:
    """The cohort before removal with the demographics of every subject.

    Args:
        links: Links table, see ``cohort_links``.
        low_ef: Low-EF links, see ``cohort_links``.
        demographics: Output of ``load_demographics`` with ``patient_id`` and the columns of ``VARIABLES`` and ``sex``.

    Returns:
        One row per subject with the output of ``cohort_links``, ``sex`` and the columns of ``VARIABLES``; subjects
        without demographics have NaN.
    """
    demographics = demographics.copy()
    demographics["key"] = demographics["patient_id"].map(normalize_id)
    demographics = demographics.drop(columns="patient_id").drop_duplicates(subset="key")
    table = cohort_links(links, low_ef).merge(demographics, on="key", how="left")
    for column in VARIABLES:
        table[column] = pd.to_numeric(table[column], errors="coerce").astype(float)
    table["sex"] = pd.to_numeric(table["sex"], errors="coerce").astype(float)
    return table


def cohort(table: pd.DataFrame, name: str) -> pd.DataFrame:
    """The subjects of one cohort.

    Args:
        table: Output of ``load_cohort``.
        name: ``before`` (all), ``after`` (without low EF) or ``removed`` (low EF only).

    Returns:
        The rows of the cohort.
    """
    if name == "after":
        return table[~table["low_ef"]]
    if name == "removed":
        return table[table["low_ef"]]
    return table


def by_sex(table: pd.DataFrame, sex: str) -> pd.DataFrame:
    """The subjects of one sex group (``all``, ``men`` or ``women``)."""
    code = SEXES[sex]
    return table if code is None else table[table["sex"] == code]


def descriptives(table: pd.DataFrame) -> pd.DataFrame:
    """n, n missing, mean, SD, median and quartiles per cohort, sex group and variable, and the share of women.

    Args:
        table: Output of ``load_cohort``.

    Returns:
        One row per cohort, sex group and variable (``women`` gives n women in ``n_women`` and their share in
        ``percent_women``, only for the sex group ``all``).
    """
    rows = []
    for name in COHORTS:
        subjects = cohort(table, name)
        known = subjects["sex"].dropna()
        rows.append(
            {
                "cohort": name,
                "subjects": "all",
                "variable": "women",
                "n": len(known),
                "n_missing": len(subjects) - len(known),
                "n_women": int((known == 1).sum()),
                "percent_women": 100 * (known == 1).mean() if len(known) else np.nan,
            }
        )
        for sex in SEXES:
            group = by_sex(subjects, sex)
            for column in VARIABLES:
                rows.append(
                    {
                        "cohort": name,
                        "subjects": sex,
                        "variable": column,
                        **describe(group[column]),
                        "n_missing": int(group[column].isna().sum()),
                    }
                )
    return pd.DataFrame(rows)


def smd(before: pd.Series, after: pd.Series) -> float:
    """Standardised mean difference (after - before) / sqrt((SD before² + SD after²) / 2) of a variable.

    Args:
        before: Values before removal.
        after: Values after removal.

    Returns:
        The SMD; NaN when a cohort has fewer than two values or both SDs are 0.
    """
    before, after = before.dropna().astype(float), after.dropna().astype(float)
    if len(before) < 2 or len(after) < 2:
        return np.nan
    pooled = np.sqrt((before.var() + after.var()) / 2)
    return (after.mean() - before.mean()) / pooled if pooled > 0 else np.nan


def proportion_smd(before: pd.Series, after: pd.Series) -> float:
    """Standardised difference (after - before) of a share, e.g. of women, from two 0/1 series."""
    before, after = before.dropna(), after.dropna()
    if before.empty or after.empty:
        return np.nan
    p_before, p_after = before.mean(), after.mean()
    pooled = np.sqrt((p_before * (1 - p_before) + p_after * (1 - p_after)) / 2)
    return (p_after - p_before) / pooled if pooled > 0 else 0.0


def fisher(removed: pd.Series, kept: pd.Series) -> float:
    """Fisher's exact test p-value of the share of True (or 1) between the removed and kept subjects."""
    removed, kept = removed.dropna().astype(bool), kept.dropna().astype(bool)
    if removed.empty or kept.empty:
        return np.nan
    counts = [[removed.sum(), (~removed).sum()], [kept.sum(), (~kept).sum()]]
    return stats.fisher_exact(counts).pvalue


def comparison(table: pd.DataFrame) -> pd.DataFrame:
    """SMD after vs before and the tests of the removed vs kept subjects, per sex group and variable.

    Args:
        table: Output of ``load_cohort``.

    Returns:
        One row per sex group and variable with ``smd`` (after - before), the output of ``compare`` (removed - kept),
        ``p_mannwhitney_holm`` (Holm over the variables of a sex group) and ``p_missing`` (Fisher's exact test of the
        share missing); the variable ``women`` (sex group ``all``) has ``smd`` and Fisher's ``p_fisher``.
    """
    before, after, removed = (cohort(table, name) for name in COHORTS)
    rows = [
        {
            "subjects": "all",
            "variable": "women",
            "smd": proportion_smd(before["sex"], after["sex"]),
            "p_fisher": fisher(removed["sex"], after["sex"]),
            "p_missing": fisher(removed["sex"].isna(), after["sex"].isna()),
        }
    ]
    for sex in SEXES:
        block = []
        for column in VARIABLES:
            group_before, group_after, group_removed = (by_sex(part, sex) for part in (before, after, removed))
            block.append(
                {
                    "subjects": sex,
                    "variable": column,
                    "smd": smd(group_before[column], group_after[column]),
                    **compare(group_removed[column], group_after[column]),
                    "p_missing": fisher(group_removed[column].isna(), group_after[column].isna()),
                }
            )
        block = pd.DataFrame(block)
        block["p_mannwhitney_holm"] = holm(block["p_mannwhitney"])
        rows.extend(block.to_dict("records"))
    return pd.DataFrame(rows)


def format_p(p: float) -> str:
    """A p-value as text: ``<0.001``, three significant digits or empty when NaN."""
    if not np.isfinite(p):
        return ""
    return "<0.001" if p < 0.001 else f"{p:.3g}"


def table1(description: pd.DataFrame, tests: pd.DataFrame) -> pd.DataFrame:
    """The formatted Table 1: one row per sex group and variable, one column per cohort, the SMD and the p-value.

    Args:
        description: Output of ``descriptives``.
        tests: Output of ``comparison``.

    Returns:
        Columns ``subjects``, ``variable``, one per cohort (mean ± SD and median [IQR], with the number missing),
        ``SMD (after vs before)`` and ``p (removed vs kept)`` (Fisher for women, Mann-Whitney otherwise).
    """
    description = description.set_index(["cohort", "subjects", "variable"])
    tests = tests.set_index(["subjects", "variable"])
    rows = []
    for sex in SEXES:
        if sex == "all":
            cells = {}
            for name, label in COHORTS.items():
                row = description.loc[(name, "all", "women")]
                cells[label] = f"{int(row['n_women'])} ({row['percent_women']:.1f}%)" if row["n"] else "0"
            test = tests.loc[("all", "women")]
            rows.append(
                {
                    "subjects": "all",
                    "variable": "Women, n (%)",
                    **cells,
                    "SMD (after vs before)": f"{test['smd']:.3f}",
                    "p (removed vs kept)": format_p(test["p_fisher"]),
                }
            )
        for column, label in VARIABLES.items():
            cells = {}
            for name, cohort_label in COHORTS.items():
                row = description.loc[(name, sex, column)]
                if not row["n"]:
                    cells[cohort_label] = "–"
                    continue
                text = f"{row['mean']:.1f} ± {row['sd']:.1f}; {row['median']:.1f} [{row['q1']:.1f}, {row['q3']:.1f}]"
                if row["n_missing"]:
                    text += f" ({int(row['n_missing'])} missing)"
                cells[cohort_label] = text
            test = tests.loc[(sex, column)]
            rows.append(
                {
                    "subjects": sex,
                    "variable": label,
                    **cells,
                    "SMD (after vs before)": f"{test['smd']:.3f}" if np.isfinite(test["smd"]) else "",
                    "p (removed vs kept)": format_p(test["p_mannwhitney"]),
                }
            )
    header = {
        "subjects": "all",
        "variable": "N",
        **{
            label: str(int(sum(description.loc[(name, "all", "women"), ["n", "n_missing"]])))
            for name, label in COHORTS.items()
        },
        "SMD (after vs before)": "",
        "p (removed vs kept)": "",
    }
    return pd.DataFrame([header, *rows])


def stars(p: float) -> str:
    """``***``, ``**`` or ``*`` for p below 0.001, 0.01 or 0.05; empty otherwise or when NaN."""
    if not np.isfinite(p):
        return ""
    return next((mark for level, mark in SIGNIFICANCE if p < level), "")


def axis_range(values: pd.Series) -> tuple[float, float]:
    """The y range of a panel: the values within ``OUTLIER_IQR`` IQRs of the quartiles, so outliers fall outside.

    Args:
        values: All values of the variable.

    Returns:
        The lowest and highest value inside the fences.
    """
    values = values.dropna()
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    inside = values[values.between(q1 - OUTLIER_IQR * (q3 - q1), q3 + OUTLIER_IQR * (q3 - q1))]
    return inside.min(), inside.max()


def plot(table: pd.DataFrame, tests: pd.DataFrame, path: Path) -> None:
    """Box plots of every variable per cohort, men and women side by side, and the share of women per cohort.

    Values more than ``OUTLIER_IQR`` IQRs outside the quartiles are left out of the panel (their number is in its
    title) but not out of the statistics. A star above the removed group marks a significant difference from the kept subjects (Mann-Whitney per sex,
    Fisher's exact test for the share of women).

    Args:
        table: Output of ``load_cohort``.
        tests: Output of ``comparison``.
        path: Output PNG.
    """
    fig, axes = plt.subplots(1, len(VARIABLES) + 1, figsize=(3.1 * (len(VARIABLES) + 1), 3.4))
    rng = np.random.default_rng(0)
    tests = tests.set_index(["subjects", "variable"])
    for ax, (column, label) in zip(axes, VARIABLES.items()):
        low, high = axis_range(table[column])
        for offset, sex in ((0.0, "men"), (3.4, "women")):
            for index, name in enumerate(COHORTS):
                values = by_sex(cohort(table, name), sex)[column].dropna()
                if values.empty:
                    continue
                x = offset + index
                ax.boxplot(
                    values,
                    positions=[x],
                    widths=0.65,
                    showfliers=False,
                    patch_artist=True,
                    boxprops={"facecolor": "none", "edgecolor": COHORT_COLORS[name], "linewidth": 1.1},
                    medianprops={"color": TEXT_COLOR, "linewidth": 1.4},
                    whiskerprops={"color": COHORT_COLORS[name], "linewidth": 0.9},
                    capprops={"color": COHORT_COLORS[name], "linewidth": 0.9},
                )
                ax.scatter(
                    x + rng.uniform(-0.2, 0.2, len(values)),
                    values,
                    s=5,
                    color=COHORT_COLORS[name],
                    alpha=0.7 if name == "removed" else max(0.05, min(0.35, 40 / len(values))),
                    linewidths=0,
                    zorder=3,
                )
            removed = by_sex(cohort(table, "removed"), sex)[column].dropna()
            if not removed.empty:
                ax.annotate(
                    stars(tests["p_mannwhitney"].get((sex, column), np.nan)),
                    (offset + 2, min(removed.max(), high)),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    color=TEXT_COLOR,
                )
        pad = 0.1 * (high - low) if high > low else 1.0
        ax.set_ylim(low - pad, high + pad)
        notes = []
        if missing := int(table[column].isna().sum()):
            notes.append(f"{missing} missing")
        if hidden := int((~table[column].dropna().between(low, high)).sum()):
            notes.append(f"{hidden} outlier{'s' if hidden > 1 else ''} not shown")
        ax.set_xticks([1.0, 4.4], ["Men", "Women"])
        ax.set_title("\n".join([label, ", ".join(notes)]) if notes else label, fontsize=8.5, color=TEXT_COLOR, pad=14)
    women_ax = axes[-1]
    for index, name in enumerate(COHORTS):
        known = cohort(table, name)["sex"].dropna()
        share = 100 * (known == 1).mean() if len(known) else 0.0
        women_ax.bar(index, share, width=0.65, color=COHORT_COLORS[name], alpha=0.85)
        women_ax.text(index, share, f"{share:.1f}%", ha="center", va="bottom", fontsize=7, color=TEXT_COLOR)
    removed = cohort(table, "removed")["sex"].dropna()
    women_ax.annotate(
        stars(tests["p_fisher"].get(("all", "women"), np.nan)),
        (2, 100 * (removed == 1).mean() if len(removed) else 0.0),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=11,
        color=TEXT_COLOR,
    )
    women_ax.margins(y=0.15)
    women_ax.set_xticks(range(len(COHORTS)), ["Before", "After", "Removed"])
    women_ax.set_title("Women (%)", fontsize=8.5, color=TEXT_COLOR, pad=14)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bbbbbb")
        ax.tick_params(labelsize=7.5, colors=GREY)
        ax.grid(axis="y", color="#eeeeee", linewidth=0.6)
        ax.set_axisbelow(True)
    handles = [Patch(facecolor="none", edgecolor=COHORT_COLORS[name], linewidth=1.2) for name in COHORTS]
    labels = [f"{label} (n = {len(cohort(table, name))})" for name, label in COHORTS.items()]
    fig.legend(handles, labels, loc="lower center", frameon=False, fontsize=8.5, ncol=3)
    fig.suptitle(
        f"{DATASET} demographics before and after removing low EF "
        "(* p < 0.05, ** p < 0.01, *** p < 0.001: removed vs kept)",
        x=0.01,
        ha="left",
        fontsize=10,
        color=TEXT_COLOR,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    root, _ = load_environment()

    parser = argparse.ArgumentParser(
        description="Demographics of the CGPS10 cohort before and after removing the low-EF subjects."
    )
    parser.add_argument("--links", default=None, help=f"Links table (default: <PROJECT_ROOT>/{LINKS_FILE}).")
    parser.add_argument("--low-ef", default=None, help=f"Low-EF links (default: <PROJECT_ROOT>/{LOW_EF_LINKS_FILE}).")
    parser.add_argument("--output-dir", default=None, help=f"Output folder (default: <PROJECT_ROOT>/{OUTPUT_DIR}).")
    args = parser.parse_args()

    links_path = Path(args.links) if args.links else Path(root) / LINKS_FILE
    low_ef_path = Path(args.low_ef) if args.low_ef else Path(root) / LOW_EF_LINKS_FILE
    for path, script in (
        (links_path, "LVM_thickness/main_pipeline.py and comparative_analysis/compare.py"),
        (low_ef_path, "cfa/apply_ef_calibration.py"),
    ):
        if not path.is_file():
            raise SystemExit(f"{path} not found. Run {script} first.")
    metadata_name = Path(load_metadata_file()).name
    if TRANSLATION_ID_COLUMNS[DATASET] not in metadata_name:
        print(f"WARNING: META_DATA_FILE ({metadata_name}) does not look like the {DATASET} metadata file.")

    table = load_cohort(
        pd.read_csv(links_path, dtype=str),
        pd.read_csv(low_ef_path, dtype=str),
        load_demographics(DATASET),
    )
    if not table["low_ef"].any():
        print("No low-EF subjects in the cohort; before and after are the same.")
    description = descriptives(table)
    tests = comparison(table)
    formatted = table1(description, tests)

    output_dir = Path(args.output_dir) if args.output_dir else Path(root) / OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    table.drop(columns="key").to_csv(output_dir / "cohort.csv", index=False)
    description.to_csv(output_dir / "descriptives.csv", index=False)
    tests.to_csv(output_dir / "comparison.csv", index=False)
    formatted.to_csv(output_dir / "table1.csv", index=False)
    plot(table, tests, output_dir / "demographics.png")

    print(
        f"{len(table)} subjects before removal, {int(table['low_ef'].sum())} low EF removed, "
        f"{int((~table['low_ef']).sum())} after"
    )
    no_demographics = table[list(VARIABLES)].isna().all(axis=1) & table["sex"].isna()
    if no_demographics.any():
        print(f"{int(no_demographics.sum())} subjects not in the metadata or translation table")
    print(
        "Missing per variable (before removal): "
        + ", ".join(f"{column} {int(table[column].isna().sum())}" for column in ["sex", *VARIABLES])
    )
    print()
    print(formatted.to_string(index=False))
    print(f"\nSaved in {output_dir}")
