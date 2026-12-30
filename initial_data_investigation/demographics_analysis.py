#################################################################################################################################################
# This script describes who the linked subjects of CGPS1 (baseline) and CGPS10 (10-year follow-up) are: sex, age, height, weight, BMI and
# BSA at each examination. The subjects are the links in df/CGPS1_CGPS10_links.csv (only those with both scans done when it has the
# <dataset>_status columns), which after clean_links.py are the subjects in the output folders.
# Sex and age come from the translation table (TRANSLATION_DATA_FILE) and height and weight from each dataset's metadata file
# (CGPS1_META_DATA_FILE, CGPS10_META_DATA_FILE) via load_demographics of measurements/main_statistics_df.py. Height and weight are missing
# for most CGPS1 subjects; nothing is imputed: every statistic uses the subjects with a value, and the number missing is given in the
# table and every figure. BMI = weight / height², BSA with the Du Bois formula. The time between the examinations (age at CGPS10 - age at
# CGPS1) is a row of the table; the number of links per sex change (men -> women, women -> men, ...) and the links
# whose sex differs are printed, and the smallest and largest value of every variable per dataset and sex.
# Saves in <PROJECT_ROOT>/reports/figures/statistical_analysis/demographics/: table1.csv (N, women and mean ± SD; median [IQR] of every variable
# per dataset, for all, men and women, with the number missing), missing.png (subjects with and without each value), distributions.png
# (box plots per sex and dataset with the number with a value and missing) and age_pyramid.png.
# e.g. uv run initial_data_investigation/demographics_analysis.py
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
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "measurements"))
sys.path.insert(0, os.path.join(REPO_ROOT, "comparative_analysis"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from BSA import id_key  # noqa: E402
from compare import LINKS_FILE  # noqa: E402
from pipeline import load_environment  # noqa: E402
from spatio_temporal_myocardinal_changes_ct.plot_style import (  # noqa: E402
    FONT_SIZE,
    MISSING_COLOR,
    PALETTE,
    SEQUENTIAL_CMAP,
    TEXT_COLOR,
    apply_style,
    light,
)

apply_style()

DATASETS = ("CGPS1", "CGPS10")
SEXES = {"all": None, "men": 0, "women": 1}
VARIABLES = {
    "age": "Age (years)",
    "height_cm": "Height (cm)",
    "weight_kg": "Weight (kg)",
    "bmi": "BMI (kg/m²)",
    "bsa_m2": "BSA (m²)",
}
PLOT_VARIABLES = ["age", "height_cm", "weight_kg", "bmi"]
MISSING_VARIABLES = {"sex": "Sex", "age": "Age", "height_cm": "Height", "weight_kg": "Weight"}
DATASET_COLORS = {"CGPS1": to_hex(SEQUENTIAL_CMAP(0.4)), "CGPS10": PALETTE[0]}
DATASET_FILLS = {"CGPS1": light(DATASET_COLORS["CGPS1"], 0.6), "CGPS10": light(DATASET_COLORS["CGPS10"], 0.3)}
OUTPUT_DIR = Path("reports", "figures", "statistical_analysis", "demographics")
OUTLIER_IQR = 3.0
AGE_BIN_YEARS = 5


def done_links(links: pd.DataFrame) -> pd.DataFrame:
    """The links whose scans are both done, when the table has the ``<dataset>_status`` columns, else all links.

    Args:
        links: Links table with the ``CGPS1`` and ``CGPS10`` ids.

    Returns:
        The links with both ids.
    """
    status_columns = [f"{dataset}_status" for dataset in DATASETS]
    if all(column in links.columns for column in status_columns):
        links = links[(links[status_columns] == "done").all(axis=1)]
    return links.dropna(subset=list(DATASETS)).reset_index(drop=True)


def subject_table(demographics: dict[str, pd.DataFrame], links: pd.DataFrame) -> pd.DataFrame:
    """One row per dataset and linked subject with the demographics and BMI.

    Subjects missing from the demographics keep their row with empty values, so they count as missing.

    Args:
        demographics: Output of ``load_demographics`` per dataset.
        links: Output of ``done_links``.

    Returns:
        Columns ``dataset``, ``patient_id``, ``key`` (``id_key``), ``sex`` (0 = man, 1 = woman) and the columns of
        ``VARIABLES``.
    """
    tables = []
    for dataset in DATASETS:
        values = demographics[dataset].assign(key=demographics[dataset]["patient_id"].map(id_key))
        values = values.drop(columns="patient_id").drop_duplicates(subset="key")
        subjects = pd.DataFrame({"patient_id": links[dataset].astype(str)}).drop_duplicates()
        subjects["key"] = subjects["patient_id"].map(id_key)
        tables.append(subjects.merge(values, on="key", how="left").assign(dataset=dataset))
    table = pd.concat(tables, ignore_index=True)
    for column in ["sex", "age", "height_cm", "weight_kg", "bsa_m2"]:
        table[column] = pd.to_numeric(table[column], errors="coerce").astype(float)
    table["bmi"] = table["weight_kg"] / (table["height_cm"] / 100) ** 2
    return table[["dataset", "patient_id", "key", "sex", *VARIABLES]]


def by_sex(table: pd.DataFrame, sex: str) -> pd.DataFrame:
    """The subjects of a sex group: ``all``, ``men`` or ``women``."""
    code = SEXES[sex]
    return table if code is None else table[table["sex"] == code]


def missing_text(values: pd.Series) -> str:
    """`` (n missing, x%)`` of a variable of a group, empty when nothing is missing."""
    missing = int(values.isna().sum())
    if not missing:
        return ""
    percent = 100 * missing / len(values)
    return f" ({missing} missing, {'<1' if percent < 1 else f'{percent:.0f}'}%)"


def summary(values: pd.Series) -> str:
    """Mean ± SD; median [IQR] of the values, with the number missing, or ``–`` when there are none."""
    known = values.dropna()
    if known.empty:
        return f"–{missing_text(values)}"
    return (
        f"{known.mean():.1f} ± {known.std():.1f}; {known.median():.1f} "
        f"[{known.quantile(0.25):.1f}, {known.quantile(0.75):.1f}]{missing_text(values)}"
    )


def table1(table: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """The formatted Table 1: one row per sex group and variable, one column per dataset.

    Args:
        table: Output of ``subject_table``.
        pairs: Output of ``linked_pairs``.

    Returns:
        Columns ``subjects``, ``variable`` and one per dataset: N, women n (%), mean ± SD; median [IQR] of each
        variable (each with the number missing) and, in the CGPS10 column, the years since CGPS1.
    """
    groups = {dataset: table[table["dataset"] == dataset] for dataset in DATASETS}
    rows = [{"subjects": "all", "variable": "N", **{dataset: str(len(group)) for dataset, group in groups.items()}}]
    women = {}
    for dataset, group in groups.items():
        known = group["sex"].dropna()
        women[dataset] = f"{int((known == 1).sum())} ({100 * (known == 1).mean():.1f}%)" if len(known) else "–"
        women[dataset] += missing_text(group["sex"])
    rows.append({"subjects": "all", "variable": "Women, n (%)", **women})
    for sex in SEXES:
        for variable, label in VARIABLES.items():
            cells = {dataset: summary(by_sex(group, sex)[variable]) for dataset, group in groups.items()}
            rows.append({"subjects": sex, "variable": label, **cells})
    rows.append(
        {
            "subjects": "all",
            "variable": "Years since CGPS1",
            "CGPS1": "",
            "CGPS10": summary(pairs["follow_up_years"]),
        }
    )
    return pd.DataFrame(rows)


def linked_pairs(table: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """The two examinations of each linked subject side by side, with the follow-up time and the sex agreement.

    Args:
        table: Output of ``subject_table``.
        links: Output of ``done_links``.

    Returns:
        One row per link with ``CGPS1``, ``CGPS10``, ``<variable>_<dataset>`` for sex and the columns of ``VARIABLES``,
        ``follow_up_years`` (age at CGPS10 - age at CGPS1) and ``sex_agrees`` (NaN if either sex is missing).
    """
    pairs = links[list(DATASETS)].astype(str).copy()
    for dataset in DATASETS:
        values = table[table["dataset"] == dataset].set_index("key")[["sex", *VARIABLES]]
        values = values.add_suffix(f"_{dataset}")
        pairs["key"] = pairs[dataset].map(id_key)
        pairs = pairs.merge(values, left_on="key", right_index=True, how="left").drop(columns="key")
    pairs["follow_up_years"] = pairs["age_CGPS10"] - pairs["age_CGPS1"]
    both = pairs[["sex_CGPS1", "sex_CGPS10"]].notna().all(axis=1)
    pairs["sex_agrees"] = (pairs["sex_CGPS1"] == pairs["sex_CGPS10"]).where(both)
    return pairs.reset_index(drop=True)


def sex_changes(pairs: pd.DataFrame) -> pd.DataFrame:
    """How many linked subjects keep or change their sex between CGPS1 and CGPS10.

    Args:
        pairs: Output of ``linked_pairs``.

    Returns:
        One row per change (``Men -> Men``, ``Men -> Women``, ``Women -> Men``, ``Women -> Women`` and ``Missing at
        either``) with the number of links.
    """
    names = {0.0: "Men", 1.0: "Women"}
    both = pairs[["sex_CGPS1", "sex_CGPS10"]].notna().all(axis=1)
    rows = [
        {
            "CGPS1 -> CGPS10": f"{names[before]} -> {names[after]}",
            "links": int(((pairs["sex_CGPS1"] == before) & (pairs["sex_CGPS10"] == after)).sum()),
        }
        for before in names
        for after in names
    ]
    rows.append({"CGPS1 -> CGPS10": "Missing at either", "links": int((~both).sum())})
    return pd.DataFrame(rows)


def value_ranges(table: pd.DataFrame) -> pd.DataFrame:
    """Number with a value, smallest and largest value of every variable per dataset and sex, to spot implausible values.

    Args:
        table: Output of ``subject_table``.

    Returns:
        One row per dataset, sex (``men``, ``women``) and variable with ``n``, ``min`` and ``max``.
    """
    rows = []
    for dataset in DATASETS:
        for sex in ("men", "women"):
            group = by_sex(table[table["dataset"] == dataset], sex)
            for variable in VARIABLES:
                values = group[variable].dropna()
                rows.append(
                    {
                        "dataset": dataset,
                        "sex": sex,
                        "variable": variable,
                        "n": len(values),
                        "min": round(values.min(), 1) if len(values) else np.nan,
                        "max": round(values.max(), 1) if len(values) else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def axis_range(values: pd.Series) -> tuple[float, float]:
    """The values within ``OUTLIER_IQR`` IQRs of the quartiles, so a few implausible values do not squash a panel.

    Args:
        values: All values of the variable.

    Returns:
        The lowest and highest value inside the fences.
    """
    values = values.dropna()
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    inside = values[values.between(q1 - OUTLIER_IQR * (q3 - q1), q3 + OUTLIER_IQR * (q3 - q1))]
    return inside.min(), inside.max()


def plot_missing(table: pd.DataFrame, path: Path) -> None:
    """Share of the subjects with and without each value, one panel per dataset.

    Args:
        table: Output of ``subject_table``.
        path: Output PNG.
    """
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(11, 3.6), sharey=True, layout="constrained")
    labels = list(MISSING_VARIABLES.values())
    for ax, dataset in zip(axes, DATASETS):
        subjects = table[table["dataset"] == dataset]
        n = len(subjects)
        for y, column in enumerate(MISSING_VARIABLES):
            missing = int(subjects[column].isna().sum())
            known = 100 * (n - missing) / n if n else 0.0
            ax.barh(y, known, color=light(PALETTE[0]), edgecolor=PALETTE[0], height=0.65)
            ax.barh(y, 100 - known, left=known, color=MISSING_COLOR, edgecolor=MISSING_COLOR, height=0.65)
            ax.text(
                2,
                y,
                f"{n - missing} with, {missing} missing ({100 - known:.0f}%)",
                va="center",
                fontsize=FONT_SIZE,
                color=TEXT_COLOR,
            )
        ax.set_xlim(0, 100)
        ax.xaxis.set_major_locator(MultipleLocator(25))
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_xlabel(f"{dataset} subjects (%, n = {n})")
    axes[0].set_ylabel("Variable")
    handles = [
        Patch(facecolor=light(PALETTE[0]), edgecolor=PALETTE[0], label="With a value"),
        Patch(facecolor=MISSING_COLOR, edgecolor=MISSING_COLOR, label="Missing"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=2)
    fig.savefig(path)
    plt.close(fig)


def plot_distributions(table: pd.DataFrame, path: Path) -> None:
    """Box plots of age, height, weight and BMI per sex and dataset, with the number with a value and missing.

    Values more than ``OUTLIER_IQR`` IQRs outside the quartiles are left out of the panel, not of the statistics.

    Args:
        table: Output of ``subject_table``.
        path: Output PNG.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5), layout="constrained")
    rng = np.random.default_rng(0)
    for ax, column in zip(axes.flat, PLOT_VARIABLES):
        low, high = axis_range(table[column])
        if not np.isfinite(low):
            low, high = 0.0, 1.0
        span = high - low if high > low else 1.0
        for offset, sex in ((0.0, "men"), (2.6, "women")):
            for index, dataset in enumerate(DATASETS):
                group = by_sex(table[table["dataset"] == dataset], sex)[column]
                values = group.dropna()
                x = offset + index
                color = DATASET_COLORS[dataset]
                missing = int(group.isna().sum())
                ax.text(
                    x,
                    low - 0.12 * span,
                    f"{len(values)}\n({missing})",
                    ha="center",
                    va="top",
                    fontsize=FONT_SIZE,
                    color=TEXT_COLOR,
                )
                if values.empty:
                    continue
                ax.boxplot(
                    values,
                    positions=[x],
                    widths=0.6,
                    showfliers=False,
                    patch_artist=True,
                    boxprops={"facecolor": DATASET_FILLS[dataset], "edgecolor": color, "linewidth": 1.3},
                    medianprops={"color": TEXT_COLOR, "linewidth": 1.6},
                    whiskerprops={"color": color, "linewidth": 1.1},
                    capprops={"color": color, "linewidth": 1.1},
                )
                ax.scatter(
                    x + rng.uniform(-0.18, 0.18, len(values)),
                    values,
                    s=7,
                    color=color,
                    alpha=max(0.05, min(0.5, 40 / len(values))),
                    linewidths=0,
                    zorder=3,
                )
        ax.set_ylim(low - 0.42 * span, high + 0.08 * span)
        ax.set_xticks([0.5, 3.1], ["Men", "Women"])
        ax.set_xlim(-0.6, 4.2)
        ax.set_xlabel("Sex")
        ax.set_ylabel(VARIABLES[column])
        ax.grid(axis="y")
    handles = [
        *(
            Patch(facecolor=DATASET_FILLS[dataset], edgecolor=DATASET_COLORS[dataset], label=dataset)
            for dataset in DATASETS
        ),
        Line2D([], [], linestyle="none", label="Numbers below a box: n with a value (n missing)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    fig.savefig(path)
    plt.close(fig)


def plot_age_pyramid(table: pd.DataFrame, path: Path) -> None:
    """Number of men (left) and women (right) per age group, one panel per dataset.

    Args:
        table: Output of ``subject_table``.
        path: Output PNG.
    """
    ages = table["age"].dropna()
    if ages.empty:
        return
    edges = np.arange(
        AGE_BIN_YEARS * np.floor(ages.min() / AGE_BIN_YEARS),
        AGE_BIN_YEARS * (np.floor(ages.max() / AGE_BIN_YEARS) + 2),
        AGE_BIN_YEARS,
    )
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(11, 4.8), sharex=True, sharey=True, layout="constrained")
    color = PALETTE[0]
    for ax, dataset in zip(axes, DATASETS):
        subjects = table[table["dataset"] == dataset]
        for sex, sign in (("men", -1), ("women", 1)):
            counts = np.histogram(by_sex(subjects, sex)["age"].dropna(), edges)[0]
            ax.barh(
                edges[:-1],
                sign * counts,
                height=AGE_BIN_YEARS * 0.9,
                align="edge",
                color=light(color),
                edgecolor=color,
                linewidth=1.0,
            )
        ax.axvline(0, color=TEXT_COLOR, linewidth=0.8)
        unknown = int((subjects["sex"].isna() | subjects["age"].isna()).sum())
        ax.text(0.02, 0.98, "Men", transform=ax.transAxes, ha="left", va="top", fontsize=FONT_SIZE)
        ax.text(0.98, 0.98, "Women", transform=ax.transAxes, ha="right", va="top", fontsize=FONT_SIZE)
        ax.text(
            0.98,
            0.02,
            f"Sex or age missing: {unknown}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=FONT_SIZE,
        )
        ax.set_xlabel(f"{dataset} subjects (n = {len(subjects)})")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{abs(value):g}"))
        ax.grid(axis="x")
    limit = max(abs(value) for ax in axes for value in ax.get_xlim())
    axes[0].set_xlim(-limit * 1.1, limit * 1.1)
    axes[0].yaxis.set_major_locator(MultipleLocator(10))
    axes[0].set_ylabel("Age (years)")
    fig.savefig(path)
    plt.close(fig)


def write_results(table: pd.DataFrame, links: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Write Table 1 and the figures.

    Args:
        table: Output of ``subject_table``.
        links: Output of ``done_links``.
        output_dir: Output folder.

    Returns:
        The output of ``linked_pairs``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = linked_pairs(table, links)
    table1(table, pairs).to_csv(output_dir / "table1.csv", index=False)
    plot_missing(table, output_dir / "missing.png")
    plot_distributions(table, output_dir / "distributions.png")
    plot_age_pyramid(table, output_dir / "age_pyramid.png")
    return pairs


if __name__ == "__main__":
    root, _ = load_environment()

    parser = argparse.ArgumentParser(description="Demographics of the linked CGPS1 and CGPS10 subjects.")
    parser.add_argument("--links", default=None, help=f"Links table (default: <PROJECT_ROOT>/df/{LINKS_FILE}).")
    parser.add_argument("--output-dir", default=None, help=f"Output folder (default: <PROJECT_ROOT>/{OUTPUT_DIR}).")
    args = parser.parse_args()

    from main_statistics_df import load_demographics

    links_path = Path(args.links) if args.links else Path(root) / "df" / LINKS_FILE
    if not links_path.is_file():
        raise SystemExit(f"{links_path} not found. Run LVM_thickness/main_pipeline.py and clean_links.py first.")
    links = done_links(pd.read_csv(links_path, dtype=str))
    table = subject_table({dataset: load_demographics(dataset) for dataset in DATASETS}, links)
    output_dir = Path(args.output_dir) if args.output_dir else Path(root) / OUTPUT_DIR
    pairs = write_results(table, links, output_dir)

    print(f"{len(links)} linked subjects")
    print(sex_changes(pairs).to_string(index=False))
    disagree = pairs[pairs["sex_agrees"] == False]  # noqa: E712
    if not disagree.empty:
        print(f"WARNING: sex differs between CGPS1 and CGPS10 for {len(disagree)} links:")
        print(disagree[["CGPS1", "CGPS10", "sex_CGPS1", "sex_CGPS10"]].to_string(index=False))
    print("\nSmallest and largest value per dataset, sex and variable:")
    print(value_ranges(table).to_string(index=False))
    print()
    print(pd.read_csv(output_dir / "table1.csv", keep_default_na=False).to_string(index=False))
    print(f"\nSaved in {output_dir}")
