#################################################################################################################################################
# This script makes a spaghetti plot of one measurement, by default the LV myocardial mass (lvm_g), for the subjects scanned in both CGPS1
# (baseline) and CGPS10 (10-year follow-up), with women and men side by side in one figure. Each subject is a line from the baseline
# to the follow-up value, drawn as a faint line coloured by the LVH class of the subject's CGPS10 scan in df/repeated_measures/CGPS10_LVH.csv
# (made by LVH/lvh_classifier.py; CGPS1 is not used for the colour). Only subjects with a value at both examinations and an LVH class are plotted,
# and the script prints how many of the linked subjects are left out and why.
# The mean of each LVH class is drawn on top as a thick line, with its 95% confidence interval (t distribution) as a shaded band.
# The per-patient values are read from <run folder>/statistics/statistics_patient_summary.csv of each dataset, e.g.
# output/CGPS10_0mm/statistics/statistics_patient_summary.csv, so run main_statistics_df.py for both datasets first.
# The subjects are linked by <df>/CGPS1_CGPS10_links.csv, made by comparative_analysis/compare.py.
# The plots and the table of the linked values are saved in <PROJECT_ROOT>/reports/figures/repeated_measures.
# e.g. uv run repeated_measures/spaghetti_plot.py --measurement lvm_g
#################################################################################################################################################

import os
import sys
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "measurements"))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVH"))

from main_all_df import ROW_LABELS, SEX_CODES  # noqa: E402
from lvh_classifier import LVH_DATASET, LVH_FILE, LVH_FOLDER  # noqa: E402
from pipeline import AORTA_EXCLUSION_MM, load_environment, run_output_dir  # noqa: E402
from spatio_temporal_myocardinal_changes_ct.plot_style import (  # noqa: E402
    FLAGGED_COLOR,
    MUTED_COLOR,
    NORMAL_COLOR,
    apply_style,
    light,
)

DATASETS = {"CGPS1": "Baseline", "CGPS10": "10-year follow-up"}
LINKS_FILE = "CGPS1_CGPS10_links.csv"
PATIENT_SUMMARY = os.path.join("statistics", "statistics_patient_summary.csv")
OUTPUT_FOLDER = os.path.join("reports", "figures", "repeated_measures")
SEX_TITLES = {"male": "Men", "female": "Women"}
LVH_STYLES = {False: ("No LVH", NORMAL_COLOR), True: ("LVH", FLAGGED_COLOR)}
PATIENT_ALPHA = 0.12


def mean_ci(values: pd.DataFrame, confidence: float = 0.95) -> pd.DataFrame:
    """Mean and t-based confidence interval of each column.

    Args:
        values: One row per subject and one column per examination.
        confidence: Confidence level of the interval.

    Returns:
        One row per column with ``mean``, ``lower`` and ``upper``; the interval is missing for fewer than two values.
    """
    n = values.count()
    mean = values.mean()
    sem = values.std(ddof=1) / n**0.5
    half_width = sem * stats.t.ppf((1 + confidence) / 2, n - 1)
    return pd.DataFrame({"mean": mean, "lower": mean - half_width, "upper": mean + half_width})


def patient_summary_path(
    root: str, dataset: str, aorta_exclusion_mm: float, output_dir: str | None = None
) -> Path:
    """Patient summary written by main_statistics_df.py for one dataset.

    Args:
        root: Project root.
        dataset: Dataset name, e.g. ``CGPS1``.
        aorta_exclusion_mm: Aortic exclusion distance of the run.
        output_dir: Parent of the run folders; defaults to ``<root>/output``.

    Returns:
        ``<run folder>/statistics/statistics_patient_summary.csv``, e.g. ``output/CGPS10_0mm/statistics/...``.
    """
    return Path(run_output_dir(root, dataset, aorta_exclusion_mm, output_dir)) / PATIENT_SUMMARY


def read_ids(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read a csv file with the given id columns as strings, so the leading zeros of the patient ids are kept."""
    return pd.read_csv(path, dtype={column: str for column in columns})


def linked_wide(summaries: dict[str, pd.DataFrame], links: pd.DataFrame, measurement: str) -> pd.DataFrame:
    """The links table with the measurement and sex of each subject at both examinations, one row per subject.

    Args:
        summaries: Dataset name to its patient summary, with ``patient_id``, ``sex`` and the measurement column.
        links: One row per subject with the patient ids in the columns ``CGPS1`` and ``CGPS10``.
        measurement: Column of the measurement, e.g. ``lvm_g``.

    Returns:
        One row per link with ``subject`` (``<CGPS1 id>/<CGPS10 id>``), the ids, ``in_<dataset>`` (the id is in the
        patient summary), ``value_<dataset>`` and ``sex`` (0 = man, 1 = woman; from CGPS1, else CGPS10).
    """
    wide = links[list(DATASETS)].drop_duplicates().reset_index(drop=True)
    wide["subject"] = wide["CGPS1"] + "/" + wide["CGPS10"]
    sex = pd.Series(pd.NA, index=wide.index, dtype="Float64")
    for dataset, summary in summaries.items():
        summary = summary.drop_duplicates("patient_id").set_index("patient_id")
        wide[f"in_{dataset}"] = wide[dataset].isin(summary.index)
        wide[f"value_{dataset}"] = wide[dataset].map(summary[measurement])
        if "sex" in summary.columns:
            sex = sex.fillna(wide[dataset].map(summary["sex"]).astype("Float64"))
    wide["sex"] = sex
    return wide


def link_report(wide: pd.DataFrame) -> pd.Series:
    """Counts of why linked subjects are or are not in the plot.

    Args:
        wide: Table from ``linked_wide``.

    Returns:
        Number of links, of links missing from each patient summary, of links missing the value at each examination
        while being in the summary, and of links with a value at both examinations.
    """
    counts = {"links": len(wide)}
    for dataset in DATASETS:
        counts[f"not in {dataset} patient summary"] = int((~wide[f"in_{dataset}"]).sum())
    for dataset in DATASETS:
        counts[f"in {dataset} summary but value missing"] = int(
            (wide[f"in_{dataset}"] & wide[f"value_{dataset}"].isna()).sum()
        )
    both = wide[[f"value_{dataset}" for dataset in DATASETS]].notna().all(axis=1)
    counts["value at both examinations"] = int(both.sum())
    return pd.Series(counts)


def paired_values(summaries: dict[str, pd.DataFrame], links: pd.DataFrame, measurement: str) -> pd.DataFrame:
    """Values of one measurement of each subject at both examinations, in long format.

    Args:
        summaries: Dataset name to its patient summary, with ``patient_id``, ``sex`` and the measurement column.
        links: One row per subject with the patient ids in the columns ``CGPS1`` and ``CGPS10``.
        measurement: Column of the measurement, e.g. ``lvm_g``.

    Returns:
        Two rows per subject with ``subject``, ``sex``, ``dataset``, ``patient_id`` and ``value``. Subjects without a
        value at both examinations are left out, so both examinations have the same subjects.
    """
    wide = linked_wide(summaries, links, measurement)
    wide = wide.dropna(subset=[f"value_{dataset}" for dataset in DATASETS])
    rows = [
        pd.DataFrame(
            {
                "subject": wide["subject"],
                "sex": wide["sex"],
                "dataset": dataset,
                "patient_id": wide[dataset],
                "value": wide[f"value_{dataset}"],
            }
        )
        for dataset in DATASETS
    ]
    return pd.concat(rows, ignore_index=True)


def add_lvh(data: pd.DataFrame, lvh: pd.DataFrame) -> pd.DataFrame:
    """Add the LVH class of each subject's CGPS10 scan (``LVH_DATASET``) to the long table; CGPS1 is not used.

    Args:
        data: Long table from ``paired_values``.
        lvh: One row per CGPS10 patient with ``patient_id`` and ``LVH``, from lvh_classifier.py.

    Returns:
        ``data`` with the column ``LVH`` on both rows of each subject, missing if the CGPS10 scan has no class.
    """
    classes = lvh.drop_duplicates("patient_id").set_index("patient_id")["LVH"].astype("boolean")
    ids = data["subject"].map(data.loc[data["dataset"] == LVH_DATASET].set_index("subject")["patient_id"])
    return data.assign(LVH=ids.map(classes).astype("boolean"))


def draw_spaghetti(ax: plt.Axes, data: pd.DataFrame) -> list[tuple]:
    """Draw one faint line per subject from baseline to follow-up and the mean with 95% CI of each LVH class.

    Args:
        ax: Axes to draw on.
        data: Long table from ``add_lvh`` with a ``True``/``False`` LVH class for every subject.

    Returns:
        One ``(handle, label)`` per LVH class with subjects, for the legend.
    """
    x = list(range(len(DATASETS)))
    entries = []
    for lvh, (name, colour) in LVH_STYLES.items():
        subjects = data[data["LVH"] == lvh]
        wide = subjects.pivot(index="subject", columns="dataset", values="value")[list(DATASETS)]
        if wide.empty:
            continue
        ax.plot(x, wide.to_numpy().T, color=colour, linewidth=0.6, alpha=PATIENT_ALPHA, zorder=1)
        summary = mean_ci(wide)
        band = ax.fill_between(x, summary["lower"], summary["upper"], color=light(colour), linewidth=0, zorder=2)
        for bound in ("lower", "upper"):
            ax.plot(x, summary[bound], color=colour, linewidth=1, zorder=3)
        (mean_line,) = ax.plot(x, summary["mean"], color=colour, linewidth=3, zorder=4)
        entries.append(((band, mean_line), f"{name}, mean (95% CI)"))
    ax.set_xticks(x, [f"{dataset}\n{DATASETS[dataset]}" for dataset in DATASETS])
    ax.set_xlim(-0.3, len(DATASETS) - 0.7)
    return entries


def spaghetti_plot(groups: dict[str, pd.DataFrame], label: str) -> plt.Figure:
    """Spaghetti plots of the groups side by side, with one faint line per subject coloured by LVH.

    The mean of each LVH class is drawn on top as a thick line, with its 95% confidence interval as a lightly shaded
    band with thin lines at its bounds. The panels share the y axis; each panel's x label names the group and its
    number of subjects per LVH class.

    Args:
        groups: Name of the group, e.g. ``Women``, to its long table from ``add_lvh`` with a ``True``/``False`` LVH
            class for every subject.
        label: Axis label of the measurement, e.g. ``Mass (g)``.

    Returns:
        The figure.
    """
    fig, axes = plt.subplots(
        1, len(groups), figsize=(4.5 * len(groups), 6), sharey=True, layout="constrained", squeeze=False
    )
    entries: dict[str, tuple] = {}
    for ax, (group, data) in zip(axes[0], groups.items()):
        for handle, entry in draw_spaghetti(ax, data):
            entries.setdefault(entry, handle)
        counts = data.groupby("LVH")["subject"].nunique()
        n_text = ", ".join(f"{name} n = {counts.get(lvh, 0)}" for lvh, (name, _) in LVH_STYLES.items())
        ax.set_xlabel(f"{group}\n({n_text})")
    axes[0, 0].set_ylabel(label)
    subject_line = Line2D([], [], color=MUTED_COLOR, linewidth=0.6)
    handles = [subject_line, *entries.values()]
    labels = ["One subject (colour of its LVH class)", *entries]
    fig.legend(handles, labels, loc="outside lower center", ncol=len(handles), frameon=False)
    return fig


if __name__ == "__main__":
    apply_style()
    root, _ = load_environment()

    parser = argparse.ArgumentParser(description="Spaghetti plot of one measurement from CGPS1 to CGPS10 per subject.")
    parser.add_argument("--measurement", default="lvm_g", choices=list(ROW_LABELS),
                        help="Column of the patient summary to plot (default: lvm_g).")
    parser.add_argument("--output-dir", default=None,
                        help="Parent of the run folders (default: <PROJECT_ROOT>/output).")
    parser.add_argument("--lvh", default=None,
                        help=f"LVH classes of the CGPS10 patients (default: <PROJECT_ROOT>/{LVH_FOLDER}/{LVH_FILE}).")
    parser.add_argument("--figure-dir", default=None,
                        help=f"Folder of the plots and the table (default: <PROJECT_ROOT>/{OUTPUT_FOLDER}).")
    args = parser.parse_args()

    links_path = Path(root) / "df" / LINKS_FILE
    if not links_path.is_file():
        raise SystemExit(f"Links table not found: {links_path}\nRun comparative_analysis/compare.py first.")
    links = read_ids(links_path, list(DATASETS))

    summaries = {}
    for dataset in DATASETS:
        summary_path = patient_summary_path(root, dataset, AORTA_EXCLUSION_MM, args.output_dir)
        if not summary_path.is_file():
            raise SystemExit(
                f"Patient summary not found: {summary_path}\nRun main_statistics_df.py for {dataset} first."
            )
        print(f"{dataset}: {summary_path}")
        summaries[dataset] = read_ids(summary_path, ["patient_id"])
        if args.measurement not in summaries[dataset].columns:
            raise SystemExit(f"Column {args.measurement!r} not in {summary_path}.")

    print(link_report(linked_wide(summaries, links, args.measurement)).to_string())
    data = paired_values(summaries, links, args.measurement)
    if data.empty:
        raise SystemExit("No subjects with a value at both examinations.")

    lvh_path = Path(args.lvh) if args.lvh else Path(root) / LVH_FOLDER / LVH_FILE
    if not lvh_path.is_file():
        raise SystemExit(f"LVH classes not found: {lvh_path}\nRun LVH/lvh_classifier.py first.")
    data = add_lvh(data, read_ids(lvh_path, ["patient_id"]))
    missing_lvh = data.loc[data["LVH"].isna(), "subject"].nunique()
    if missing_lvh:
        print(f"[WARN] {missing_lvh} subjects without an LVH class for their CGPS10 scan are left out of the plots.")

    output_folder = Path(args.figure_dir) if args.figure_dir else Path(root) / OUTPUT_FOLDER
    output_folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_folder / f"spaghetti_{args.measurement}.csv", index=False)

    missing_sex = data.loc[data["sex"].isna(), "subject"].nunique()
    if missing_sex:
        print(f"[WARN] {missing_sex} subjects without sex are left out of the plot.")
    groups = {}
    for sex, code in SEX_CODES.items():
        group = data[(data["sex"] == code) & data["LVH"].notna()]
        if group.empty:
            print(f"[WARN] No {sex} subjects, left out of the plot.")
            continue
        groups[SEX_TITLES[sex]] = group
        print(f"{SEX_TITLES[sex]}: n = {group['subject'].nunique()}")
    if not groups:
        raise SystemExit("No subjects with sex and LVH class to plot.")
    figure = spaghetti_plot(groups, ROW_LABELS[args.measurement])
    figure_path = output_folder / f"spaghetti_{args.measurement}.png"
    figure.savefig(figure_path)
    plt.close(figure)
    print(f"Plot saved to: {figure_path}")
