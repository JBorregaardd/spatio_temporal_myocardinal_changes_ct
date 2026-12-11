"""Review the linked CGPS1 and CGPS10 scans the classifier did not call diastasis, and list the links to remove.

The thickness comparison wants both scans of a link in diastasis: mitral valve open and aortic valve closed. After
``valve.py classify --pipeline CGPS1`` and ``--pipeline CGPS10`` (runs ``CGPS1_linked`` and ``CGPS10_linked``):

1. ``select`` writes per dataset the scans to label by hand: every scan not classified as mitral open / aortic
   closed (``failed`` included) and, mixed in so the labelling stays blind, a random sample of the scans that were,
   to measure how often the classifier's diastasis calls are wrong.
2. Label them with ``label_valves.py`` on the classify run's planes, into the review's own labels file (the command
   is printed by ``select``; never the training ``labels.csv``).
3. ``collect`` decides every scan: kept when the classifier or the manual label says diastasis, removed when neither
   does (an ``unclear`` label is not diastasis), pending while a reviewed scan has no label for both valves. A link is
   removed when either of its scans is removed or was not classified at all.

Writes to ``results/diastasis_review/`` (``VALVE_RESULTS_DIR``): ``<dataset>_to_label.txt``, ``selection.csv``,
``<dataset>_labels.csv`` (by ``label_valves.py``), ``diastasis_scans.csv`` (one row per scan) and
``diastasis_check.csv`` (the classifier against the manual labels in the sample), and to
``<PROJECT_ROOT>/df/``: ``CGPS1_CGPS10_links_diastasis.csv`` (every link with its decision and reason) and
``CGPS1_CGPS10_links_non_diastasis.csv`` (the links to remove).

Example:
    uv run side_project/valve_planes/diastasis_review.py select --n-check 50
    uv run side_project/valve_planes/diastasis_review.py collect
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import pandas as pd
import typer
from rich.table import Table

from label_valves import load_labels
from valve import REPO_ROOT, Paths, console, load_paths

DATASETS = ("CGPS1", "CGPS10")
REVIEW_FOLDER = "diastasis_review"
SELECTION_FILE = "selection.csv"
SCANS_FILE = "diastasis_scans.csv"
CHECK_FILE = "diastasis_check.csv"
LINKS_DECISION_FILE = "CGPS1_CGPS10_links_diastasis.csv"
LINKS_REMOVED_FILE = "CGPS1_CGPS10_links_non_diastasis.csv"
DIASTASIS = {"aortic": "closed", "mitral": "open"}

app = typer.Typer(help=__doc__.splitlines()[0], add_completion=False, no_args_is_help=True)


def run_name(dataset: str) -> str:
    """Name of the classify run of a dataset's linked scans, as ``valve.py classify --pipeline`` names it."""
    return f"{dataset}_linked"


def review_dir(paths: Paths) -> Path:
    """Folder of the review's id lists, labels and tables."""
    return paths.results_dir / REVIEW_FOLDER


def labels_file(paths: Paths, dataset: str) -> Path:
    """Manual labels of one dataset's reviewed scans, written by ``label_valves.py``."""
    return review_dir(paths) / f"{dataset}_labels.csv"


def project_df_dir() -> Path:
    """The ``df/`` folder of ``PROJECT_ROOT`` (default the repository)."""
    return Path(os.environ.get("PROJECT_ROOT") or REPO_ROOT) / "df"


def is_diastasis(aortic: str, mitral: str) -> bool:
    """Whether the valve states are mitral open and aortic closed."""
    return aortic == DIASTASIS["aortic"] and mitral == DIASTASIS["mitral"]


def read_classification(paths: Paths, dataset: str) -> pd.DataFrame:
    """Read the classify CSV of a dataset's linked scans.

    Args:
        paths: Data and results locations.
        dataset: ``CGPS1`` or ``CGPS10``.

    Returns:
        One row per scan with ``scan_id``, ``aortic``, ``mitral`` and their ``_p_open``, ids as strings.

    Raises:
        typer.Exit: If the CSV does not exist.
    """
    run = run_name(dataset)
    path = paths.classify_results(run) / f"{run}.csv"
    if not path.is_file():
        console.print(f"[red]{path} not found; run valve.py classify --pipeline {dataset} first.[/red]")
        raise typer.Exit(1)
    return pd.read_csv(path, dtype={"scan_id": str}, keep_default_na=False)


def select_scans(table: pd.DataFrame, n_check: int, seed: int) -> pd.DataFrame:
    """Choose the scans to label: all not classified as diastasis and a random sample of those that were.

    Args:
        table: Classify CSV of one dataset.
        n_check: Size of the sample of diastasis scans (all of them if fewer).
        seed: Seed of the sample.

    Returns:
        ``scan_id``, ``aortic``, ``mitral`` and ``role`` (``review`` or ``check``), sorted by scan id.
    """
    diastasis = [is_diastasis(a, m) for a, m in zip(table["aortic"], table["mitral"])]
    review = table.loc[[not d for d in diastasis], ["scan_id", "aortic", "mitral"]].assign(role="review")
    candidates = sorted(table.loc[diastasis, "scan_id"])
    sample = set(random.Random(seed).sample(candidates, min(n_check, len(candidates))))
    check = table.loc[table["scan_id"].isin(sample), ["scan_id", "aortic", "mitral"]].assign(role="check")
    return pd.concat([review, check], ignore_index=True).sort_values("scan_id", ignore_index=True)


def manual_state(label: dict[str, str] | None) -> str:
    """``diastasis``, ``other`` or ``unlabelled`` (a valve without label) from one scan's manual labels."""
    if not label or not label.get("aortic") or not label.get("mitral"):
        return "unlabelled"
    return "diastasis" if is_diastasis(label["aortic"], label["mitral"]) else "other"


def decide_scans(table: pd.DataFrame, selection: pd.DataFrame, labels: dict[str, dict[str, str]]) -> pd.DataFrame:
    """Decide for every scan of one dataset whether it stays.

    A scan stays when the classifier or the manual label says diastasis and is removed when neither does; a scan
    that needed review and has no complete label is pending.

    Args:
        table: Classify CSV of the dataset.
        selection: The dataset's rows of ``selection.csv``.
        labels: Manual labels from ``label_valves.py``.

    Returns:
        The classify columns with ``role``, ``tool_state``, ``manual_aortic``, ``manual_mitral``, ``manual_state``
        and ``decision`` (``keep``, ``remove`` or ``pending``).
    """
    roles = dict(zip(selection["scan_id"], selection["role"]))
    rows = []
    for row in table.to_dict("records"):
        scan_id = row["scan_id"]
        label = labels.get(scan_id)
        tool = "diastasis" if is_diastasis(row["aortic"], row["mitral"]) else "other"
        manual = manual_state(label) if scan_id in roles else ""
        if tool == "diastasis" or manual == "diastasis":
            decision = "keep"
        elif manual == "other":
            decision = "remove"
        else:
            decision = "pending"
        rows.append(
            {
                "scan_id": scan_id,
                "aortic": row["aortic"],
                "mitral": row["mitral"],
                "aortic_p_open": row.get("aortic_p_open", ""),
                "mitral_p_open": row.get("mitral_p_open", ""),
                "role": roles.get(scan_id, ""),
                "tool_state": tool,
                "manual_aortic": (label or {}).get("aortic", "") if scan_id in roles else "",
                "manual_mitral": (label or {}).get("mitral", "") if scan_id in roles else "",
                "manual_state": manual,
                "decision": decision,
            }
        )
    return pd.DataFrame(rows)


def decide_links(links: pd.DataFrame, scans: pd.DataFrame) -> pd.DataFrame:
    """Decide every link from the decisions of its CGPS1 and CGPS10 scan.

    A link is removed when either scan is removed or missing from the classification, pending when a scan is still
    pending and kept when both are kept.

    Args:
        links: Links table with the patient ids in the ``CGPS1`` and ``CGPS10`` columns.
        scans: Output of ``decide_scans`` for both datasets, with a ``dataset`` column.

    Returns:
        The links table with ``CGPS1_diastasis``, ``CGPS10_diastasis``, ``decision`` and ``reason``.
    """
    decisions = {(d, s): row for d, s, row in zip(scans["dataset"], scans["scan_id"], scans.to_dict("records"))}
    out = links.copy()
    for dataset in DATASETS:
        out[f"{dataset}_diastasis"] = [
            decisions[(dataset, str(i).strip())]["decision"] if (dataset, str(i).strip()) in decisions else "missing"
            for i in links[dataset]
        ]
    link_decisions, reasons = [], []
    for _, row in out.iterrows():
        states = {dataset: row[f"{dataset}_diastasis"] for dataset in DATASETS}
        removed = [dataset for dataset, state in states.items() if state in ("remove", "missing")]
        pending = [dataset for dataset, state in states.items() if state == "pending"]
        if removed:
            link_decisions.append("remove")
            reasons.append(
                "; ".join(
                    f"{dataset} not classified" if states[dataset] == "missing" else f"{dataset} not diastasis"
                    for dataset in removed
                )
            )
        elif pending:
            link_decisions.append("pending")
            reasons.append("; ".join(f"{dataset} not labelled yet" for dataset in pending))
        else:
            link_decisions.append("keep")
            reasons.append("")
    out["decision"], out["reason"] = link_decisions, reasons
    return out


def check_summary(scans: pd.DataFrame) -> pd.DataFrame:
    """How often the classifier's diastasis calls agree with the manual labels in the random sample, per dataset.

    Args:
        scans: Output of ``decide_scans`` for both datasets, with a ``dataset`` column.

    Returns:
        Per dataset the number of sampled scans, labelled, manually diastasis, manually not and the share correct.
    """
    rows = []
    for dataset, group in scans[scans["role"] == "check"].groupby("dataset", sort=False):
        labelled = group[group["manual_state"] != "unlabelled"]
        correct = int((labelled["manual_state"] == "diastasis").sum())
        rows.append(
            {
                "dataset": dataset,
                "sampled": len(group),
                "labelled": len(labelled),
                "manual_diastasis": correct,
                "manual_other": len(labelled) - correct,
                "share_correct": round(correct / len(labelled), 4) if len(labelled) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


@app.command()
def select(
    n_check: int = typer.Option(50, help="Random scans per dataset classified as diastasis, mixed in as a check."),
    seed: int = typer.Option(0, help="Seed of the random check sample."),
) -> None:
    """Write per dataset the ids to label: all non-diastasis scans and a blind random sample of diastasis scans."""
    paths = load_paths()
    out_dir = review_dir(paths)
    out_dir.mkdir(parents=True, exist_ok=True)
    selections = []
    table = Table("dataset", "scans", "not diastasis", "check sample", "to label", title="Diastasis review")
    for dataset in DATASETS:
        classified = read_classification(paths, dataset)
        selection = select_scans(classified, n_check, seed)
        ids_path = out_dir / f"{dataset}_to_label.txt"
        ids_path.write_text("".join(f"{scan_id}\n" for scan_id in selection["scan_id"]))
        selections.append(selection.assign(dataset=dataset))
        n_review = int((selection["role"] == "review").sum())
        table.add_row(dataset, str(len(classified)), str(n_review), str(len(selection) - n_review), str(len(selection)))
    selection_path = out_dir / SELECTION_FILE
    pd.concat(selections, ignore_index=True)[["dataset", "scan_id", "role", "aortic", "mitral"]].to_csv(
        selection_path, index=False
    )
    console.print(table)
    console.print(f"Selection: {selection_path} (do not open it before labelling; it shows which scans are checks)")
    console.print("Label each dataset with:")
    for dataset in DATASETS:
        planes = paths.data_dir / "classify" / run_name(dataset) / "valve_planes"
        console.print(
            f"  uv run side_project/valve_planes/label_valves.py {planes} "
            f"--only {out_dir / f'{dataset}_to_label.txt'} --labels-path {labels_file(paths, dataset)}",
            soft_wrap=True,
        )
    console.print("Then: uv run side_project/valve_planes/diastasis_review.py collect")


@app.command()
def collect() -> None:
    """Decide every scan and link from the classifier and the manual labels and write the links to remove."""
    paths = load_paths()
    out_dir = review_dir(paths)
    selection_path = out_dir / SELECTION_FILE
    if not selection_path.is_file():
        console.print(f"[red]{selection_path} not found; run diastasis_review.py select first.[/red]")
        raise typer.Exit(1)
    selection = pd.read_csv(selection_path, dtype={"scan_id": str})
    scans = pd.concat(
        [
            decide_scans(
                read_classification(paths, dataset),
                selection[selection["dataset"] == dataset],
                load_labels(str(labels_file(paths, dataset))),
            ).assign(dataset=dataset)
            for dataset in DATASETS
        ],
        ignore_index=True,
    )
    scans = scans[["dataset", *[column for column in scans.columns if column != "dataset"]]]
    scans.to_csv(out_dir / SCANS_FILE, index=False)
    check = check_summary(scans)
    check.to_csv(out_dir / CHECK_FILE, index=False)

    df_dir = project_df_dir()
    for folder in ("LVM_thickness", "comparative_analysis"):
        if str(REPO_ROOT / folder) not in sys.path:
            sys.path.append(str(REPO_ROOT / folder))
    from compare import LINKS_FILE

    links_path = df_dir / LINKS_FILE
    if not links_path.is_file():
        console.print(f"[red]{links_path} not found.[/red]")
        raise typer.Exit(1)
    links = decide_links(pd.read_csv(links_path, dtype={dataset: str for dataset in DATASETS}), scans)
    links.to_csv(df_dir / LINKS_DECISION_FILE, index=False)
    links[links["decision"] == "remove"].to_csv(df_dir / LINKS_REMOVED_FILE, index=False)

    scan_table = Table("dataset", "keep", "remove", "pending", title="Scans")
    for dataset in DATASETS:
        counts = scans.loc[scans["dataset"] == dataset, "decision"].value_counts()
        scan_table.add_row(dataset, *[str(counts.get(state, 0)) for state in ("keep", "remove", "pending")])
    console.print(scan_table)
    counts = links["decision"].value_counts()
    console.print(
        f"Links: {counts.get('keep', 0)} keep, {counts.get('remove', 0)} remove, {counts.get('pending', 0)} pending "
        f"of {len(links)}"
    )
    if counts.get("pending", 0):
        console.print("[yellow]Some reviewed scans have no label for both valves yet; label them and collect again.")
    check_table = Table("dataset", "sampled", "labelled", "diastasis", "not", "share correct", title="Check sample")
    for row in check.to_dict("records"):
        check_table.add_row(*[str(row[key]) for key in check.columns])
    console.print(check_table)
    console.print(f"Scans: {out_dir / SCANS_FILE}\nCheck: {out_dir / CHECK_FILE}")
    console.print(f"Links: {df_dir / LINKS_DECISION_FILE}\nTo remove: {df_dir / LINKS_REMOVED_FILE}")


if __name__ == "__main__":
    app()
