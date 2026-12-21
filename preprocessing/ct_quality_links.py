"""Links whose CGPS1 or CGPS10 scan is excluded by the CT quality analysis, for clean_links.py --exclude.

Reads the links table and the exclusion table of each dataset written by analyse_ct_quality.py, and writes every link
with an excluded scan at either examination, with the reason (dataset, k and CNR of the excluded scan). The whole link
is removed, also the scan of the other examination, so both datasets keep the same subjects. Excluded scans that are in
no link are printed.

Inputs and outputs:
    <PROJECT_ROOT>/df/CGPS1_CGPS10_links.csv                                (from main_pipeline.py / compare.py)
    <PROJECT_ROOT>/df/preprocessing/<dataset>_ct_quality_exclusion.csv      (from analyse_ct_quality.py)
    <PROJECT_ROOT>/df/CGPS1_CGPS10_links_ct_quality.csv

Remove the links with:
    uv run comparative_analysis/clean_links.py --exclude df/CGPS1_CGPS10_links_ct_quality.csv --dry-run

Examples:
    uv run preprocessing/ct_quality_links.py
    uv run preprocessing/ct_quality_links.py --k-only
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "comparative_analysis"))

from compare import LINK_COLUMNS, LINKS_FILE  # noqa: E402
from pipeline import load_environment  # noqa: E402

DATASETS = tuple(LINK_COLUMNS)
OUTPUT_FILE = "CGPS1_CGPS10_links_ct_quality{suffix}.csv"


def normalize_id(value: object) -> str:
    """Patient id as a comparable string: stripped, and without leading zeros if it is a number (``0730`` -> ``730``)."""
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return (text.lstrip("0") or "0") if text.isdigit() else text


def excluded_scans(exclusion: pd.DataFrame, dataset: str) -> dict[str, str]:
    """The excluded scans of one dataset with the reason.

    Args:
        exclusion: Table from ``analyse_ct_quality.py`` with ``patient_id``, ``k``, ``cnr`` and ``excluded``.
        dataset: Dataset name for the reason, e.g. ``CGPS1``.

    Returns:
        Normalized patient id to the reason, e.g. ``CT quality CGPS1 (k = 12, CNR = 4.31)``.
    """
    flagged = exclusion[exclusion["excluded"].astype(str).str.lower().isin(["true", "1"])]
    return {
        normalize_id(pid): f"CT quality {dataset} (k = {k:g}, CNR = {cnr:.2f})"
        for pid, k, cnr in zip(flagged["patient_id"], flagged["k"], flagged["cnr"])
    }


def quality_links(links: pd.DataFrame, excluded: dict[str, dict[str, str]]) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """The links with an excluded scan at either examination, in the format of ``clean_links.py --exclude``.

    Args:
        links: Links table with the ids in ``CGPS1`` and ``CGPS10`` as strings.
        excluded: Dataset to the output of ``excluded_scans``.

    Returns:
        One row per link to remove with ``CGPS1``, ``CGPS10`` (as in ``links``) and ``reason``, and per dataset the
        excluded ids that are in no link.
    """
    rows = []
    for _, link in links.iterrows():
        reasons = [
            excluded[dataset][key]
            for dataset in DATASETS
            if (key := normalize_id(link[dataset])) in excluded.get(dataset, {})
        ]
        if reasons:
            rows.append({dataset: link[dataset] for dataset in DATASETS} | {"reason": "; ".join(reasons)})
    table = pd.DataFrame(rows, columns=[*DATASETS, "reason"])
    unlinked = {
        dataset: sorted(set(scans) - set(links[dataset].map(normalize_id)), key=lambda p: (len(p), p))
        for dataset, scans in excluded.items()
    }
    return table, unlinked


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Write the links with a scan excluded by the CT quality analysis.")
    parser.add_argument("--k-only", action="store_true",
                        help="Use the exclusion tables of analyse_ct_quality.py --k-only. The output gets a '_k_only' "
                             "suffix.")
    return parser.parse_args()


def main() -> None:
    """Write the links to remove and print what to run next."""
    args = parse_args()
    root, _ = load_environment()
    df_dir = os.path.join(root, "df")
    suffix = "_k_only" if args.k_only else ""

    links_path = os.path.join(df_dir, LINKS_FILE)
    if not os.path.isfile(links_path):
        raise SystemExit(f"[ERROR] Links table not found: {links_path}. Run LVM_thickness/main_pipeline.py first.")
    links = pd.read_csv(links_path, dtype={dataset: str for dataset in DATASETS})

    excluded = {}
    for dataset in DATASETS:
        path = os.path.join(df_dir, "preprocessing", f"{dataset}_ct_quality_exclusion{suffix}.csv")
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] {path} not found; run preprocessing/ct_quality_checks.py and "
                             f"preprocessing/analyse_ct_quality.py --dataset {dataset}{' --k-only' if args.k_only else ''}"
                             f" first.")
        excluded[dataset] = excluded_scans(pd.read_csv(path, dtype={"patient_id": str}), dataset)
        print(f"{dataset}: {len(excluded[dataset])} excluded scans in {path}")

    table, unlinked = quality_links(links, excluded)
    for dataset, ids in unlinked.items():
        if ids:
            print(f"[WARN] {len(ids)} excluded {dataset} scans are in no link: {', '.join(ids)}")

    out_path = os.path.join(df_dir, OUTPUT_FILE.format(suffix=suffix))
    table.to_csv(out_path, index=False)
    print(f"\n{len(table)} of {len(links)} links have an excluded scan; saved to {out_path}")
    if len(table):
        print(table.to_string(index=False))
    print(f"\nRemove them with: uv run comparative_analysis/clean_links.py --exclude "
          f"{os.path.relpath(out_path, root)} --dry-run")


if __name__ == "__main__":
    main()
