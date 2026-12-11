#################################################################################################################################################
# This script cleans the links table after LVM_thickness/main_pipeline.py has run, so that only subjects with a finished pipeline run at
# both examinations are left.
# It reads <PROJECT_ROOT>/df/CGPS1_CGPS10_links.csv (written by main_pipeline.py) and checks the status of each linked scan again in the
# run folders output/CGPS1_<mm>mm/<id>/ and output/CGPS10_<mm>mm/<id>/: done (done.json made from the linked scan), failed (folder without
# done.json), missing_input (no image or segmentation, from the table), not_run (no folder) or other_scan (done.json from another scan).
# A link is kept only if both scans are done. The removed links are saved with the reason in df/CGPS1_CGPS10_links_removed.csv, the links
# table keeps only the good links, and the output folders of the removed links (e.g. the finished CGPS1 scan of a failed CGPS10 scan) and
# folders that are in no link are deleted from output/<dataset>_<mm>mm/, so they are left out of main_statistics_df.py.
# Then the number of patient folders of CGPS1 and CGPS10 is compared. If it differs, every link and folder is checked and the problems are
# printed: ids linked more than once, folders without a link and links without a finished folder.
# Every change is printed: each folder before it is deleted and each table that is written (--dry-run only lists them). The links table
# as it was before is saved first in df/CGPS1_CGPS10_links_before_clean_<date_time>.csv.
# With --exclude <csv> (a table with the CGPS1 and CGPS10 ids of links and a reason, e.g. df/CGPS1_CGPS10_links_non_diastasis.csv of
# side_project/valve_planes/diastasis_review.py collect) those links are removed too, with the reason from the file, the same way.
# e.g. uv run comparative_analysis/clean_links.py --dry-run     (only report)
#      uv run comparative_analysis/clean_links.py
#      uv run comparative_analysis/clean_links.py --exclude df/CGPS1_CGPS10_links_non_diastasis.csv --dry-run
#################################################################################################################################################

import os
import sys
import json
import time
import shutil
import argparse
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))

from compare import LINK_COLUMNS, LINKS_FILE  # noqa: E402
from pipeline import AORTA_EXCLUSION_MM, DONE_MARKER, load_environment, nifti_stem, run_output_dir  # noqa: E402

DATASETS = tuple(LINK_COLUMNS)
REMOVED_FILE = "CGPS1_CGPS10_links_removed.csv"
BACKUP_FILE = "CGPS1_CGPS10_links_before_clean_{stamp}.csv"
LOG_FILE = "pipeline.log"


def scan_status(run_dir: str, patient_id: str, scan: str | None, table_status: str | None = None) -> str:
    """Status of one linked scan, read from its folder in the run folder.

    Args:
        run_dir: The dataset's run folder, e.g. ``output/CGPS1_0mm``.
        patient_id: The scan's patient id.
        scan: The linked NIFTI file name without extension, or ``None`` if unknown.
        table_status: The status the links table gives the scan; only ``missing_input`` is taken from it.

    Returns:
        ``done``, ``other_scan``, ``failed``, ``missing_input`` or ``not_run``.
    """
    folder = os.path.join(run_dir, patient_id)
    marker = os.path.join(folder, DONE_MARKER)
    if os.path.isfile(marker):
        try:
            with open(marker) as f:
                recorded = json.load(f).get("image")
        except (OSError, ValueError):
            return "failed"
        if recorded is None or not scan or nifti_stem(os.path.basename(recorded)) == scan:
            return "done"
        return "other_scan"
    if table_status == "missing_input":
        return "missing_input"
    return "failed" if os.path.isdir(folder) else "not_run"


def read_exclusions(path: str) -> dict[tuple[str, str], str]:
    """Links to remove from a table with their ids in ``CGPS1`` and ``CGPS10`` and, if there, a ``reason`` column.

    Args:
        path: CSV file, e.g. ``df/CGPS1_CGPS10_links_non_diastasis.csv``.

    Returns:
        (CGPS1 id, CGPS10 id) to the reason (``excluded in <file>`` when the file gives none).

    Raises:
        SystemExit: If the file or its id columns are missing.
    """
    if not os.path.isfile(path):
        raise SystemExit(f"Exclusion file not found: {path}")
    table = pd.read_csv(path, dtype={dataset: str for dataset in DATASETS}, keep_default_na=False)
    missing = [dataset for dataset in DATASETS if dataset not in table]
    if missing:
        raise SystemExit(f"{path} has no {', '.join(missing)} column")
    default = f"excluded in {os.path.basename(path)}"
    reasons = table["reason"] if "reason" in table else pd.Series("", index=table.index)
    return {
        tuple(str(row[dataset]).strip() for dataset in DATASETS): reason or default
        for (_, row), reason in zip(table.iterrows(), reasons)
    }


def check_links(
    links: pd.DataFrame, run_dirs: dict[str, str], exclusions: dict[tuple[str, str], str] | None = None
) -> pd.DataFrame:
    """The links table with the status of each scan from the run folders, whether the link is kept and why not.

    Args:
        links: Links table with the ids in ``<dataset>`` and, if there, the scans in ``<dataset>_scan`` and the
            status from ``main_pipeline.py`` in ``<dataset>_status``.
        run_dirs: Run folder of each dataset.
        exclusions: (CGPS1 id, CGPS10 id) of links to remove as well, to the reason, from ``read_exclusions``.

    Returns:
        A copy of the table with ``<dataset>_status`` from the run folders, ``keep`` (both scans done) and ``reason``
        (e.g. ``CGPS10 failed``; empty for kept links).
    """
    checked = links.copy()
    for dataset in DATASETS:
        empty = pd.Series(None, index=checked.index)
        scans = checked[f"{dataset}_scan"] if f"{dataset}_scan" in checked else empty
        statuses = checked[f"{dataset}_status"] if f"{dataset}_status" in checked else empty
        checked[f"{dataset}_status"] = [
            scan_status(run_dirs[dataset], pid, None if pd.isna(scan) else scan, None if pd.isna(status) else status)
            for pid, scan, status in zip(checked[dataset], scans, statuses)
        ]
    exclusions = exclusions or {}
    reasons = []
    for _, row in checked.iterrows():
        parts = [f"{dataset} {row[f'{dataset}_status']}" for dataset in DATASETS if row[f"{dataset}_status"] != "done"]
        excluded = exclusions.get(tuple(str(row[dataset]).strip() for dataset in DATASETS))
        reasons.append(", ".join(parts + ([excluded] if excluded else [])))
    checked["reason"] = reasons
    checked["keep"] = checked["reason"] == ""
    return checked


def patient_folders(run_dir: str) -> set[str]:
    """Ids of the patient folders in a run folder: subfolders with a ``done.json`` or ``pipeline.log``."""
    if not os.path.isdir(run_dir):
        return set()
    return {
        entry.name
        for entry in os.scandir(run_dir)
        if entry.is_dir()
        and any(os.path.isfile(os.path.join(entry.path, name)) for name in (DONE_MARKER, LOG_FILE))
    }


def folders_to_exclude(checked: pd.DataFrame, run_dirs: dict[str, str]) -> dict[str, dict[str, str]]:
    """The patient folders of each dataset that belong to no kept link, with the reason.

    Args:
        checked: Links table from ``check_links``.
        run_dirs: Run folder of each dataset.

    Returns:
        Dataset to {patient id: reason}.
    """
    kept = checked[checked["keep"]]
    removed = checked[~checked["keep"]]
    excluded: dict[str, dict[str, str]] = {}
    for dataset in DATASETS:
        reasons = dict(zip(removed[dataset], "link removed (" + removed["reason"] + ")"))
        extra = patient_folders(run_dirs[dataset]) - set(kept[dataset])
        excluded[dataset] = {pid: reasons.get(pid, "not in the links table") for pid in sorted(extra)}
    return excluded


def count_problems(kept: pd.DataFrame, folders: dict[str, set[str]]) -> list[str]:
    """Why the two datasets do not have the same number of patient folders after cleaning.

    Args:
        kept: The kept links.
        folders: Ids of the patient folders of each dataset after cleaning.

    Returns:
        One message per problem: ids linked more than once, folders in no kept link and kept links without a
        finished folder.
    """
    problems = []
    for dataset in DATASETS:
        other = next(d for d in DATASETS if d != dataset)
        repeated = kept[kept[dataset].duplicated(keep=False)]
        for pid, rows in repeated.groupby(dataset):
            problems.append(f"{dataset} {pid} is linked to {len(rows)} {other} scans: {', '.join(rows[other])}")
        for pid in sorted(folders[dataset] - set(kept[dataset])):
            problems.append(f"{dataset} folder {pid} is in no kept link")
        for pid in sorted(set(kept[dataset]) - folders[dataset]):
            problems.append(f"{dataset} {pid} is in a kept link but has no finished folder")
    return problems


def delete_folders(run_dir: str, patient_ids: list[str]) -> list[str]:
    """Delete patient folders in ``run_dir``, printing each folder before it is deleted.

    Args:
        run_dir: The dataset's run folder.
        patient_ids: Ids of the folders to delete.

    Returns:
        The ids that were deleted.
    """
    deleted = []
    for pid in patient_ids:
        folder = os.path.join(run_dir, pid)
        if not os.path.isdir(folder):
            continue
        print(f"  DELETING {folder}")
        shutil.rmtree(folder)
        deleted.append(pid)
    return deleted


def write_table(table: pd.DataFrame, path: str) -> None:
    """Write ``table`` to ``path`` as csv in one step, so a reader never sees a half-written file."""
    tmp = f"{path}.{os.getpid()}.tmp"
    table.to_csv(tmp, index=False)
    os.replace(tmp, path)


if __name__ == "__main__":
    root, _ = load_environment()

    parser = argparse.ArgumentParser(
        description="Remove the links without a finished pipeline run at both examinations."
    )
    parser.add_argument("--aorta-exclusion-mm", type=float, default=AORTA_EXCLUSION_MM,
                        help=f"Aortic exclusion distance of the runs (default: {AORTA_EXCLUSION_MM}).")
    parser.add_argument("--output-dir", default=None,
                        help="Parent of the run folders (default: <PROJECT_ROOT>/output).")
    parser.add_argument("--dry-run", action="store_true", help="Only report; change no table and delete no folder.")
    parser.add_argument("--exclude", default=None,
                        help="CSV with the CGPS1 and CGPS10 ids (and a reason) of links to remove as well, e.g. "
                             "df/CGPS1_CGPS10_links_non_diastasis.csv from diastasis_review.py collect.")
    args = parser.parse_args()
    exclusions = read_exclusions(args.exclude) if args.exclude else {}

    links_path = os.path.join(root, "df", LINKS_FILE)
    if not os.path.isfile(links_path):
        raise SystemExit(f"Links table not found: {links_path}. Run LVM_thickness/main_pipeline.py first.")
    links = pd.read_csv(links_path, dtype={dataset: str for dataset in DATASETS})
    run_dirs = {
        dataset: run_output_dir(root, dataset, args.aorta_exclusion_mm, args.output_dir) for dataset in DATASETS
    }

    before = {dataset: len(patient_folders(run_dirs[dataset])) for dataset in DATASETS}
    print(f"Before: {len(links)} links; patient folders: "
          + ", ".join(f"{dataset} {n} ({run_dirs[dataset]})" for dataset, n in before.items()))

    if exclusions:
        linked = set(zip(links[DATASETS[0]].astype(str).str.strip(), links[DATASETS[1]].astype(str).str.strip()))
        in_table = len(set(exclusions) & linked)
        print(f"Exclusions: {len(exclusions)} links in {args.exclude}, {in_table} in the links table")
    checked = check_links(links, run_dirs, exclusions)
    kept = checked[checked["keep"]].drop(columns=["keep", "reason"])
    removed = checked[~checked["keep"]].drop(columns=["keep"])
    print(f"\nLinks kept: {len(kept)}  removed: {len(removed)}")
    if len(removed):
        print(removed[[*DATASETS, "reason"]].to_string(index=False))

    excluded = folders_to_exclude(checked, run_dirs)
    for dataset, folders in excluded.items():
        if folders:
            print(f"\n{dataset}: {len(folders)} folder(s) to delete in {run_dirs[dataset]}:")
            for pid, reason in folders.items():
                print(f"  {pid}: {reason}")

    if args.dry_run:
        folders_after = {
            dataset: patient_folders(run_dirs[dataset]) - set(excluded[dataset]) for dataset in DATASETS
        }
        print("\nDry run: nothing was deleted or written.")
    else:
        print("\nChanges:")
        backup_path = os.path.join(root, "df", BACKUP_FILE.format(stamp=time.strftime("%Y%m%d_%H%M%S")))
        write_table(links, backup_path)
        print(f"  WROTE {backup_path} (the links table before cleaning, {len(links)} links)")
        for dataset, folders in excluded.items():
            delete_folders(run_dirs[dataset], list(folders))
        removed_path = os.path.join(root, "df", REMOVED_FILE)
        if os.path.isfile(removed_path):
            earlier = pd.read_csv(removed_path, dtype={dataset: str for dataset in DATASETS})
            removed = pd.concat([earlier, removed]).drop_duplicates(subset=list(DATASETS), keep="last")
        write_table(removed, removed_path)
        print(f"  WROTE {removed_path} ({len(removed)} removed links with the reason)")
        write_table(kept, links_path)
        print(f"  WROTE {links_path} ({len(kept)} kept links; replaces the table with {len(links)} links)")
        folders_after = {dataset: patient_folders(run_dirs[dataset]) for dataset in DATASETS}

    after = {dataset: len(folders) for dataset, folders in folders_after.items()}
    print(f"\n{'Would be after' if args.dry_run else 'After'}: patient folders: "
          + ", ".join(f"{dataset} {n}" for dataset, n in after.items()) + f"; kept links: {len(kept)}")
    problems = count_problems(kept, folders_after)
    if not problems and len(set(after.values())) == 1:
        print("OK: both datasets have one folder per kept link.")
    else:
        print("[WARN] The folders and kept links do not match. Checking every link and folder:")
        for problem in problems:
            print(f"  {problem}")
        if not problems:
            print("  No single link or folder explains it.")
