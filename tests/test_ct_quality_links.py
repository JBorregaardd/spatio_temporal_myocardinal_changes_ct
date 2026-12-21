"""Tests of the links with a scan excluded by the CT quality analysis."""
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "preprocessing"))
sys.path.insert(0, str(REPO_ROOT / "comparative_analysis"))

from clean_links import read_exclusions  # noqa: E402
from ct_quality_links import excluded_scans, quality_links  # noqa: E402


def exclusion(rows: list[tuple[str, int, float, bool]]) -> pd.DataFrame:
    """An exclusion table as written by analyse_ct_quality.py."""
    return pd.DataFrame(rows, columns=["patient_id", "k", "cnr", "excluded"])


def test_excluded_scans_keeps_only_flagged_with_reason():
    """Only the excluded scans are returned, by normalized id, with k and CNR in the reason."""
    scans = excluded_scans(exclusion([("0012", 40, 4.256, True), ("0013", 0, 9.0, False)]), "CGPS1")
    assert scans == {"12": "CT quality CGPS1 (k = 40, CNR = 4.26)"}


def test_quality_links_removes_link_of_either_examination(tmp_path):
    """A link is listed when its CGPS1 or CGPS10 scan is excluded, both reasons joined, and is readable by
    clean_links.py --exclude; excluded scans without a link are reported."""
    links = pd.DataFrame({"CGPS1": ["0001", "0002", "0003", "0004"], "CGPS10": ["0101", "0102", "0103", "0104"]})
    excluded = {
        "CGPS1": excluded_scans(exclusion([("1", 5, 3.0, True), ("4", 9, 2.0, True), ("9", 1, 1.0, True)]), "CGPS1"),
        "CGPS10": excluded_scans(exclusion([("0102", 7, 4.0, True), ("0104", 3, 4.5, True)]), "CGPS10"),
    }
    table, unlinked = quality_links(links, excluded)

    assert table[["CGPS1", "CGPS10"]].values.tolist() == [["0001", "0101"], ["0002", "0102"], ["0004", "0104"]]
    assert table["reason"].iloc[2] == "CT quality CGPS1 (k = 9, CNR = 2.00); CT quality CGPS10 (k = 3, CNR = 4.50)"
    assert unlinked == {"CGPS1": ["9"], "CGPS10": []}

    path = tmp_path / "links_ct_quality.csv"
    table.to_csv(path, index=False)
    assert read_exclusions(str(path))[("0002", "0102")] == "CT quality CGPS10 (k = 7, CNR = 4.00)"
