"""Tests for the manual review of the linked CGPS1 and CGPS10 scans not classified as diastasis."""
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "side_project" / "valve_planes"))

from diastasis_review import (  # noqa: E402
    check_summary,
    decide_links,
    decide_scans,
    manual_state,
    scans_with_planes,
    select_scans,
)

ALL_PLANES = {"1", "2", "3", "4", "5"}


def classified() -> pd.DataFrame:
    """Classify CSV with two diastasis scans, one systolic, one end-diastolic and one failed."""
    return pd.DataFrame(
        {
            "scan_id": ["1", "2", "3", "4", "5"],
            "aortic": ["closed", "closed", "open", "closed", "failed"],
            "mitral": ["open", "open", "closed", "closed", "open"],
        }
    )


def test_select_takes_every_non_diastasis_scan_and_a_sample_of_diastasis() -> None:
    selection = select_scans(classified(), n_check=1, seed=0, with_planes=ALL_PLANES)
    assert set(selection.loc[selection["role"] == "review", "scan_id"]) == {"3", "4", "5"}
    check = selection.loc[selection["role"] == "check", "scan_id"]
    assert len(check) == 1 and check.iloc[0] in {"1", "2"}
    assert len(select_scans(classified(), n_check=10, seed=0, with_planes=ALL_PLANES)) == 5


def test_manual_state() -> None:
    assert manual_state(None) == "unlabelled"
    assert manual_state({"aortic": "closed", "mitral": ""}) == "unlabelled"
    assert manual_state({"aortic": "closed", "mitral": "open"}) == "diastasis"
    assert manual_state({"aortic": "closed", "mitral": "unclear"}) == "other"


def test_scan_is_kept_when_tool_or_manual_says_diastasis() -> None:
    table = classified()
    selection = select_scans(table, n_check=1, seed=0, with_planes=ALL_PLANES)
    labels = {
        "3": {"aortic": "closed", "mitral": "open"},
        "4": {"aortic": "closed", "mitral": "closed"},
        "1": {"aortic": "open", "mitral": "closed"},
        "2": {"aortic": "open", "mitral": "closed"},
    }
    decisions = dict(zip(*decide_scans(table, selection, labels)[["scan_id", "decision"]].T.values))
    assert decisions == {"1": "keep", "2": "keep", "3": "keep", "4": "remove", "5": "pending"}


def test_link_is_removed_when_either_scan_is_removed_or_missing() -> None:
    scans = pd.DataFrame(
        {
            "dataset": ["CGPS1", "CGPS10", "CGPS1", "CGPS10", "CGPS1", "CGPS10", "CGPS1"],
            "scan_id": ["a", "A", "b", "B", "c", "C", "d"],
            "decision": ["keep", "keep", "keep", "remove", "keep", "pending", "keep"],
            "manual_state": [""] * 7,
        }
    )
    links = pd.DataFrame({"CGPS1": ["a", "b", "c", "d"], "CGPS10": ["A", "B", "C", "D"]})
    out = decide_links(links, scans)
    assert list(out["decision"]) == ["keep", "remove", "pending", "remove"]
    assert list(out["reason"]) == ["", "CGPS10 not diastasis", "CGPS10 not labelled yet", "CGPS10 not classified"]


def test_check_summary_counts_manual_agreement() -> None:
    scans = pd.DataFrame(
        {
            "dataset": ["CGPS1"] * 4,
            "role": ["check", "check", "check", "review"],
            "manual_state": ["diastasis", "other", "unlabelled", "other"],
        }
    )
    row = check_summary(scans).iloc[0]
    assert (row["sampled"], row["labelled"], row["manual_diastasis"], row["share_correct"]) == (3, 2, 1, 0.5)


def test_scan_without_planes_is_removed_and_named_in_the_link_reason(tmp_path: Path) -> None:
    for scan_id in ("1", "2", "3", "4"):
        (tmp_path / f"{scan_id}_valves.json").write_text("{}")
    with_planes = scans_with_planes(tmp_path)
    assert with_planes == {"1", "2", "3", "4"}
    table = classified()
    selection = select_scans(table, n_check=0, seed=0, with_planes=with_planes)
    assert dict(zip(selection["scan_id"], selection["role"]))["5"] == "no_planes"
    scans = decide_scans(table, selection, {}).assign(dataset="CGPS10")
    assert scans.set_index("scan_id").loc["5", "decision"] == "remove"
    keep = pd.DataFrame({"dataset": ["CGPS1"], "scan_id": ["a"], "decision": ["keep"], "manual_state": [""]})
    out = decide_links(pd.DataFrame({"CGPS1": ["a"], "CGPS10": ["5"]}), pd.concat([keep, scans]))
    assert (out["decision"].iloc[0], out["reason"].iloc[0]) == ("remove", "CGPS10 no valve planes")
