"""Tests of cleaning the links table after the pipeline run."""
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "comparative_analysis"))
sys.path.insert(0, str(REPO_ROOT / "LVM_thickness"))

from clean_links import (  # noqa: E402
    check_links,
    count_problems,
    delete_folders,
    folders_to_exclude,
    read_exclusions,
    scan_status,
)


def finished(run_dir: Path, patient_id: str, scan: str | None = None) -> None:
    """A patient folder with a done.json, made from ``scan`` if given."""
    (run_dir / patient_id).mkdir(parents=True)
    (run_dir / patient_id / "done.json").write_text(json.dumps({"image": f"/nifti/{scan}.nii.gz"} if scan else {}))


def failed(run_dir: Path, patient_id: str) -> None:
    """A patient folder with only a pipeline log."""
    (run_dir / patient_id).mkdir(parents=True)
    (run_dir / patient_id / "pipeline.log").touch()


def run_dirs(tmp_path: Path) -> dict[str, str]:
    """The run folders of both datasets."""
    return {"CGPS1": str(tmp_path / "CGPS1_0mm"), "CGPS10": str(tmp_path / "CGPS10_0mm")}


def links(*rows: tuple[str, str]) -> pd.DataFrame:
    """A links table with the scans named after the ids."""
    table = pd.DataFrame(rows, columns=["CGPS1", "CGPS10"])
    table["CGPS1_scan"] = "scan_" + table["CGPS1"]
    table["CGPS10_scan"] = "scan_" + table["CGPS10"]
    return table


def test_scan_status(tmp_path: Path) -> None:
    finished(tmp_path, "1", "scan_1")
    finished(tmp_path, "2", "another")
    finished(tmp_path, "3")
    failed(tmp_path, "4")

    assert scan_status(str(tmp_path), "1", "scan_1") == "done"
    assert scan_status(str(tmp_path), "2", "scan_2") == "other_scan"
    assert scan_status(str(tmp_path), "3", "scan_3") == "done"
    assert scan_status(str(tmp_path), "4", "scan_4") == "failed"
    assert scan_status(str(tmp_path), "5", "scan_5", "missing_input") == "missing_input"
    assert scan_status(str(tmp_path), "5", "scan_5") == "not_run"


def test_a_failed_follow_up_removes_the_link_and_both_folders(tmp_path: Path) -> None:
    dirs = run_dirs(tmp_path)
    finished(Path(dirs["CGPS1"]), "00001", "scan_00001")
    finished(Path(dirs["CGPS10"]), "0730", "scan_0730")
    finished(Path(dirs["CGPS1"]), "00004", "scan_00004")
    failed(Path(dirs["CGPS10"]), "0733")
    finished(Path(dirs["CGPS1"]), "09999", "scan_09999")
    table = links(("00001", "0730"), ("00004", "0733"), ("00003", "0732"))
    table["CGPS1_status"] = ["done", "done", "missing_input"]

    checked = check_links(table, dirs)

    assert checked["keep"].tolist() == [True, False, False]
    assert checked["reason"].tolist() == ["", "CGPS10 failed", "CGPS1 missing_input, CGPS10 not_run"]
    assert folders_to_exclude(checked, dirs) == {
        "CGPS1": {"00004": "link removed (CGPS10 failed)", "09999": "not in the links table"},
        "CGPS10": {"0733": "link removed (CGPS10 failed)"},
    }


def test_count_problems_finds_repeated_ids_and_unmatched_folders() -> None:
    kept = links(("00001", "0730"), ("00001", "0731"), ("00002", "0732"))
    folders = {"CGPS1": {"00001", "00002", "00007"}, "CGPS10": {"0730", "0731"}}

    assert count_problems(kept, folders) == [
        "CGPS1 00001 is linked to 2 CGPS10 scans: 0730, 0731",
        "CGPS1 folder 00007 is in no kept link",
        "CGPS10 0732 is in a kept link but has no finished folder",
    ]


def test_delete_folders_deletes_only_the_given_folders(tmp_path: Path) -> None:
    run_dir = tmp_path / "CGPS1_0mm"
    failed(run_dir, "1")
    failed(run_dir, "2")

    assert delete_folders(str(run_dir), ["1", "3"]) == ["1"]
    assert not (run_dir / "1").exists()
    assert (run_dir / "2" / "pipeline.log").is_file()


def test_excluded_link_is_removed_with_its_reason_and_both_folders(tmp_path: Path) -> None:
    dirs = run_dirs(tmp_path)
    for patient_id in ("1", "2"):
        finished(Path(dirs["CGPS1"]), patient_id, f"scan_{patient_id}")
    for patient_id in ("10", "20"):
        finished(Path(dirs["CGPS10"]), patient_id, f"scan_{patient_id}")
    exclude = tmp_path / "non_diastasis.csv"
    pd.DataFrame({"CGPS1": ["2"], "CGPS10": ["20"], "reason": ["CGPS10 not diastasis"]}).to_csv(exclude, index=False)
    checked = check_links(links(("1", "10"), ("2", "20")), dirs, read_exclusions(str(exclude)))
    assert list(checked["keep"]) == [True, False]
    assert checked["reason"].iloc[1] == "CGPS10 not diastasis"
    excluded = folders_to_exclude(checked, dirs)
    assert list(excluded["CGPS1"]) == ["2"] and list(excluded["CGPS10"]) == ["20"]
