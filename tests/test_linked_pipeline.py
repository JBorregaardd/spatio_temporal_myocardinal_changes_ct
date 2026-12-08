"""Tests of running the pipeline on the CGPS1 and CGPS10 scans of the baseline/follow-up links table."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "LVM_thickness"))

from main_pipeline import Job, link_jobs, links_with_status, select_jobs  # noqa: E402
from pipeline import DataSource, PatientPaths, dataset_source, index_scans, scan_name  # noqa: E402

PREFIXES = {"CGPS1": "CGPS-1-august-2026", "CGPS10": "CGPS-10y-august-2026"}
IMAGE_PATTERNS = {"CGPS1": "CGPS-1-august-2026_{id}_*.nii.gz", "CGPS10": "CGPS-10y-august-2026_{id}_*_volume_1.nii.gz"}
SEGMENTATION_FILE = "segmentations/heartchambers_highres.nii.gz"


def make_scan(root: Path, dataset: str, scan: str, image: bool = True, segmentation: bool = True) -> None:
    """Create the image and/or segmentation file of a scan in the remote CGPS layout."""
    if image:
        (root / dataset / "NIFTI").mkdir(parents=True, exist_ok=True)
        (root / dataset / "NIFTI" / f"{scan}.nii.gz").touch()
    if segmentation:
        folder = root / dataset / "seg" / scan / "segmentations"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "heartchambers_highres.nii.gz").touch()
        (folder / "aorta.nii.gz").touch()


def sources(root: Path) -> dict[str, DataSource]:
    """The data sources of both datasets in ``root``."""
    return {
        dataset: DataSource(
            str(root / dataset / "NIFTI"),
            str(root / dataset / "seg"),
            image_pattern=IMAGE_PATTERNS[dataset],
            segmentation_pattern=f"{PREFIXES[dataset]}_{{id}}_*/{SEGMENTATION_FILE}",
        )
        for dataset in PREFIXES
    }


def links(*rows: tuple[str, str, str, str]) -> pd.DataFrame:
    """A links table as made by ``compare.link_table`` from (CGPS1 id, CGPS1 scan, CGPS10 id, CGPS10 scan) rows."""
    return pd.DataFrame(rows, columns=["CGPS1", "CGPS1_scan", "CGPS10", "CGPS10_scan"])


def test_scan_name_is_the_first_path_part_without_extension() -> None:
    folder = "/data/seg"
    assert scan_name(f"{folder}/CGPS-1-august-2026_00001_SERIES0005/{SEGMENTATION_FILE}", folder) == (
        "CGPS-1-august-2026_00001_SERIES0005"
    )
    assert scan_name("/data/NIFTI/CGPS-1-august-2026_00001_SERIES0005.nii.gz", "/data/NIFTI") == (
        "CGPS-1-august-2026_00001_SERIES0005"
    )


def test_index_scans_keeps_every_series_of_a_patient(tmp_path: Path) -> None:
    for series in ["SERIES0005", "SERIES0007"]:
        make_scan(tmp_path, "CGPS1", f"CGPS-1-august-2026_00001_{series}")
    source = sources(tmp_path)["CGPS1"]

    index = index_scans(source.segmentation_folder, source.segmentation_pattern)

    assert sorted(index) == [
        ("00001", "CGPS-1-august-2026_00001_SERIES0005"),
        ("00001", "CGPS-1-august-2026_00001_SERIES0007"),
    ]


def test_link_jobs_use_the_linked_series_and_one_folder_per_dataset(tmp_path: Path) -> None:
    for scan in ["CGPS-1-august-2026_00001_SERIES0005", "CGPS-1-august-2026_00001_SERIES0007"]:
        make_scan(tmp_path, "CGPS1", scan)
    make_scan(tmp_path, "CGPS10", "CGPS-10y-august-2026_0730_SERIES0004_volume_1")
    table = links(
        ("00001", "CGPS-1-august-2026_00001_SERIES0007", "0730", "CGPS-10y-august-2026_0730_SERIES0004_volume_1")
    )
    output_dirs = {"CGPS1": str(tmp_path / "out" / "CGPS1_0mm"), "CGPS10": str(tmp_path / "out" / "CGPS10_0mm")}

    jobs = link_jobs(table, sources(tmp_path), output_dirs)

    assert [(job.dataset, job.paths.patient_id, job.problem) for job in jobs] == [
        ("CGPS1", "00001", ""),
        ("CGPS10", "0730", ""),
    ]
    assert jobs[0].paths.image == str(tmp_path / "CGPS1" / "NIFTI" / "CGPS-1-august-2026_00001_SERIES0007.nii.gz")
    assert jobs[0].paths.segmentation == str(
        tmp_path / "CGPS1" / "seg" / "CGPS-1-august-2026_00001_SERIES0007" / SEGMENTATION_FILE
    )
    assert jobs[0].paths.save_dir == str(tmp_path / "out" / "CGPS1_0mm" / "00001")
    assert jobs[1].paths.save_dir == str(tmp_path / "out" / "CGPS10_0mm" / "0730")


def test_link_jobs_report_missing_files_and_run_a_shared_scan_once(tmp_path: Path) -> None:
    make_scan(tmp_path, "CGPS1", "CGPS-1-august-2026_00001_SERIES0005")
    make_scan(tmp_path, "CGPS10", "CGPS-10y-august-2026_0730_SERIES0004_volume_1", segmentation=False)
    make_scan(tmp_path, "CGPS10", "CGPS-10y-august-2026_0731_SERIES0002_volume_1")
    table = links(
        ("00001", "CGPS-1-august-2026_00001_SERIES0005", "0730", "CGPS-10y-august-2026_0730_SERIES0004_volume_1"),
        ("00001", "CGPS-1-august-2026_00001_SERIES0005", "0731", "CGPS-10y-august-2026_0731_SERIES0002_volume_1"),
    )
    output_dirs = {dataset: str(tmp_path / "out" / dataset) for dataset in PREFIXES}

    jobs = link_jobs(table, sources(tmp_path), output_dirs)

    assert [(job.dataset, job.paths.patient_id) for job in jobs] == [
        ("CGPS1", "00001"),
        ("CGPS10", "0730"),
        ("CGPS10", "0731"),
    ]
    assert jobs[1].problem.startswith("no segmentation file(s) of scan CGPS-10y-august-2026_0730_SERIES0004_volume_1")
    assert not jobs[0].problem and not jobs[2].problem


def test_is_done_needs_the_same_image(tmp_path: Path) -> None:
    paths = PatientPaths("00001", "/nifti/CGPS-1-august-2026_00001_SERIES0007.nii.gz", "/seg", str(tmp_path))
    assert not paths.is_done()

    Path(paths.done_marker).write_text(json.dumps({"patient_id": "00001"}))
    assert paths.is_done()

    Path(paths.done_marker).write_text(json.dumps({"image": "/other/CGPS-1-august-2026_00001_SERIES0007.nii.gz"}))
    assert paths.is_done()

    Path(paths.done_marker).write_text(json.dumps({"image": "/nifti/CGPS-1-august-2026_00001_SERIES0005.nii.gz"}))
    assert not paths.is_done()


def test_links_with_status_reads_the_run_folders(tmp_path: Path) -> None:
    done = PatientPaths("00001", "/nifti/a.nii.gz", "/seg/a", str(tmp_path / "00001"))
    Path(done.save_dir).mkdir()
    Path(done.done_marker).write_text(json.dumps({"image": done.image}))
    jobs = [
        Job("CGPS1", done),
        Job("CGPS10", PatientPaths("0730", "/nifti/b.nii.gz", "/seg/b", str(tmp_path / "0730")), "no image"),
        Job("CGPS1", PatientPaths("00003", "/nifti/c.nii.gz", "/seg/c", str(tmp_path / "00003"))),
    ]
    table = links(("00001", "a", "0730", "b"), ("00003", "c", "0696", "d"))

    status = links_with_status(table, jobs)

    assert status["CGPS1_status"].tolist() == ["done", "not_done"]
    assert status["CGPS10_status"].tolist() == ["missing_input", "not_done"]
    assert "CGPS1_status" not in table


def test_select_jobs_applies_patients_and_limit() -> None:
    ids = [("CGPS1", "1"), ("CGPS10", "2"), ("CGPS1", "3")]
    jobs = [Job(dataset, PatientPaths(pid, "", "", "")) for dataset, pid in ids]
    args = argparse.Namespace(patients=["2", "3"], shard=None, limit=1)

    assert [job.paths.patient_id for job in select_jobs(args, jobs)] == ["2"]
    with pytest.raises(SystemExit, match="9"):
        select_jobs(argparse.Namespace(patients=["9"], shard=None, limit=None), jobs)


def test_dataset_source_reads_the_prefixed_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "CGPS1_IMAGE_FOLDER": "/nifti",
        "CGPS1_IMAGE_PATTERN": "{id}.nii.gz",
        "CGPS1_SEGMENTATION_FOLDER": "/seg",
        "CGPS1_SEGMENTATION_PATTERN": "{id}/heart.nii.gz",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("CGPS10_IMAGE_FOLDER", raising=False)

    assert dataset_source("CGPS1") == DataSource("/nifti", "/seg", "{id}.nii.gz", "{id}/heart.nii.gz")
    with pytest.raises(SystemExit, match="CGPS10_IMAGE_FOLDER"):
        dataset_source("CGPS10")
