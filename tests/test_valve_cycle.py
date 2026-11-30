"""Tests for the volume and valve plots over the R-R interval of the CFA-2 scans."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from typer.testing import CliRunner

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "side_project" / "valve_planes"))

import valve_cycle  # noqa: E402
from valve_cycle import closed_curve, cycle_summary, cycle_table, read_classifications  # noqa: E402

PHASES = np.arange(0, 100, 5.0)


def write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """Write a classify CSV and volume curves of two patients; aortic open at 10-30%, mitral open at 45-85%."""
    rows, curves = [], []
    for patient, failed_phase in (("CFA-2_0001", None), ("CFA-2_0002", 50.0)):
        for phase in PHASES:
            aortic, mitral = 10 <= phase <= 30, 45 <= phase <= 85
            row = {"scan_id": f"{patient}_{phase:02.0f}", "image": "x.nii.gz"}
            for valve, is_open in (("aortic", aortic), ("mitral", mitral)):
                row[valve] = "open" if is_open else "closed"
                row[f"{valve}_p_open"] = 0.9 if is_open else 0.1
            if phase == failed_phase:
                row["mitral"], row["mitral_p_open"] = "failed", ""
            rows.append(row)
            curves.append(
                {
                    "patient_id": patient,
                    "series": "grid",
                    "phase_pct": phase,
                    "lv_volume_ml": 150 - 80 * np.sin(np.pi * min(phase, 70) / 70),
                    "la_volume_ml": 60.0,
                }
            )
        curves.append(
            {"patient_id": patient, "series": "best", "phase_pct": 74.0, "lv_volume_ml": 120.0, "la_volume_ml": 55.0}
        )
    rows.append(
        {
            "scan_id": "CFA-2_0001_81%",
            "aortic": "closed",
            "aortic_p_open": 0.1,
            "mitral": "open",
            "mitral_p_open": 0.9,
            "image": "x.nii.gz",
        }
    )
    classify_path, curves_path = tmp_path / "run.csv", tmp_path / "volume_curves.csv"
    pd.DataFrame(rows).to_csv(classify_path, index=False)
    pd.DataFrame(curves).to_csv(curves_path, index=False)
    return classify_path, curves_path


def test_read_classifications_parses_grid_scan_ids(tmp_path: Path) -> None:
    classify_path, _ = write_inputs(tmp_path)
    table = read_classifications(classify_path)
    assert len(table) == 40
    assert table["phase_pct"].iloc[1] == 5.0
    assert np.isnan(
        table.loc[(table["patient_id"] == "CFA-2_0002") & (table["phase_pct"] == 50), "mitral_p_open"]
    ).all()


def test_cycle_summary_counts_valve_states(tmp_path: Path) -> None:
    classify_path, curves_path = write_inputs(tmp_path)
    table = cycle_table(pd.read_csv(curves_path), read_classifications(classify_path))
    summary = cycle_summary(table).set_index("patient_id")
    first = summary.loc["CFA-2_0001"]
    assert first["n_aortic_open"] == 5 and first["n_mitral_open"] == 9 and first["n_both_open"] == 0
    assert first["n_both_closed"] == 6 and first["n_failed"] == 0
    assert first["ed_phase_pct"] == 0 and first["es_phase_pct"] == 35
    assert summary.loc["CFA-2_0002", "n_failed"] == 1


def test_closed_curve_wraps_to_the_next_r_wave() -> None:
    x, y = closed_curve(pd.Series([0.0, 50.0]), pd.Series([100.0, 60.0]))
    assert list(x) == [0, 50, 100] and list(y) == [100, 60, 100]


def test_cli_writes_figures_and_tables(tmp_path: Path, monkeypatch) -> None:
    classify_path, curves_path = write_inputs(tmp_path)
    monkeypatch.setenv("VALVE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GLOVITA_DIR", str(tmp_path))
    monkeypatch.setenv("VALVE_RESULTS_DIR", str(tmp_path / "results"))
    out = tmp_path / "out"
    result = CliRunner().invoke(
        valve_cycle.app,
        ["--classifications", str(classify_path), "--curves", str(curves_path), "--output", str(out), "--n", "1"],
    )
    assert result.exit_code == 0, result.output
    assert (out / "cycle_CFA-2_0001.png").is_file() and not (out / "cycle_CFA-2_0002.png").exists()
    assert len(pd.read_csv(out / "cycle_summary.csv")) == 2


def test_cli_reads_classify_csv_from_results_then_legacy_folder(tmp_path: Path, monkeypatch) -> None:
    classify_path, curves_path = write_inputs(tmp_path)
    legacy = tmp_path / "data" / "classify" / "CFA"
    legacy.mkdir(parents=True)
    classify_path.rename(legacy / "CFA.csv")
    monkeypatch.setenv("VALVE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GLOVITA_DIR", str(tmp_path))
    monkeypatch.setenv("VALVE_RESULTS_DIR", str(tmp_path / "results"))
    result = CliRunner().invoke(valve_cycle.app, ["--curves", str(curves_path), "--n", "1"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "results" / "classify" / "CFA" / "cycle" / "cycle_CFA-2_0001.png").is_file()


def test_plot_filmstrip_counts_found_images(tmp_path: Path) -> None:
    from PIL import Image

    classify_path, curves_path = write_inputs(tmp_path)
    table = cycle_table(pd.read_csv(curves_path), read_classifications(classify_path))
    phases = table[table["patient_id"] == "CFA-2_0001"]
    planes = tmp_path / "planes"
    planes.mkdir()
    for phase in (0, 35):
        for valve in ("aortic", "mitral"):
            Image.fromarray(np.full((16, 16), 100, dtype=np.uint8)).save(
                planes / f"CFA-2_0001_{phase:02d}_{valve}_en_face.png"
            )
    out = tmp_path / "filmstrip.png"
    assert valve_cycle.plot_filmstrip(phases, planes, out) == 4
    assert out.stat().st_size > 0
