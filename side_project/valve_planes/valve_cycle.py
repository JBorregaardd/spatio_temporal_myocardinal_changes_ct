"""Plot the LV and LA volume over the R-R interval of multiphase CFA-2 scans together with the valve classifications.

Needs the chamber volumes of every phase from ``cfa/volume_curves.py`` (``<PROJECT_ROOT>/df/cfa/volume_curves.csv``) and
the classifications of the same scans from ``valve.py classify`` (``results/classify/<run>/<run>.csv``, scan
ids ``CFA-2_<id>_<phase>``). Per patient a figure shows the LV and LA blood pool volume against the point in the R-R
interval (the curve is closed from 95% to the 0% of the next beat, and the high-res best phase is marked) above a strip
with the classification (open or closed) of the aortic and mitral valve in each phase. Writes to
``results/classify/<run>/cycle/`` of the side project (``VALVE_RESULTS_DIR``):

    cycle_<patient>.png      one figure per patient
    filmstrip_<patient>.png  the valve-plane images (en face and long axis A) of every phase with the classification,
                             from the valve_planes folder of the classify run (--no-filmstrip to skip)
    cycle_phases.csv         one row per patient and phase: volumes and the classification of both valves
    cycle_summary.csv        one row per patient: ED and ES phase, the number of phases with each valve open, with both
                             open (not physiological), both closed and failed classifications

Example (with the CFA_* variables of .env.example set):
    uv run side_project/valve_planes/valve.py classify --env-prefix CFA --limit 60 --workers 8
    uv run side_project/valve_planes/valve_cycle.py
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import typer
from dotenv import load_dotenv
from matplotlib.patches import Patch

from valve import REPO_ROOT, console, load_paths
from valve_plots import BLUE_RAMP, INK_MUTED, INK_SECONDARY, SERIES, plt

VALVES = ("aortic", "mitral")
SCAN_ID = r"(?P<patient_id>CFA-2_\d+)_(?P<phase_pct>\d{2})"
CYCLE_FOLDER = "cycle"
STATE_COLORS = {"open": BLUE_RAMP[5], "closed": "#e4e3df", "failed": "white"}
FILMSTRIP_VIEWS = ("en_face", "long_axis_a")

app = typer.Typer(help=__doc__.splitlines()[0], add_completion=False)


def read_classifications(path: Path) -> pd.DataFrame:
    """Read the ``valve.py classify`` CSV of grid-phase CFA-2 scans.

    Args:
        path: ``<run>.csv`` with ``scan_id`` and per valve ``<valve>`` and ``<valve>_p_open``.

    Returns:
        One row per scan with ``patient_id``, ``phase_pct`` and per valve the label (``open``, ``closed`` or
        ``failed``) and ``<valve>_p_open`` (NaN when failed); scans whose id is not ``CFA-2_<id>_<phase>`` are dropped.
    """
    table = pd.read_csv(path, dtype={"scan_id": str})
    ids = table["scan_id"].str.extract(f"^{SCAN_ID}$")
    table = pd.concat([ids, table], axis=1).dropna(subset=["patient_id"])
    table["phase_pct"] = table["phase_pct"].astype(float)
    for valve in VALVES:
        table[f"{valve}_p_open"] = pd.to_numeric(table[f"{valve}_p_open"], errors="coerce")
    return table[["patient_id", "phase_pct", *VALVES, *(f"{valve}_p_open" for valve in VALVES)]]


def cycle_table(curves: pd.DataFrame, classifications: pd.DataFrame) -> pd.DataFrame:
    """Join the grid-phase volumes and the valve classifications.

    Args:
        curves: ``volume_curves.csv`` with ``patient_id``, ``series``, ``phase_pct``, ``lv_volume_ml`` and
            ``la_volume_ml``.
        classifications: Output of ``read_classifications``.

    Returns:
        One row per classified grid phase with the LV and LA volume and both valves' classification.
    """
    grid = curves.loc[curves["series"] == "grid", ["patient_id", "phase_pct", "lv_volume_ml", "la_volume_ml"]]
    table = classifications.merge(grid, on=["patient_id", "phase_pct"], how="left")
    return table.sort_values(["patient_id", "phase_pct"], ignore_index=True)


def cycle_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Summarise the valve states over the cycle of each patient.

    Args:
        table: Output of ``cycle_table``.

    Returns:
        One row per patient with ``n_phases``, ``ed_phase_pct`` and ``es_phase_pct`` (largest and smallest LV
        volume), ``n_aortic_open``, ``n_mitral_open``, ``n_both_open``, ``n_both_closed`` and ``n_failed`` (phases
        where either valve could not be classified).
    """
    rows = []
    for patient_id, phases in table.groupby("patient_id", sort=True):
        aortic, mitral = phases["aortic"].eq("open"), phases["mitral"].eq("open")
        closed = phases["aortic"].eq("closed") & phases["mitral"].eq("closed")
        lv = phases.dropna(subset=["lv_volume_ml"])
        rows.append(
            {
                "patient_id": patient_id,
                "n_phases": len(phases),
                "ed_phase_pct": lv.loc[lv["lv_volume_ml"].idxmax(), "phase_pct"] if len(lv) else np.nan,
                "es_phase_pct": lv.loc[lv["lv_volume_ml"].idxmin(), "phase_pct"] if len(lv) else np.nan,
                "n_aortic_open": int(aortic.sum()),
                "n_mitral_open": int(mitral.sum()),
                "n_both_open": int((aortic & mitral).sum()),
                "n_both_closed": int(closed.sum()),
                "n_failed": int((phases[list(VALVES)] == "failed").any(axis=1).sum()),
            }
        )
    return pd.DataFrame(rows)


def closed_curve(phases: pd.Series, values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Append the 0% value at 100% so the curve runs to the R wave of the next beat."""
    x, y = phases.to_numpy(), values.to_numpy()
    if len(x) and x[0] == 0:
        x, y = np.append(x, 100.0), np.append(y, y[0])
    return x, y


def plot_cycle(phases: pd.DataFrame, best: Optional[pd.Series], path: Path) -> None:
    """Plot one patient's LV and LA volume over the R-R interval above a strip with the valve classifications.

    Args:
        phases: The patient's rows of ``cycle_table``.
        best: The patient's best-phase row of ``volume_curves.csv`` (``phase_pct``, ``lv_volume_ml``), or ``None``.
        path: Output PNG.
    """
    patient_id = phases["patient_id"].iloc[0]
    fig, (ax, strip) = plt.subplots(
        2, 1, figsize=(8, 5.2), sharex=True, gridspec_kw={"height_ratios": [4, 1], "hspace": 0.08}
    )
    for column, name, color in (("lv_volume_ml", "LV", SERIES[0]), ("la_volume_ml", "LA", SERIES[1])):
        x, y = closed_curve(phases["phase_pct"], phases[column])
        ax.plot(x, y, color=color, lw=2, marker="o", ms=4, label=f"{name} blood pool")
    if best is not None:
        ax.scatter(
            best["phase_pct"],
            best["lv_volume_ml"],
            s=70,
            facecolors="none",
            edgecolors=SERIES[0],
            lw=1.5,
            zorder=3,
            label=f"LV best phase (high-res, {best['phase_pct']:g}%)",
        )
    lv = phases.dropna(subset=["lv_volume_ml"])
    if len(lv):
        for label, row in (("ED", lv.loc[lv["lv_volume_ml"].idxmax()]), ("ES", lv.loc[lv["lv_volume_ml"].idxmin()])):
            ax.annotate(
                label,
                (row["phase_pct"], row["lv_volume_ml"]),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                color=INK_SECONDARY,
                fontsize=9,
            )
    ax.set(ylabel="Volume (ml)")
    ax.set_title(f"{patient_id}: blood pool volume and valves over the R-R interval", pad=28)
    ax.grid(axis="y", color="#e4e3df", lw=0.6)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8, borderaxespad=0.3)

    for row, valve in enumerate(VALVES):
        for _, phase in phases.iterrows():
            state = phase[valve] if phase[valve] in STATE_COLORS else "failed"
            strip.add_patch(
                plt.Rectangle(
                    (phase["phase_pct"] - 2.5, row - 0.45),
                    5,
                    0.9,
                    facecolor=STATE_COLORS[state],
                    edgecolor=INK_MUTED if state == "failed" else "white",
                    lw=1,
                    hatch="///" if state == "failed" else None,
                )
            )
    strip.set(
        xlim=(-2.5, 100),
        ylim=(-0.6, len(VALVES) - 0.4),
        yticks=range(len(VALVES)),
        yticklabels=[valve.capitalize() for valve in VALVES],
        xlabel="Point in the R-R interval (%)",
    )
    strip.invert_yaxis()
    strip.spines[["left", "bottom"]].set_visible(False)
    strip.tick_params(axis="y", length=0)
    handles = [
        Patch(
            facecolor=STATE_COLORS[state],
            edgecolor=INK_MUTED if state == "failed" else "none",
            hatch="///" if state == "failed" else None,
            label=state,
        )
        for state in STATE_COLORS
    ]
    strip.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, handlelength=1.2)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_filmstrip(phases: pd.DataFrame, planes_dir: Path, path: Path, views: tuple[str, ...] = FILMSTRIP_VIEWS) -> int:
    """Plot the valve-plane images of every phase of one patient in a row per valve and view, with the classification.

    The images are the PNGs that ``valve.py classify`` saved with the valve planes (``<scan>_<valve>_<view>.png``),
    i.e. what the classifier's crops are centred on. The column titles give the phase and mark ED and ES (largest and
    smallest LV volume); under the views of each valve a row of cells shows the classification.

    Args:
        phases: The patient's rows of ``cycle_table``.
        planes_dir: The ``valve_planes`` folder of the classify run.
        path: Output PNG.
        views: Views to show per valve, e.g. ``en_face`` and ``long_axis_a``.

    Returns:
        The number of images found.
    """
    from PIL import Image

    patient_id = phases["patient_id"].iloc[0]
    lv = phases.dropna(subset=["lv_volume_ml"])
    marks = {}
    if len(lv):
        marks[lv.loc[lv["lv_volume_ml"].idxmax(), "phase_pct"]] = "ED"
        marks[lv.loc[lv["lv_volume_ml"].idxmin(), "phase_pct"]] = "ES"
    rows = [(valve, view) for valve in VALVES for view in (*views, "state")]
    ratios = [0.22 if view == "state" else 1 for _, view in rows]
    n_columns = len(phases)
    fig, axes = plt.subplots(
        len(rows),
        n_columns,
        figsize=(0.95 * n_columns + 1.2, sum(ratios) * 0.95 + 0.8),
        gridspec_kw={"height_ratios": ratios, "hspace": 0.06, "wspace": 0.04},
        squeeze=False,
    )
    found = 0
    for column, (_, phase) in enumerate(phases.iterrows()):
        scan_id = f"{patient_id}_{phase['phase_pct']:02.0f}"
        mark = marks.get(phase["phase_pct"])
        axes[0, column].set_title(f"{phase['phase_pct']:g}%" + (f"\n{mark}" if mark else ""), fontsize=8, loc="center")
        for row, (valve, view) in enumerate(rows):
            ax = axes[row, column]
            ax.set_xticks([])
            ax.set_yticks([])
            if view == "state":
                state = phase[valve] if phase[valve] in STATE_COLORS else "failed"
                ax.set_facecolor(STATE_COLORS[state])
                ax.text(
                    0.5,
                    0.5,
                    state,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    transform=ax.transAxes,
                    color="white" if state == "open" else INK_SECONDARY,
                )
                for spine in ax.spines.values():
                    spine.set_visible(False)
                continue
            png = planes_dir / f"{scan_id}_{valve}_{view}.png"
            if png.is_file():
                ax.imshow(np.asarray(Image.open(png)), cmap="gray", vmin=0, vmax=255)
                found += 1
            else:
                ax.text(
                    0.5, 0.5, "missing", ha="center", va="center", fontsize=6.5, transform=ax.transAxes, color=INK_MUTED
                )
            for spine in ax.spines.values():
                spine.set_edgecolor(INK_MUTED if mark else "white")
    for row, (valve, view) in enumerate(rows):
        label = "prediction" if view == "state" else view.replace("_", " ")
        axes[row, 0].set_ylabel(
            f"{valve.capitalize()}\n{label}",
            fontsize=8,
            rotation=0,
            ha="right",
            va="center",
            labelpad=6,
            color=INK_SECONDARY,
        )
    fig.suptitle(f"{patient_id}: valve planes over the R-R interval", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return found


@app.command()
def main(
    run: str = typer.Option(
        "CFA", help="Name of the classify run of the CFA-2 grid phases (default: CFA, from --env-prefix CFA)."
    ),
    classifications: Optional[str] = typer.Option(
        None,
        help="Classify CSV; default results/classify/<run>/<run>.csv (older runs: <VALVE_DATA_DIR>/classify/<run>).",
    ),
    curves: Optional[str] = typer.Option(
        None, help="volume_curves.csv of cfa/volume_curves.py; default <PROJECT_ROOT>/df/cfa/volume_curves.csv."
    ),
    patients: Optional[list[str]] = typer.Option(None, "--patient", help="Patient ids to plot; repeatable."),
    n: int = typer.Option(5, help="Without --patient: plot the first N classified patients (0 plots all)."),
    output: Optional[str] = typer.Option(None, help="Output folder; default results/classify/<run>/cycle."),
    filmstrip: bool = typer.Option(
        True, help="Also plot the valve-plane images of every phase (filmstrip_<patient>.png) next to the curves."
    ),
    planes: Optional[str] = typer.Option(
        None, help="valve_planes folder of the classify run; default <VALVE_DATA_DIR>/classify/<run>/valve_planes."
    ),
) -> None:
    """Plot the volume curves with the valve classifications and summarise the valve states per patient."""
    paths = load_paths()
    load_dotenv(REPO_ROOT / ".env")
    run_dir = paths.classify_results(run)
    classifications_path = Path(classifications) if classifications else run_dir / f"{run}.csv"
    legacy_path = paths.data_dir / "classify" / run / f"{run}.csv"
    if not classifications and not classifications_path.is_file() and legacy_path.is_file():
        classifications_path = legacy_path
    curves_path = (
        Path(curves)
        if curves
        else Path(os.environ.get("PROJECT_ROOT") or REPO_ROOT) / "df" / "cfa" / "volume_curves.csv"
    )
    for path, hint in (
        (classifications_path, "Run valve.py classify first."),
        (curves_path, "Run cfa/volume_curves.py first."),
    ):
        if not path.is_file():
            console.print(f"[red]{path} not found. {hint}[/red]")
            raise typer.Exit(1)

    volumes = pd.read_csv(curves_path)
    table = cycle_table(volumes, read_classifications(classifications_path))
    if table.empty:
        console.print(f"[red]No CFA-2 grid-phase scans in {classifications_path}.[/red]")
        raise typer.Exit(1)
    available = list(dict.fromkeys(table["patient_id"]))
    chosen = patients or (available[:n] if n > 0 else available)
    unknown = sorted(set(chosen) - set(available))
    if unknown:
        console.print(f"[yellow]Not classified, skipped: {', '.join(unknown)}[/yellow]")
    chosen = [patient for patient in chosen if patient in available]

    out_dir = Path(output) if output else run_dir / CYCLE_FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    best = volumes[volumes["series"] == "best"].drop_duplicates("patient_id").set_index("patient_id")
    planes_dir = Path(planes) if planes else paths.data_dir / "classify" / run / "valve_planes"
    if filmstrip and not planes_dir.is_dir():
        console.print(f"[yellow]No valve planes at {planes_dir}; skipping the filmstrips (--planes).[/yellow]")
        filmstrip = False
    for patient_id in chosen:
        best_row = best.loc[patient_id] if patient_id in best.index else None
        rows = table[table["patient_id"] == patient_id]
        plot_cycle(rows, best_row, out_dir / f"cycle_{patient_id}.png")
        if filmstrip and not plot_filmstrip(rows, planes_dir, out_dir / f"filmstrip_{patient_id}.png"):
            console.print(f"[yellow]{patient_id}: no valve-plane images in {planes_dir}.[/yellow]")
    table.to_csv(out_dir / "cycle_phases.csv", index=False)
    summary = cycle_summary(table)
    summary.to_csv(out_dir / "cycle_summary.csv", index=False)
    console.print(summary[summary["patient_id"].isin(chosen)].to_string(index=False))
    console.print(f"{len(chosen)} figures, the phase table and the summary in {out_dir}")


if __name__ == "__main__":
    app()
