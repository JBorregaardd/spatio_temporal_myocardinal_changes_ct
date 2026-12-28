"""Test whether the valve classifier follows the size of the heart instead of the valve, on multiphase CFA-2 scans.

Per patient the LV volume curve gives ED (largest volume) and ES (smallest) and so the window of every grid phase:

    ejection    ED+10% to ES-5%   aortic open, mitral closed
    filling     ES+10% to ED-5%   aortic closed, mitral open
    transition  ED, ED+5%, ES and ES+5% (isovolumic phases and valves in motion; no expected state)

Within a window the true valve state is constant while the LV volume changes a lot (large early in ejection, small
late). A classifier that reads the leaflets gives the same P(open) throughout a window; one that has learned the
shortcut "small LV = systole" lets P(open) follow the LV volume: the aortic P(open) falls and the mitral P(open) rises
with the relative LV volume (0 at ES, 1 at ED). The test statistic is the Spearman correlation of P(open) with the
relative LV volume within each window and valve, averaged over the patients with a patient-bootstrap 95% CI.

Needs ``cycle_phases.csv`` of ``valve_cycle.py``. Writes to ``results/classify/<run>/shortcut/`` (``VALVE_RESULTS_DIR``):

    shortcut_phases.csv   one row per patient and phase: window, offsets from ED and ES, relative LV volume, expected
                          and predicted state of both valves
    shortcut_accuracy.csv per valve and window: number of phases and accuracy against the expected state
    shortcut_test.csv     per valve and window: mean per-patient Spearman correlation and slope of P(open) on the
                          relative LV volume with 95% CIs, and the sign a shortcut would give
    shortcut.png          P(open) against the relative LV volume per window, and the share of patients with each
                          valve called open around ES and ED

Example:
    uv run side_project/valve_planes/valve_shortcut.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import typer
from matplotlib.ticker import MultipleLocator
from scipy.stats import spearmanr

from valve import console, load_paths
from valve_cycle import CYCLE_FOLDER, VALVES
from valve_plots import INK_MUTED, PALETTE, SERIES, light, plt

WINDOWS = ("ejection", "filling")
EXPECTED_OPEN = {
    ("aortic", "ejection"): True,
    ("aortic", "filling"): False,
    ("mitral", "ejection"): False,
    ("mitral", "filling"): True,
}
SHORTCUT_SIGN = {"aortic": -1, "mitral": 1}
WINDOW_COLORS = {"ejection": SERIES[1], "filling": SERIES[0]}
VALVE_COLORS = (PALETTE[2], PALETTE[3])
SHORTCUT_FOLDER = "shortcut"
MIN_PHASES = 3

app = typer.Typer(help=__doc__.splitlines()[0], add_completion=False)


def signed_offset(phase: float, reference: float) -> float:
    """Distance from a reference phase in percent of the R-R interval, wrapped to [-50, 50)."""
    return (phase - reference + 50) % 100 - 50


def phase_windows(table: pd.DataFrame) -> pd.DataFrame:
    """Assign every phase to the ejection, filling or a transition window from the patient's LV volume curve.

    Args:
        table: ``cycle_phases.csv`` with ``patient_id``, ``phase_pct``, ``lv_volume_ml`` and per valve ``<valve>`` and
            ``<valve>_p_open``.

    Returns:
        The rows with an LV volume, with ``ed_phase_pct``, ``es_phase_pct``, ``offset_ed``, ``offset_es`` (signed, in
        percent), ``lv_relative`` (0 at ES, 1 at ED), ``window`` and per valve ``<valve>_expected`` (``open``,
        ``closed`` or empty in a transition) and ``<valve>_correct`` (missing in a transition or when failed).
    """
    rows = []
    for _, phases in table.dropna(subset=["lv_volume_ml"]).groupby("patient_id", sort=True):
        phases = phases.copy()
        ed = phases.loc[phases["lv_volume_ml"].idxmax(), "phase_pct"]
        es = phases.loc[phases["lv_volume_ml"].idxmin(), "phase_pct"]
        edv, esv = phases["lv_volume_ml"].max(), phases["lv_volume_ml"].min()
        since_ed = (phases["phase_pct"] - ed) % 100
        since_es = (phases["phase_pct"] - es) % 100
        ejection_length = (es - ed) % 100
        window = np.where(
            since_ed.isin([0, 5]) | since_es.isin([0, 5]),
            "transition",
            np.where(since_ed < ejection_length, "ejection", "filling"),
        )
        phases = phases.assign(
            ed_phase_pct=ed,
            es_phase_pct=es,
            offset_ed=[signed_offset(p, ed) for p in phases["phase_pct"]],
            offset_es=[signed_offset(p, es) for p in phases["phase_pct"]],
            lv_relative=(phases["lv_volume_ml"] - esv) / (edv - esv) if edv > esv else np.nan,
            window=window,
        )
        rows.append(phases)
    result = pd.concat(rows, ignore_index=True) if rows else table.iloc[0:0]
    for valve in VALVES:
        expected = [
            ("open" if EXPECTED_OPEN[(valve, window)] else "closed") if window in WINDOWS else ""
            for window in result["window"]
        ]
        result[f"{valve}_expected"] = expected
        known = (result[f"{valve}_expected"] != "") & result[valve].isin(["open", "closed"])
        result[f"{valve}_correct"] = (result[valve] == result[f"{valve}_expected"]).where(known)
    return result


def accuracy_table(phases: pd.DataFrame) -> pd.DataFrame:
    """Accuracy of each valve against the expected state per window.

    Args:
        phases: Output of ``phase_windows``.

    Returns:
        One row per valve and window with ``n_phases``, ``n_patients`` and ``accuracy``.
    """
    rows = []
    for valve in VALVES:
        for window in WINDOWS:
            rows_in = phases[(phases["window"] == window) & phases[f"{valve}_correct"].notna()]
            rows.append(
                {
                    "valve": valve,
                    "window": window,
                    "n_phases": len(rows_in),
                    "n_patients": rows_in["patient_id"].nunique(),
                    "accuracy": rows_in[f"{valve}_correct"].astype(float).mean() if len(rows_in) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def patient_correlations(phases: pd.DataFrame, valve: str, window: str) -> pd.Series:
    """Correlation and slope of P(open) against the relative LV volume per patient within one window.

    Patients with fewer than ``MIN_PHASES`` phases in the window, or a constant P(open) or volume, are left out.

    Args:
        phases: Output of ``phase_windows``.
        valve: Valve name.
        window: ``ejection`` or ``filling``.

    Returns:
        Per patient (index) the Spearman correlation ``rho`` and the least-squares ``slope`` of P(open) on the relative
        LV volume (the change in P(open) from an ES-sized to an ED-sized LV).
    """
    values = {}
    rows = phases[(phases["window"] == window)].dropna(subset=[f"{valve}_p_open", "lv_relative"])
    for patient_id, patient in rows.groupby("patient_id"):
        if (
            len(patient) < MIN_PHASES
            or patient[f"{valve}_p_open"].nunique() < 2
            or patient["lv_relative"].nunique() < 2
        ):
            continue
        x, y = patient["lv_relative"].to_numpy(), patient[f"{valve}_p_open"].to_numpy()
        values[patient_id] = {"rho": spearmanr(x, y).statistic, "slope": np.polyfit(x, y, 1)[0]}
    return pd.DataFrame.from_dict(values, orient="index", columns=["rho", "slope"])


def shortcut_test(phases: pd.DataFrame, n_bootstrap: int, seed: int) -> pd.DataFrame:
    """Mean per-patient correlation and slope of P(open) on the relative LV volume per valve and window, with CIs.

    Args:
        phases: Output of ``phase_windows``.
        n_bootstrap: Patient resamples for the CI.
        seed: Random seed.

    Returns:
        One row per valve and window with ``n_patients``, ``mean_rho`` with ``rho_ci_low`` and ``rho_ci_high``,
        ``mean_slope`` with ``slope_ci_low`` and ``slope_ci_high`` (change in P(open) from an ES-sized to an ED-sized
        LV), ``shortcut_sign`` (-1 aortic, +1 mitral) and ``consistent_with_shortcut`` (the correlation CI excludes 0
        on the shortcut side).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for valve in VALVES:
        for window in WINDOWS:
            values = patient_correlations(phases, valve, window).dropna()
            row: dict[str, object] = {"valve": valve, "window": window, "n_patients": len(values)}
            for column in ("rho", "slope"):
                row[f"mean_{column}"] = values[column].mean() if len(values) else np.nan
                if len(values) > 1 and n_bootstrap:
                    boot = [rng.choice(values[column].to_numpy(), len(values)).mean() for _ in range(n_bootstrap)]
                    row[f"{column}_ci_low"], row[f"{column}_ci_high"] = np.percentile(boot, [2.5, 97.5])
                else:
                    row[f"{column}_ci_low"] = row[f"{column}_ci_high"] = np.nan
            sign = SHORTCUT_SIGN[valve]
            row["shortcut_sign"] = sign
            row["consistent_with_shortcut"] = bool(row["rho_ci_high"] < 0) if sign < 0 else bool(row["rho_ci_low"] > 0)
            rows.append(row)
    return pd.DataFrame(rows)


def plot_shortcut(phases: pd.DataFrame, path: Path) -> None:
    """Plot P(open) against the relative LV volume per window and valve, and the share called open around ES and ED.

    Args:
        phases: Output of ``phase_windows``.
        path: Output PNG.
    """
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
    for ax, valve in zip(axes[0], VALVES):
        for window in WINDOWS:
            rows = phases[phases["window"] == window]
            ax.scatter(
                rows["lv_relative"],
                rows[f"{valve}_p_open"],
                s=18,
                alpha=0.6,
                linewidths=0,
                color=WINDOW_COLORS[window],
                label=f"{window.capitalize()} (expected {'open' if EXPECTED_OPEN[(valve, window)] else 'closed'})",
            )
        ax.axhline(0.5, color=INK_MUTED, lw=1, ls="--", label="P(open) = 0.5")
        ax.set(
            xlabel="Relative LV volume (0 = ES, 1 = ED)",
            ylabel=f"{valve.capitalize()} valve P(open)",
            xlim=(0, 1),
            ylim=(0, 1),
        )
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2))
    for ax, (column, reference) in zip(axes[1], (("offset_es", "ES"), ("offset_ed", "ED"))):
        ax.axvspan(-2.5, 7.5, color=light(INK_MUTED, 0.8), lw=0, label="Transition (no expected state)")
        for color, valve in zip(VALVE_COLORS, VALVES):
            called = phases[phases[valve].isin(["open", "closed"])]
            share = called.groupby(column)[valve].apply(lambda states: (states == "open").mean())
            ax.plot(
                share.index, share.to_numpy(), color=color, lw=2, marker="o", ms=5, label=f"{valve.capitalize()} valve"
            )
        ax.set(
            xlabel=f"Phase relative to {reference} (% of the R-R interval)",
            ylabel="Share of patients called open",
            xlim=(-30, 30),
            ylim=(0, 1),
        )
        ax.xaxis.set_major_locator(MultipleLocator(10))
    axes[1, 0].sharey(axes[1, 1])
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.savefig(path)
    plt.close(fig)


@app.command()
def main(
    run: str = typer.Option("CFA", help="Name of the classify run (default: CFA, from --env-prefix CFA)."),
    phases_csv: Optional[str] = typer.Option(
        None, "--phases", help="cycle_phases.csv of valve_cycle.py; default results/classify/<run>/cycle/."
    ),
    bootstrap: int = typer.Option(2000, help="Patient resamples for the CI (0 skips it)."),
    seed: int = typer.Option(0, help="Random seed of the bootstrap."),
    output: Optional[str] = typer.Option(None, help="Output folder; default results/classify/<run>/shortcut."),
) -> None:
    """Compare the classifications with the valve states expected from the volume curve and test for the shortcut."""
    paths = load_paths()
    run_dir = paths.classify_results(run)
    phases_path = Path(phases_csv) if phases_csv else run_dir / CYCLE_FOLDER / "cycle_phases.csv"
    if not phases_path.is_file():
        console.print(f"[red]{phases_path} not found. Run valve_cycle.py first.[/red]")
        raise typer.Exit(1)
    phases = phase_windows(pd.read_csv(phases_path))
    if phases.empty:
        console.print(f"[red]No phases with an LV volume in {phases_path}.[/red]")
        raise typer.Exit(1)
    accuracy = accuracy_table(phases)
    test = shortcut_test(phases, bootstrap, seed)

    out_dir = Path(output) if output else run_dir / SHORTCUT_FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    phases.to_csv(out_dir / "shortcut_phases.csv", index=False)
    accuracy.to_csv(out_dir / "shortcut_accuracy.csv", index=False)
    test.to_csv(out_dir / "shortcut_test.csv", index=False)
    plot_shortcut(phases, out_dir / "shortcut.png")
    console.print(f"{phases['patient_id'].nunique()} patients\n\nAccuracy against the expected state:")
    console.print(accuracy.round(3).to_string(index=False))
    console.print(
        "\nCorrelation of P(open) with the relative LV volume within a window (shortcut: aortic < 0, mitral > 0):"
    )
    console.print(test.round(3).to_string(index=False))
    console.print(f"\nSaved in {out_dir}")


if __name__ == "__main__":
    app()
