#################################################################################################################################################
# This script fits our own conversion of the CGPS10 ejection fraction proxy to the true ejection fraction on the multiphase CFA-2 scans,
# like Isma'eel et al. 2009 (LVEF = 0.782 * LVEF(75_35) + 20.76), which measurements/volume.py uses now.
# In CGPS10 the "ED" scan is the scanner's high-res best diastolic phase (~75% R-R) and the "ES" scan a phase at ~35% R-R (median 35%,
# 5-95% 27-46%), so the proxy EF = (V_best - V_es) / V_best underestimates the EF. In CFA-2 the same best phase exists, and the 20 grid
# phases give the true EDV and ESV (maximum and minimum LV volume) and the LV volume at any ES phase p (interpolated).
# The CGPS10 ES scans are timed in ms after the R wave (362 +- 53 ms, shortening ~2 ms/bpm), i.e. they follow each patient's systole,
# while the best (ED) phase is at a fixed ~75%. Two ES timings are therefore modelled (--es-timing):
#   own      (default) the ES volume at the patient's own end-systole (minimum of the curve) shifted by -jitter, 0 and +jitter percent
#            with weights 1/4, 1/2, 1/4 (--es-jitter, default 5, one grid step; 0 uses the minimum itself)
#   percent  every CFA-2 patient at each grid phase p in the CGPS10 ES range, weighted by the share of CGPS10 ES scans at that phase
#            (df/cfa/scan_phases.csv from scan_phases.py; uniform over 25-45% without it), i.e. ES timing unrelated to the patient
# Models (all weighted least squares):
#   uncorrected   EF = EF_proxy
#   paper         EF = 0.782 * EF_proxy + 20.76
#   linear        EF = a + b * EF_proxy
#   linear_phase  EF = a + b * EF_proxy + c * p
#   volumes       EDV = a + b * V_best, ESV = c + d * V_es + e * p, EF from the predicted EDV and ESV
#   volumes_plus  as volumes, with the EDV also from the best phase's point in the R-R interval and the LV myocardium volume
#                 (the gap EDV - V_best is mostly the atrial kick, which depends on where in diastole the best phase falls and
#                 the stiffness of the LV); both are measured in CGPS10 too (the LA volume added nothing and was left out).
#                 Its ESV is the measured V_es itself, uncorrected (the ES scan is taken as end-systolic).
#                 cfa/apply_ef_calibration.py applies it to CGPS10
# The performance is from 10-fold cross-validation grouped by patient (bias, limits of agreement, RMSE, MAE, r of the predicted vs true
# EF) and the coefficients are fitted on all patients with a 95% CI from a patient bootstrap.
# Patients whose curve is implausible (ES phase outside 15-60% or ED phase within 20-75%) are excluded; --min-ef excludes low true EF.
# Needs df/cfa/volume_curves.csv and patient_curves.csv from volume_curves.py. Saves in <PROJECT_ROOT>/df/cfa/ef_calibration_<timing>/:
# performance.csv, coefficients.csv, predictions.csv (cross-validated, one row per patient and ES phase), excluded.csv,
# diagnostics.csv, ef_calibration.png (true vs proxy EF and Bland-Altman of the cross-validated predictions) and, for the low-EF
# exclusion, low_ef.csv: how well each model (predicted EF below --ef-threshold, default 50) and cutoffs on the proxy EF itself find the
# patients with a true EF below the threshold (sensitivity, specificity, share excluded; the proxy cutoffs at a sensitivity of 80, 90
# and 95% and, for a conservative exclusion, at a specificity of 90, 95 and 98%) with the AUC of the proxy.
# e.g. uv run cfa/ef_calibration.py
#      uv run cfa/ef_calibration.py --es-timing percent
#################################################################################################################################################

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "measurements"))
sys.path.insert(0, os.path.join(REPO_ROOT, "cfa"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from pipeline import load_environment  # noqa: E402
from spatio_temporal_myocardinal_changes_ct.plot_style import AXIS_COLOR, MUTED_COLOR, SPRING, apply_style  # noqa: E402
from volume import MID_DIASTOLIC_EF_INTERCEPT, MID_DIASTOLIC_EF_SLOPE  # noqa: E402
from volume_curves import CURVES_FILE, OUTPUT_FOLDER, PATIENTS_FILE  # noqa: E402

apply_style()

SCAN_PHASES_FILE = "scan_phases.csv"
RESULT_FOLDER = "ef_calibration"
DEFAULT_ES_PHASES = (25.0, 30.0, 35.0, 40.0, 45.0)
ES_PHASE_LIMITS = (15.0, 60.0)
ED_PHASE_GAP = (20.0, 75.0)
HEART_RATE_LIMITS = (30.0, 150.0)
GRID_STEP = 5.0
TIMINGS = ("own", "percent")
MODELS = ("uncorrected", "paper", "linear", "linear_phase", "volumes", "volumes_plus")
EDV_FEATURES = ("v_best_ml", "best_phase_pct", "lvm_best_ml")
COLORS = {
    "uncorrected": SPRING["lilac"],
    "paper": SPRING["sky"],
    "linear": SPRING["blossom"],
    "linear_phase": SPRING["leaf"],
    "volumes": SPRING["daffodil"],
    "volumes_plus": SPRING["mint"],
}


def qc_patients(patients: pd.DataFrame) -> pd.DataFrame:
    """Flag the patients whose volume curve cannot be used.

    Args:
        patients: Table from ``volume_curves.patient_summary``.

    Returns:
        ``patients`` with ``exclusion`` (empty when the patient is kept): no best phase, an ES phase (minimum LV
        volume) outside 15-60% or an ED phase (maximum) within 20-75% of the R-R interval.
    """
    reasons = pd.Series("", index=patients.index)
    es_out = ~patients["es_phase_pct"].between(*ES_PHASE_LIMITS)
    ed_in = patients["ed_phase_pct"].between(*ED_PHASE_GAP)
    reasons[ed_in] = f"ED phase within {ED_PHASE_GAP[0]:.0f}-{ED_PHASE_GAP[1]:.0f}%"
    reasons[es_out] = f"ES phase outside {ES_PHASE_LIMITS[0]:.0f}-{ES_PHASE_LIMITS[1]:.0f}%"
    reasons[patients["best_lv_volume_ml"].isna() | patients["n_grid_phases"].lt(2)] = "no best phase or curve"
    return patients.assign(exclusion=reasons)


def es_phase_weights(scan_phases: pd.DataFrame | None) -> pd.Series:
    """Weight of each grid phase as ES phase: the share of CGPS10 ES scans nearest to it.

    Args:
        scan_phases: Table from ``scan_phases.py`` with ``group``, ``rr_percent`` and ``heart_rate_bpm``, or ``None``.
            ES scans with an R-R percentage outside 15-60% or a heart rate outside 30-150 bpm are ignored.

    Returns:
        Weights summing to 1, indexed by the grid phase; uniform over 25-45% without ``scan_phases``.
    """
    if scan_phases is None:
        return pd.Series(1 / len(DEFAULT_ES_PHASES), index=pd.Index(DEFAULT_ES_PHASES, name="es_phase_pct"))
    es = scan_phases[
        scan_phases["group"].eq("ES")
        & scan_phases["rr_percent"].between(*ES_PHASE_LIMITS)
        & scan_phases["heart_rate_bpm"].between(*HEART_RATE_LIMITS)
    ]
    if es.empty:
        raise ValueError("No valid ES scans in the scan phases table.")
    phases = (es["rr_percent"] / GRID_STEP).round() * GRID_STEP
    weights = phases.value_counts(normalize=True).sort_index()
    weights.index = weights.index.astype(float).rename("es_phase_pct")
    return weights.rename("weight")


def own_es_offsets(jitter: float) -> pd.Series:
    """Weights of the shifts of the ES phase from the patient's own end-systole.

    Args:
        jitter: Shift in percent of the R-R interval; 0 uses the end-systole itself.

    Returns:
        Weights summing to 1 indexed by the shift: 1 at 0 without jitter, else 1/4, 1/2, 1/4 at -jitter, 0, +jitter.
    """
    if jitter == 0:
        return pd.Series([1.0], index=pd.Index([0.0], name="es_offset_pct"))
    return pd.Series([0.25, 0.5, 0.25], index=pd.Index([-jitter, 0.0, jitter], name="es_offset_pct"))


def design_table(
    curves: pd.DataFrame, patients: pd.DataFrame, weights: pd.Series, timing: str = "percent"
) -> pd.DataFrame:
    """One row per patient and ES phase with the proxy and true volumes and ejection fractions.

    Args:
        curves: Table from ``volume_curves.volume_curves``.
        patients: Kept patients from ``qc_patients``.
        weights: With ``percent`` timing the ES phase weights from ``es_phase_weights``; with ``own`` timing the
            shift weights from ``own_es_offsets``.
        timing: ``percent`` (the ES phases themselves) or ``own`` (shifts from the patient's ``es_phase_pct``).

    Returns:
        Rows with ``patient_id``, ``es_step`` (the ES phase or the shift), ``es_phase_pct``, ``weight``, ``v_best_ml``,
        ``best_phase_pct``, ``la_best_ml`` and ``lvm_best_ml`` (LA and LV myocardium volume of the best phase; missing
        without them), ``v_es_ml`` (grid LV volume at the ES phase, interpolated), ``edv_ml``, ``esv_ml``, ``ef_true``
        and ``ef_proxy`` (percent).
    """
    grid = curves[(curves["series"] == "grid") & curves["lv_volume_ml"].notna()]
    best = curves[curves["series"] == "best"].drop_duplicates("patient_id").set_index("patient_id")
    rows = []
    for patient in patients.itertuples():
        best_row = best.loc[patient.patient_id] if patient.patient_id in best.index else pd.Series(dtype=float)
        curve = grid[grid["patient_id"] == patient.patient_id]
        steps = weights.index.to_numpy()
        phases = (patient.es_phase_pct + steps) % 100 if timing == "own" else steps
        v_es = np.interp(phases, curve["phase_pct"], curve["lv_volume_ml"], period=100)
        for step, phase, weight, volume in zip(steps, phases, weights.to_numpy(), v_es):
            rows.append(
                {
                    "patient_id": patient.patient_id,
                    "es_step": step,
                    "es_phase_pct": phase,
                    "weight": weight,
                    "v_best_ml": patient.best_lv_volume_ml,
                    "best_phase_pct": patient.best_phase_pct,
                    "la_best_ml": best_row.get("la_volume_ml", np.nan),
                    "lvm_best_ml": best_row.get("lvm_volume_ml", np.nan),
                    "v_es_ml": volume,
                    "edv_ml": patient.edv_ml,
                    "esv_ml": patient.esv_ml,
                }
            )
    table = pd.DataFrame(rows)
    table["ef_true"] = (table["edv_ml"] - table["esv_ml"]) / table["edv_ml"] * 100
    table["ef_proxy"] = (table["v_best_ml"] - table["v_es_ml"]) / table["v_best_ml"] * 100
    return table


def fit_wls(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted least squares with an intercept.

    Args:
        x: Predictors, shape (n, k).
        y: Outcome, shape (n,).
        weights: Row weights, shape (n,).

    Returns:
        Coefficients, the intercept first, shape (k + 1,).
    """
    design = np.column_stack([np.ones(len(y)), x]) * np.sqrt(weights)[:, None]
    return np.linalg.lstsq(design, y * np.sqrt(weights), rcond=None)[0]


def fit_models(table: pd.DataFrame) -> dict[str, np.ndarray]:
    """Fit the coefficients of the fitted models.

    Args:
        table: Rows from ``design_table``.

    Returns:
        ``linear``: (a, b); ``linear_phase``: (a, b, c); ``volumes``: (a, b, c, d, e); ``volumes_plus``: the EDV
        intercept and the coefficients of ``EDV_FEATURES`` (its ESV is ``v_es_ml`` itself).
    """
    w = table["weight"].to_numpy()
    edv = fit_wls(table[["v_best_ml"]].to_numpy(), table["edv_ml"].to_numpy(), w)
    esv = fit_wls(table[["v_es_ml", "es_phase_pct"]].to_numpy(), table["esv_ml"].to_numpy(), w)
    features = list(EDV_FEATURES)
    if set(features) <= set(table.columns) and table[features].notna().all().all():
        edv_plus = fit_wls(table[features].to_numpy(), table["edv_ml"].to_numpy(), w)
    else:
        edv_plus = np.full(len(features) + 1, np.nan)
    return {
        "linear": fit_wls(table[["ef_proxy"]].to_numpy(), table["ef_true"].to_numpy(), w),
        "linear_phase": fit_wls(table[["ef_proxy", "es_phase_pct"]].to_numpy(), table["ef_true"].to_numpy(), w),
        "volumes": np.concatenate([edv, esv]),
        "volumes_plus": edv_plus,
    }


def predict(model: str, coefficients: dict[str, np.ndarray], table: pd.DataFrame) -> np.ndarray:
    """Predicted true ejection fraction (percent) of each row.

    Args:
        model: One of ``MODELS``.
        coefficients: Output of ``fit_models``; unused by ``uncorrected`` and ``paper``.
        table: Rows with ``ef_proxy``, ``v_es_ml``, the ``EDV_FEATURES`` and, except for ``volumes_plus``,
            ``es_phase_pct``.

    Returns:
        The predictions.
    """
    proxy = table["ef_proxy"].to_numpy()
    if model == "uncorrected":
        return proxy
    if model == "paper":
        return MID_DIASTOLIC_EF_SLOPE * proxy + MID_DIASTOLIC_EF_INTERCEPT
    c = coefficients[model]
    if model == "linear":
        return c[0] + c[1] * proxy
    if model == "linear_phase":
        return c[0] + c[1] * proxy + c[2] * table["es_phase_pct"].to_numpy()
    if model == "volumes":
        edv = c[0] + c[1] * table["v_best_ml"].to_numpy()
        esv = c[2] + c[3] * table["v_es_ml"].to_numpy() + c[4] * table["es_phase_pct"].to_numpy()
    else:
        edv = c[0] + table[list(EDV_FEATURES)].to_numpy() @ c[1:]
        esv = table["v_es_ml"].to_numpy()
    return (edv - esv) / edv * 100


def cross_validate(table: pd.DataFrame, folds: int) -> pd.DataFrame:
    """Cross-validated predictions of every model, grouped by patient.

    Args:
        table: Rows from ``design_table``.
        folds: Number of folds (at most the number of patients).

    Returns:
        ``table`` with a column ``pred_<model>`` per model.
    """
    result = table.copy()
    splitter = GroupKFold(n_splits=min(folds, table["patient_id"].nunique()))
    for train, test in splitter.split(table, groups=table["patient_id"]):
        coefficients = fit_models(table.iloc[train])
        for model in MODELS:
            result.loc[result.index[test], f"pred_{model}"] = predict(model, coefficients, table.iloc[test])
    return result


def performance(predictions: pd.DataFrame) -> pd.DataFrame:
    """Weighted agreement of each model's prediction with the true EF.

    Args:
        predictions: Output of ``cross_validate``.

    Returns:
        One row per model with ``n_patients``, ``bias`` (mean of predicted - true), ``sd``, ``loa_low``, ``loa_high``
        (bias -/+ 1.96 sd), ``rmse``, ``mae`` and ``r`` (weighted Pearson correlation), all in EF percentage points.
    """
    w = predictions["weight"].to_numpy() / predictions["weight"].sum()
    truth = predictions["ef_true"].to_numpy()
    rows = []
    for model in MODELS:
        pred = predictions[f"pred_{model}"].to_numpy()
        diff = pred - truth
        bias = float(np.sum(w * diff))
        sd = float(np.sqrt(np.sum(w * (diff - bias) ** 2)))
        cov = np.cov(pred, truth, aweights=w)
        rows.append(
            {
                "model": model,
                "n_patients": predictions["patient_id"].nunique(),
                "bias": bias,
                "sd": sd,
                "loa_low": bias - 1.96 * sd,
                "loa_high": bias + 1.96 * sd,
                "rmse": float(np.sqrt(np.sum(w * diff**2))),
                "mae": float(np.sum(w * np.abs(diff))),
                "r": float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])),
            }
        )
    return pd.DataFrame(rows)


def coefficient_table(table: pd.DataFrame, n_bootstrap: int, seed: int) -> pd.DataFrame:
    """Coefficients of the fitted models on all patients with a 95% CI from resampling the patients.

    Args:
        table: Rows from ``design_table``.
        n_bootstrap: Bootstrap resamples (0 skips the CI).
        seed: Random seed.

    Returns:
        One row per model and term with ``estimate``, ``ci_low`` and ``ci_high``.
    """
    names = {
        "linear": ["intercept", "ef_proxy"],
        "linear_phase": ["intercept", "ef_proxy", "es_phase_pct"],
        "volumes": ["edv_intercept", "edv_v_best", "esv_intercept", "esv_v_es", "esv_es_phase_pct"],
        "volumes_plus": [
            "edv_intercept",
            *(f"edv_{feature.removesuffix('_ml')}" for feature in EDV_FEATURES),
        ],
    }
    estimates = fit_models(table)
    rng = np.random.default_rng(seed)
    by_patient = {patient: rows for patient, rows in table.groupby("patient_id")}
    patients = np.array(list(by_patient))
    samples = {model: [] for model in names}
    for _ in range(n_bootstrap):
        resample = pd.concat([by_patient[p] for p in rng.choice(patients, len(patients))], ignore_index=True)
        for model, coefficients in fit_models(resample).items():
            samples[model].append(coefficients)
    rows = []
    for model, terms in names.items():
        low, high = (
            np.percentile(samples[model], q, axis=0) if n_bootstrap else np.full(len(terms), np.nan)
            for q in (2.5, 97.5)
        )
        rows += [
            {"model": model, "term": term, "estimate": estimates[model][i], "ci_low": low[i], "ci_high": high[i]}
            for i, term in enumerate(terms)
        ]
    return pd.DataFrame(rows)


def low_ef_table(
    predictions: pd.DataFrame,
    threshold: float,
    sensitivities: tuple[float, ...] = (0.8, 0.9, 0.95),
    specificities: tuple[float, ...] = (0.9, 0.95, 0.98),
) -> pd.DataFrame:
    """How well the models and cutoffs on the proxy EF find the patients with a true EF below a threshold.

    A row is flagged by a model when its cross-validated prediction is below ``threshold``, and by a proxy cutoff
    when the proxy EF is at or below the cutoff. All shares are weighted by the row weights.

    Args:
        predictions: Output of ``cross_validate``.
        threshold: True EF (percent) below which a patient should be excluded.
        sensitivities: Target sensitivities for the proxy cutoffs (the highest cutoff reaching the target).
        specificities: Target specificities for conservative proxy cutoffs (the highest cutoff keeping the target);
            a target no cutoff reaches is left out.

    Returns:
        One row per rule with ``rule``, ``cutoff`` (on the proxy EF; missing for the models), ``sensitivity``,
        ``specificity``, ``share_excluded``, ``share_low_true`` and ``auc_proxy`` (the AUC of the proxy EF, the same on
        every row); empty if no or every patient has a true EF below the threshold.
    """
    low = (predictions["ef_true"] < threshold).to_numpy()
    w = predictions["weight"].to_numpy()
    if low.all() or not low.any():
        return pd.DataFrame()
    auc = roc_auc_score(low, -predictions["ef_proxy"], sample_weight=w)

    def row(rule: str, cutoff: float, flagged: np.ndarray) -> dict[str, object]:
        return {
            "rule": rule,
            "cutoff": cutoff,
            "sensitivity": np.sum(w * (flagged & low)) / np.sum(w * low),
            "specificity": np.sum(w * (~flagged & ~low)) / np.sum(w * ~low),
            "share_excluded": np.sum(w * flagged) / np.sum(w),
            "share_low_true": np.sum(w * low) / np.sum(w),
            "auc_proxy": auc,
        }

    rows = [
        row(f"{model} below {threshold:g}", np.nan, predictions[f"pred_{model}"].to_numpy() < threshold)
        for model in MODELS
    ]
    false_positive, true_positive, cutoffs = roc_curve(low, -predictions["ef_proxy"], sample_weight=w)
    proxy = predictions["ef_proxy"].to_numpy()
    for target in sensitivities:
        cutoff = -cutoffs[np.argmax(true_positive >= target)]
        rows.append(row(f"proxy at sensitivity {target:.0%}", cutoff, proxy <= cutoff))
    for target in specificities:
        cutoff = -cutoffs[np.flatnonzero(false_positive <= 1 - target)[-1]]
        if np.isfinite(cutoff):
            rows.append(row(f"proxy at specificity {target:.0%}", cutoff, proxy <= cutoff))
    return pd.DataFrame(rows)


def diagnostics(table: pd.DataFrame) -> pd.DataFrame:
    """Where the proxy loses information: the agreement of each proxy with its true counterpart, without fitting.

    Rows: the proxy EF with the ES volume at each ES phase (or shift), the proxy EF with the true ESV (only the best phase as ED
    proxy, i.e. an ES scan exactly at end-systole), the best-phase volume vs the EDV and the ES volume at each phase vs
    the ESV.

    Args:
        table: Rows from ``design_table``.

    Returns:
        One row per comparison with ``comparison``, ``es_step`` (missing when it does not apply), ``n``, ``r``
        (Pearson), ``mean_diff`` and ``sd_diff`` (proxy - true).
    """

    def row(comparison: str, step: float, proxy: pd.Series, truth: pd.Series) -> dict[str, object]:
        diff = proxy - truth
        r = float(np.corrcoef(proxy, truth)[0, 1])
        return {
            "comparison": comparison,
            "es_step": step,
            "n": len(proxy),
            "r": r,
            "mean_diff": diff.mean(),
            "sd_diff": diff.std(),
        }

    patients = table.drop_duplicates("patient_id")
    own_es = (patients["v_best_ml"] - patients["esv_ml"]) / patients["v_best_ml"] * 100
    rows = [
        row("EF: best phase to true ESV", np.nan, own_es, patients["ef_true"]),
        row("EDV: best phase volume", np.nan, patients["v_best_ml"], patients["edv_ml"]),
    ]
    for step, rows_at in table.groupby("es_step"):
        rows.append(row("EF: best phase to ES phase", step, rows_at["ef_proxy"], rows_at["ef_true"]))
        rows.append(row("ESV: ES phase volume", step, rows_at["v_es_ml"], rows_at["esv_ml"]))
    return pd.DataFrame(rows)


def plot(predictions: pd.DataFrame, coefficients: dict[str, np.ndarray], step: float, label: str, path: Path) -> None:
    """Plot the true vs proxy EF at one ES step with the lines of the linear models, and Bland-Altman plots.

    Three panels per row. Each Bland-Altman panel names its model, bias and limits of agreement in a legend above it;
    they share their axis ranges.

    Args:
        predictions: Output of ``cross_validate``.
        coefficients: Output of ``fit_models`` on all patients.
        step: ``es_step`` of the points (an ES phase or a shift from the own end-systole).
        label: Description of the ES timing for the axis, e.g. ``35%``.
        path: Output PNG.
    """
    rows = predictions[predictions["es_step"] == step]
    phase = rows["es_phase_pct"].mean()
    models = [model for model in MODELS if model != "uncorrected"]
    n_cols = 3
    n_rows = int(np.ceil((1 + len(models)) / n_cols))
    fig, grid = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 5.6 * n_rows), layout="constrained")
    axes = list(grid.flat)
    for ax in axes[1 + len(models) :]:
        ax.set_visible(False)
    for ax in axes[2 : 1 + len(models)]:
        ax.sharex(axes[1])
        ax.sharey(axes[1])
    ax = axes[0]
    ax.scatter(rows["ef_proxy"], rows["ef_true"], s=14, color=MUTED_COLOR, alpha=0.4, linewidths=0, label="Patients")
    x = np.linspace(rows["ef_proxy"].min(), rows["ef_proxy"].max(), 50)
    line = pd.DataFrame({"ef_proxy": x, "es_phase_pct": phase})
    for model in ("paper", "linear", "linear_phase"):
        ax.plot(x, predict(model, coefficients, line), color=COLORS[model], lw=2, label=model)
    ax.plot(x, x, color=MUTED_COLOR, lw=1, ls="--", label="identity")
    ax.set(xlabel=f"Proxy EF, best phase to ES at {label} (%)", ylabel="True EF, max to min volume (%)")
    ax.legend()
    for ax, model in zip(axes[1:], models):
        pred = rows[f"pred_{model}"]
        mean, diff = (pred + rows["ef_true"]) / 2, pred - rows["ef_true"]
        bias, sd = diff.mean(), diff.std()
        ax.scatter(mean, diff, s=14, color=COLORS[model], alpha=0.6, linewidths=0, label=model)
        ax.axhline(bias, color=MUTED_COLOR, lw=1, label=f"Bias {bias:.1f}")
        ax.axhline(bias - 1.96 * sd, color=MUTED_COLOR, lw=1, ls="--", label=f"LoA ±{1.96 * sd:.1f}")
        ax.axhline(bias + 1.96 * sd, color=MUTED_COLOR, lw=1, ls="--")
        ax.axhline(0, color=AXIS_COLOR, lw=0.8, label="No difference")
        ax.set(xlabel="Mean of predicted and true EF (%)", ylabel="Predicted - true EF (%)")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, borderaxespad=0.2)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    root, _ = load_environment()

    parser = argparse.ArgumentParser(description="Fit the conversion of the CGPS10 proxy EF to the true EF on CFA-2.")
    parser.add_argument(
        "--input-dir", default=None, help=f"Folder of volume_curves.py (default: <PROJECT_ROOT>/{OUTPUT_FOLDER})."
    )
    parser.add_argument(
        "--scan-phases", default=None, help=f"scan_phases.py output (default: <input dir>/{SCAN_PHASES_FILE})."
    )
    parser.add_argument(
        "--min-ef", type=float, default=None, help="Exclude patients with a lower true EF (default: none)."
    )
    parser.add_argument(
        "--ef-threshold", type=float, default=50.0, help="True EF (%%) below which a patient is low EF (default: 50)."
    )
    parser.add_argument("--folds", type=int, default=10, help="Cross-validation folds.")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap resamples for the coefficient CIs.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed of the bootstrap.")
    parser.add_argument("--es-timing", choices=TIMINGS, default="own", help="ES timing to model (default: own).")
    parser.add_argument(
        "--es-jitter", type=float, default=GRID_STEP, help="Shift of the own ES phase in percent (default: 5)."
    )
    parser.add_argument(
        "--plot-phase", type=float, default=35.0, help="ES phase of the plotted points (percent timing)."
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir) if args.input_dir else Path(root) / OUTPUT_FOLDER
    for name in (CURVES_FILE, PATIENTS_FILE):
        if not (input_dir / name).is_file():
            raise SystemExit(f"{input_dir / name} not found. Run cfa/volume_curves.py first.")
    curves = pd.read_csv(input_dir / CURVES_FILE)
    patients = qc_patients(pd.read_csv(input_dir / PATIENTS_FILE))
    if args.min_ef is not None:
        patients.loc[
            (patients["exclusion"] == "") & (patients["ef_pct"] < args.min_ef), "exclusion"
        ] = f"true EF below {args.min_ef:g}%"
    excluded = patients[patients["exclusion"] != ""]
    kept = patients[patients["exclusion"] == ""]
    print(f"{len(kept)} of {len(patients)} patients kept")
    if len(excluded):
        print(excluded[["patient_id", "ed_phase_pct", "es_phase_pct", "ef_pct", "exclusion"]].to_string(index=False))

    if args.es_timing == "own":
        weights = own_es_offsets(args.es_jitter)
        print(f"ES at the patient's own end-systole, shifts:\n{weights.round(3).to_string()}")
        plot_step, plot_label = 0.0, "own end-systole"
    else:
        scan_phases_path = Path(args.scan_phases) if args.scan_phases else input_dir / SCAN_PHASES_FILE
        scan_phases = pd.read_csv(scan_phases_path) if scan_phases_path.is_file() else None
        weights = es_phase_weights(scan_phases)
        source = scan_phases_path if scan_phases is not None else "uniform, no scan phases table"
        print(f"ES phase weights ({source}):\n{weights.round(3).to_string()}")
        plot_step, plot_label = args.plot_phase, f"{args.plot_phase:g}%"

    table = design_table(curves, kept, weights, args.es_timing)
    predictions = cross_validate(table, args.folds)
    results = performance(predictions)
    coefficients = coefficient_table(table, args.bootstrap, args.seed)

    output_dir = input_dir / f"{RESULT_FOLDER}_{args.es_timing}"
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "performance.csv", index=False)
    coefficients.to_csv(output_dir / "coefficients.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    excluded.to_csv(output_dir / "excluded.csv", index=False)
    checks = diagnostics(table)
    checks.to_csv(output_dir / "diagnostics.csv", index=False)
    low_ef = low_ef_table(predictions, args.ef_threshold)
    low_ef.to_csv(output_dir / "low_ef.csv", index=False)
    if plot_step in weights.index:
        plot(predictions, fit_models(table), plot_step, plot_label, output_dir / "ef_calibration.png")

    print(
        f"\nCross-validated agreement with the true EF (percentage points):\n{results.round(2).to_string(index=False)}"
    )
    print(f"\nCoefficients (all patients, 95% bootstrap CI):\n{coefficients.round(3).to_string(index=False)}")
    print(f"\nProxy vs true, unfitted (proxy - true):\n{checks.round(2).to_string(index=False)}")
    if low_ef.empty:
        print(f"\nNo low-EF analysis: no patient or every patient has a true EF below {args.ef_threshold:g}%.")
    else:
        print(
            f"\nFinding true EF below {args.ef_threshold:g}% (cross-validated):\n{low_ef.round(3).to_string(index=False)}"
        )
    print(f"\nSaved in {output_dir}")
