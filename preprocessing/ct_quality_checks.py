"""Image quality checks of contrast-enhanced cardiac CT scans, run over the whole dataset in parallel.

The checks run on the scans the LVM thickness pipeline finished: every patient folder with a done.json in the run folder
output/<dataset>_<mm>mm/ (written by main_pipeline.py, after clean_links.py has removed the excluded links), so the
quality checks cover exactly the final data. Each scan's CT image and segmentation are the ones recorded in its
done.json; for runs from before the inputs were recorded they are found with the <dataset>_IMAGE_FOLDER/_PATTERN and
<dataset>_SEGMENTATION_FOLDER/_PATTERN variables in .env if set (e.g. CGPS1, CGPS10), else with IMAGE_FOLDER and
SEGMENTATION_FOLDER. Two checks are computed per scan:

- k: the number of t-tests, out of n_iter, in which the myocardium and RV HU-values were not significantly
  different. k = 0 means there is probably contrast between the RV and the myocardium; k > 0 is evidence of
  limited contrast, and the larger k the stronger the signal towards no contrast. In HØ1 even k = 1 indicated
  non-existing or very limited contrast (with n_iter = 100). The group k = 0 may still contain some scans
  with very limited contrast.
- cnr: the contrast-to-noise ratio between the aorta core and the myocardium. Low CNR means a "bad" quality scan,
  high CNR a "good" one. Plot a histogram of the CNR distribution of the dataset to choose a cut-off; in HØ1 CNR < 5
  was used to indicate a low quality scan.

The results are written to <PROJECT_ROOT>/df/preprocessing/<dataset>_ct_quality.csv

Examples: uv run preprocessing/ct_quality_checks.py --dataset CGPS1 --aorta-exclusion-mm 0 --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import edt
import numpy as np
import pandas as pd
import scipy.stats as stats
import SimpleITK as sitk

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "LVM_thickness"))

from pipeline import AORTA_EXCLUSION_MM, DONE_MARKER, DataSource, load_environment, run_output_dir  # noqa: E402

MYO_ID = 1
RV_ID = 5
AORTA_ID = 6
SAMPLE_SIZE = 100
AORTA_CORE_MM = 5


def is_RV_contrast_image(image: np.ndarray, whs: np.ndarray, n_iter: int = 100) -> int:
    """Count how often random myocardium and RV samples have HU-values that are not significantly different.
    Each iteration draws SAMPLE_SIZE HU-values from the myocardium and from the RV and compares them with
    Welch's t-test.

    Args:
        image: 3D CT image in HU.
        whs: Whole heart segmentation with the same shape as image.
        n_iter: Number of t-tests.

    Returns:
        k, the number of t-tests with p > 0.05 out of n_iter.
    """
    myo_huvs = image[whs == MYO_ID]
    rv_huvs = image[whs == RV_ID]
    if min(myo_huvs.size, rv_huvs.size) < SAMPLE_SIZE:
        raise ValueError(f"Too few voxels to sample: myocardium {myo_huvs.size}, RV {rv_huvs.size}")

    N_accept = 0
    for _ in range(n_iter):
        sample_myo = np.random.choice(a=myo_huvs, size=SAMPLE_SIZE, replace=False)
        sample_rv = np.random.choice(a=rv_huvs, size=SAMPLE_SIZE, replace=False)
        ttest = stats.ttest_ind(a=sample_myo, b=sample_rv, equal_var=False)
        if ttest.pvalue > 0.05:
            N_accept += 1

    return N_accept


def check_quality(image: np.ndarray, whs: np.ndarray, spacing: tuple[float, float, float], parallel: int = 8) -> tuple[float, float, float]:
    """Signal-to-noise ratio, contrast-to-noise ratio and coefficient of variation of the aorta core.

    The aorta core is the part of the aorta more than AORTA_CORE_MM mm from its wall, which avoids partial volume
    voxels at the wall. Its mean HU is the signal and its standard deviation the noise; the median HU of the
    myocardium is the background. CNR is thus how big the difference between blood and muscle is in "noise units",
    e.g. (400 - 100) / 30 = 10.

    Args:
        image: 3D CT image in HU, indexed (z, y, x).
        whs: Whole heart segmentation with the same shape as image.
        spacing: Voxel spacing in mm in the array's axis order (z, y, x).
        parallel: Threads used for the distance transform.

    Returns:
        Tuple of (snr, cnr, cv).
    """
    sdf_arota = -edt.sdf(whs == AORTA_ID, anisotropy=spacing, parallel=parallel)
    slim_aorta = sdf_arota < -AORTA_CORE_MM
    aorta_huvs = image[slim_aorta]

    signal_bg = np.median(image[whs == MYO_ID])
    signal = np.mean(aorta_huvs, dtype=np.float64)
    noise = np.std(aorta_huvs, dtype=np.float64)

    snr = signal / noise
    cnr = (signal - signal_bg) / noise
    cv = noise / signal

    return snr, cnr, cv


def process_patient(patient_id: str, image_path: str, segmentation_path: str, n_iter: int) -> dict[str, object]:
    """Run both quality checks for one patient.

    Args:
        patient_id: Dataset id.
        image_path: CT image path.
        segmentation_path: TotalSegmentator heart-chambers segmentation path.
        n_iter: Number of t-tests in is_RV_contrast_image.

    Returns:
        One result row; error holds the error message if the patient failed.
    """
    row: dict[str, object] = {
        "patient_id": patient_id,
        "k": None,
        "snr": None,
        "cnr": None,
        "cv": None,
        "error": None,
        "image": image_path,
        "segmentation": segmentation_path,
    }
    try:
        image_sitk = sitk.ReadImage(image_path)
        spc_x, spc_y, spc_z = image_sitk.GetSpacing()
        image = sitk.GetArrayFromImage(image_sitk)
        whs = sitk.GetArrayFromImage(sitk.ReadImage(segmentation_path))
        if image.shape != whs.shape:
            raise ValueError(f"Image shape {image.shape} differs from segmentation shape {whs.shape}")

        row["k"] = is_RV_contrast_image(image, whs, n_iter=n_iter)
        row["snr"], row["cnr"], row["cv"] = check_quality(image, whs, spacing=(spc_z, spc_y, spc_x), parallel=1)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def finished_patients(run_folder: str) -> list[str]:
    """Ids of the patient folders in a pipeline run folder that have a done.json, numeric ids in numeric order.

    Args:
        run_folder: Run folder of the LVM thickness pipeline, ``output/<dataset>_<mm>mm``.

    Returns:
        Patient ids.
    """
    ids = [name for name in os.listdir(run_folder) if os.path.isfile(os.path.join(run_folder, name, DONE_MARKER))]
    return sorted(ids, key=lambda pid: (0, int(pid), "") if pid.isdigit() else (1, 0, pid))


def dataset_inputs(dataset: str, data: DataSource) -> DataSource:
    """Where to find the scans of a run without recorded inputs: the ``<dataset>_*`` variables if set, else ``data``.

    Args:
        dataset: Dataset name, e.g. ``CGPS1``.
        data: Data source from ``IMAGE_FOLDER`` and ``SEGMENTATION_FOLDER``.

    Returns:
        The data source to fall back to.
    """
    fields = ("image_folder", "segmentation_folder", "image_pattern", "segmentation_pattern")
    values = {field: os.environ.get(f"{dataset}_{field.upper()}") for field in fields}
    return DataSource(**values) if all(values.values()) else data


def recorded_inputs(patient_dir: str, patient_id: str, fallback: DataSource) -> tuple[str, str]:
    """The CT image and segmentation a patient's pipeline run was made from, as recorded in its done.json.

    Args:
        patient_dir: The patient's folder in the run folder.
        patient_id: Dataset id.
        fallback: Data source for inputs the done.json does not record (runs from before they were recorded).

    Returns:
        Tuple of (image path, segmentation path).
    """
    with open(os.path.join(patient_dir, DONE_MARKER)) as f:
        recorded = json.load(f)
    image = recorded.get("image") or fallback.image_path(patient_id)
    segmentation = recorded.get("segmentation") or fallback.segmentation_path(patient_id)
    return image, segmentation


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Compute RV contrast and CNR for every scan the LVM thickness pipeline finished."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset name of the pipeline run, as given to main_pipeline.py; results go to "
        "df/preprocessing/<dataset>_ct_quality.csv.",
    )
    parser.add_argument(
        "--aorta-exclusion-mm",
        type=float,
        default=AORTA_EXCLUSION_MM,
        help=f"Aortic exclusion distance of the run to read the scans from (default: {AORTA_EXCLUSION_MM}).",
    )
    parser.add_argument("--output-dir", default=None, help="Parent of the run folders (default: <PROJECT_ROOT>/output).")
    parser.add_argument("--workers", type=int, default=None, help="Patients processed at once (default: CPU count).")
    parser.add_argument("--n-iter", type=int, default=100, help="Number of t-tests per patient (default: 100).")
    return parser.parse_args()


def main() -> int:
    """Run the quality checks over the dataset and write the result table.

    Returns:
        Process exit code: 0 if every patient succeeded, else 1.
    """
    args = parse_args()
    root, data = load_environment()

    run_folder = run_output_dir(root, args.dataset, args.aorta_exclusion_mm, args.output_dir)
    if not os.path.isdir(run_folder):
        raise SystemExit(f"[ERROR] Run folder not found: {run_folder}")
    patients = finished_patients(run_folder)
    if not patients:
        raise SystemExit(f"[ERROR] No finished patients ({DONE_MARKER}) found in {run_folder}")
    fallback = dataset_inputs(args.dataset, data)
    inputs = {pid: recorded_inputs(os.path.join(run_folder, pid), pid, fallback) for pid in patients}

    workers = max(1, min(args.workers or os.cpu_count() or 1, len(patients)))
    print(f"Found {len(patients)} finished patients in {run_folder}, running with {workers} workers", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(process_patient, pid, *inputs[pid], args.n_iter)
            for pid in patients
        ]
        for i, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            if row["error"]:
                print(f"[{i}/{len(patients)}] patient {row['patient_id']}: FAILED - {row['error']}", flush=True)
            else:
                print(f"[{i}/{len(patients)}] patient {row['patient_id']}: k = {row['k']}, CNR = {row['cnr']:.2f}",
                      flush=True)

    order = {pid: i for i, pid in enumerate(patients)}
    results = pd.DataFrame(rows).sort_values("patient_id", key=lambda ids: ids.map(order))
    out_dir = os.path.join(root, "df", "preprocessing")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.dataset}_ct_quality.csv")
    results.to_csv(out_path, index=False)

    failed = results["error"].notna().sum()
    print(f"Finished {len(results) - failed}/{len(results)} patients. Results: {out_path}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
