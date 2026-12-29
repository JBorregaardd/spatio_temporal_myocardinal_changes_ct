"""Run the LVM thickness pipeline for a single patient.

Also the per-patient worker that ``main_pipeline.py`` launches for every patient in the dataset.
"""
import argparse
import os
import sys
import traceback

from pipeline import (
    AORTA_EXCLUSION_MM,
    PatientPaths,
    dataset_inputs,
    load_environment,
    patient_paths,
    process_patient,
    run_output_dir,
)


def main() -> int:
    """Parse arguments and process one patient.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(description="Run the LVM thickness pipeline for a single patient.")
    parser.add_argument(
        "--patient-id",
        default=os.environ.get("PATIENT_ID", "1"),
        help="Patient id to process (default: $PATIENT_ID from .env, else '1'). "
             "Useful for cluster array jobs, e.g. --patient-id $SLURM_ARRAY_TASK_ID.",
    )
    parser.add_argument("--dataset", required=True,
                        help="Dataset name; results go to <output-dir>/<dataset>_<aorta-exclusion-mm>/<patient-id>.")
    parser.add_argument("--output-dir", default=None,
                        help="Parent of the run folders (default: <PROJECT_ROOT>/output).")
    parser.add_argument("--no-plots", action="store_true", help="Skip the histogram and bullseye figures.")
    parser.add_argument("--no-debug-meshes", action="store_true", help="Skip writing the QA-only vectors.vtk mesh.")
    parser.add_argument("--aorta-exclusion-mm", type=float, default=AORTA_EXCLUSION_MM,
                        help=f"Ignore thickness within this distance (mm) of the aorta; 0 disables it "
                             f"(default: {AORTA_EXCLUSION_MM}).")
    parser.add_argument("--image", default=None,
                        help="CT image to use instead of finding it with <dataset>_IMAGE_FOLDER/_IMAGE_PATTERN, "
                             "else IMAGE_FOLDER/IMAGE_PATTERN (with --segmentation).")
    parser.add_argument("--segmentation", default=None,
                        help="Heart-chambers segmentation to use instead of finding it with "
                             "<dataset>_SEGMENTATION_FOLDER/_SEGMENTATION_PATTERN, else "
                             "SEGMENTATION_FOLDER/SEGMENTATION_PATTERN (with --image).")
    args = parser.parse_args()
    if (args.image is None) != (args.segmentation is None):
        parser.error("--image and --segmentation must be given together.")

    root, data = load_environment()
    output_dir = run_output_dir(root, args.dataset, args.aorta_exclusion_mm, args.output_dir)
    if args.image:
        paths = PatientPaths(args.patient_id, args.image, args.segmentation, os.path.join(output_dir, args.patient_id))
    else:
        try:
            paths = patient_paths(root, dataset_inputs(args.dataset, data), args.patient_id, output_dir)
        except ValueError as error:
            print(f"[ERROR] {error}")
            return 1

    print(f"Checking files for patient {paths.patient_id}:")
    print(f"  Image:        {paths.image} -> Exists: {os.path.exists(paths.image)}")
    print(f"  Segmentation: {paths.segmentation} -> Exists: {os.path.exists(paths.segmentation)}")
    if not (os.path.exists(paths.image) and os.path.exists(paths.segmentation)):
        print("\n[ERROR] One or both input files were not found. Please check the paths above before proceeding.")
        return 1

    print(f"\n[START] Saving results to: {paths.save_dir}", flush=True)
    try:
        timings = process_patient(
            paths,
            plots=not args.no_plots,
            save_debug_meshes=not args.no_debug_meshes,
            log=lambda msg: print(msg, flush=True),
            aorta_exclusion_mm=args.aorta_exclusion_mm,
        )
    except Exception:
        print("\n[ERROR DURING EXECUTION]")
        traceback.print_exc()
        return 1
    print(f"Done! Total {sum(timings.values()):.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
