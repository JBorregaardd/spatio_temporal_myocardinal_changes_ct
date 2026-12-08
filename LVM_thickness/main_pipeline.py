"""Run the LVM thickness pipeline over the whole dataset in parallel.

Each patient runs in its own ``main_single.py`` subprocess: a native crash in VTK/ITK then fails
only that patient instead of the batch, memory is fully released between patients, and every
patient gets its own log file. Finished patients (``done.json`` present, made from the same CT image)
are skipped, so an interrupted batch resumes where it stopped.

The patients are the CGPS1 and CGPS10 scans linked in the baseline/follow-up links file (``COMPARISON_DATA_FILE``;
rows with a link found and ED at both visits), found with the ``CGPS1_*`` and ``CGPS10_*`` image and segmentation
variables. Both datasets run in one pool of workers, each into its own run folder, and the links table with the status
of every scan is written to ``<PROJECT_ROOT>/df/CGPS1_CGPS10_links.csv``. ``--dataset CGPS1`` or ``CGPS10`` runs the
linked scans of one dataset only. Any other ``--dataset`` (e.g. ImageCAS) runs every id with one image and one
segmentation in ``IMAGE_FOLDER`` and ``SEGMENTATION_FOLDER``.

Examples:
    uv run LVM_thickness/main_pipeline.py --workers 8   # the linked scans, into output/CGPS1_0mm and output/CGPS10_0mm
    uv run LVM_thickness/main_pipeline.py --dataset CGPS10 --dry-run   # only the linked CGPS10 scans
    uv run LVM_thickness/main_pipeline.py --shard 0/8   # cluster: every 8th scan
    uv run LVM_thickness/main_pipeline.py --dataset ImageCAS_1-200 --aorta-exclusion-mm 2.5 --patients 1 2 3 --workers 2
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass

import pandas as pd
from tqdm import tqdm

from pipeline import (
    AORTA_EXCLUSION_MM,
    DataSource,
    PatientPaths,
    dataset_source,
    discover_patients,
    index_scans,
    load_environment,
    patient_paths,
    run_output_dir,
)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "comparative_analysis"))

from compare import LINK_COLUMNS, LINKS_FILE, link_table, load_comparison_file  # noqa: E402

WORKER_SCRIPT = os.path.join(HERE, "main_single.py")
SUMMARY_FIELDS = ["dataset", "patient_id", "status", "wall_seconds", "peak_memory_gb", "return_code", "log"]
LINKED_DATASETS = tuple(LINK_COLUMNS)
MAX_LISTED_PROBLEMS = 10


@dataclass(frozen=True)
class Job:
    """One scan to process.

    Attributes:
        dataset: Dataset name; the results go to ``paths.save_dir`` in the dataset's run folder.
        paths: Input and output paths of the scan.
        problem: Why the scan cannot run (an input file is missing or ambiguous); empty if it can.
    """

    dataset: str
    paths: PatientPaths
    problem: str = ""


def physical_cores() -> int:
    """Physical core count, falling back to half the logical count."""
    try:
        import psutil

        return psutil.cpu_count(logical=False) or max(1, (os.cpu_count() or 2) // 2)
    except ImportError:
        return max(1, (os.cpu_count() or 2) // 2)


def available_memory_gb() -> float | None:
    """Currently available system memory in GB, or None if psutil is unavailable."""
    try:
        import psutil

        return psutil.virtual_memory().available / 1e9
    except ImportError:
        return None


def default_workers(memory_per_worker_gb: float) -> int:
    """Largest worker count that fits both the physical cores and currently free RAM.

    Args:
        memory_per_worker_gb: Expected peak memory of one patient.

    Returns:
        Worker count, at least 1.
    """
    cores = physical_cores()
    free = available_memory_gb()
    by_memory = cores if free is None else int((free - 1.0) // memory_per_worker_gb)
    return max(1, min(cores, by_memory))


def discovered_jobs(root: str, data: DataSource, dataset: str, output_dir: str) -> list[Job]:
    """One job per patient with exactly one image and one segmentation in the data source.

    Args:
        root: Project root.
        data: Location and naming of the images and segmentations.
        dataset: Dataset name.
        output_dir: The run folder of the dataset.

    Returns:
        The jobs, numeric ids in numeric order.
    """
    return [Job(dataset, patient_paths(root, data, pid, output_dir)) for pid in discover_patients(data)]


def link_jobs(table: pd.DataFrame, sources: dict[str, DataSource], output_dirs: dict[str, str]) -> list[Job]:
    """One job per scan in the links table: the scan of each dataset of every link, in the table's order.

    The image and segmentation of a scan are the files matching the dataset's patterns for its patient id whose
    first path part below the folder is the scan's NIFTI file name, e.g. ``CGPS-1-august-2026_00001_SERIES0005.nii.gz``
    and ``CGPS-1-august-2026_00001_SERIES0005/segmentations/heartchambers_highres.nii.gz``. A scan in several links
    runs once; an id linked with different scans of its dataset runs its first scan only, with a warning.

    Args:
        table: Links table from ``compare.link_table`` with the ids in ``<dataset>`` and the NIFTI file names in
            ``<dataset>_scan``.
        sources: Data source of each dataset.
        output_dirs: Run folder of each dataset.

    Returns:
        The jobs; ``problem`` says why a scan cannot run.
    """
    indexes = {
        dataset: (
            index_scans(source.image_folder, source.image_pattern),
            index_scans(source.segmentation_folder, source.segmentation_pattern),
        )
        for dataset, source in sources.items()
    }
    jobs: list[Job] = []
    scans: dict[tuple[str, str], str] = {}
    for row in table.to_dict("records"):
        for dataset, source in sources.items():
            patient_id, scan = row[dataset], row[f"{dataset}_scan"]
            if (dataset, patient_id) in scans:
                if scans[dataset, patient_id] != scan:
                    print(f"[WARN] {dataset} {patient_id} is linked with the scans {scans[dataset, patient_id]} and "
                          f"{scan}; only {scans[dataset, patient_id]} is run.")
                continue
            scans[dataset, patient_id] = scan
            image_index, segmentation_index = indexes[dataset]
            found = {
                "image": image_index.get((patient_id, scan), []),
                "segmentation": segmentation_index.get((patient_id, scan), []),
            }
            folders = {"image": source.image_folder, "segmentation": source.segmentation_folder}
            problem = "; ".join(
                f"{len(files) or 'no'} {kind} file(s) of scan {scan} in {folders[kind]}"
                for kind, files in found.items()
                if len(files) != 1
            )
            inputs = {kind: files[0] if len(files) == 1 else os.path.join(folders[kind], scan)
                      for kind, files in found.items()}
            paths = PatientPaths(
                patient_id, inputs["image"], inputs["segmentation"], os.path.join(output_dirs[dataset], patient_id)
            )
            jobs.append(Job(dataset, paths, problem))
    return jobs


def scan_status(job: Job) -> str:
    """``done`` (finished from this scan), ``missing_input`` or ``not_done`` (not run, failed or still running)."""
    if job.problem:
        return "missing_input"
    return "done" if job.paths.is_done() else "not_done"


def links_with_status(table: pd.DataFrame, jobs: list[Job]) -> pd.DataFrame:
    """The links table with the status of each linked scan in ``<dataset>_status``, read from the run folders.

    Args:
        table: Links table with the ids in ``<dataset>``.
        jobs: The jobs of every linked scan.

    Returns:
        A copy of the table with one status column per dataset.
    """
    status = {(job.dataset, job.paths.patient_id): scan_status(job) for job in jobs}
    table = table.copy()
    for dataset in LINKED_DATASETS:
        table[f"{dataset}_status"] = [status.get((dataset, pid), "not_done") for pid in table[dataset]]
    return table


def write_table(table: pd.DataFrame, path: str) -> None:
    """Write ``table`` to ``path`` as csv in one step, so a reader never sees a half-written file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    table.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_link_jobs(args: argparse.Namespace, root: str, parent_dir: str) -> tuple[pd.DataFrame, list[Job]]:
    """The links table in ``COMPARISON_DATA_FILE`` and the jobs of every linked scan of both datasets.

    Args:
        args: Parsed command-line arguments.
        root: Project root.
        parent_dir: Parent of the run folders.

    Returns:
        Tuple of (links table, jobs).
    """
    links_file = load_comparison_file()
    if not os.path.isfile(links_file):
        raise SystemExit(f"[ERROR] Links file not found: {links_file}")
    links = pd.read_csv(links_file, dtype=str)
    try:
        table = link_table(links)
    except ValueError as error:
        raise SystemExit(f"[ERROR] {error}\nColumns in {links_file}: {list(links.columns)}")
    print(f"Links: {len(table)} of {len(links)} rows in {links_file} are linked ED scans.")
    sources = {dataset: dataset_source(dataset) for dataset in LINKED_DATASETS}
    output_dirs = {
        dataset: run_output_dir(root, dataset, args.aorta_exclusion_mm, parent_dir) for dataset in LINKED_DATASETS
    }
    return table, link_jobs(table, sources, output_dirs)


def select_jobs(args: argparse.Namespace, jobs: list[Job]) -> list[Job]:
    """Apply --patients, --shard and --limit to the jobs."""
    selected = jobs
    if args.patients:
        wanted = set(args.patients)
        missing = sorted(wanted - {job.paths.patient_id for job in jobs})
        if missing:
            raise SystemExit(f"[ERROR] No image+segmentation pair for patient(s): {', '.join(missing)}")
        selected = [job for job in jobs if job.paths.patient_id in wanted]
    if args.shard:
        index, count = (int(x) for x in args.shard.split("/"))
        if not 0 <= index < count:
            raise SystemExit(f"[ERROR] --shard index must be in [0, {count}), got {index}")
        selected = selected[index::count]
    if args.limit:
        selected = selected[: args.limit]
    return selected


def report_problems(jobs: list[Job]) -> None:
    """Print the scans that cannot run because an input file is missing or ambiguous."""
    problems = [job for job in jobs if job.problem]
    if not problems:
        return
    print(f"[WARN] {len(problems)} linked scan(s) cannot run (missing_input in the links table):")
    for job in problems[:MAX_LISTED_PROBLEMS]:
        print(f"  {job.dataset} {job.paths.patient_id}: {job.problem}")
    if len(problems) > MAX_LISTED_PROBLEMS:
        print(f"  ... and {len(problems) - MAX_LISTED_PROBLEMS} more")


def worker_environment(threads: int) -> dict[str, str]:
    """Environment for a patient subprocess, capped at ``threads`` threads per native library."""
    env = os.environ.copy()
    t = str(threads)
    env.update(
        OMP_NUM_THREADS=t,
        OPENBLAS_NUM_THREADS=t,
        MKL_NUM_THREADS=t,
        ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=t,
        VTK_SMP_MAX_THREADS=t,
        LVM_THREADS=t,
        MPLBACKEND="Agg",
        PYTHONUNBUFFERED="1",
    )
    return env


class BatchRunner:
    """Runs patient subprocesses concurrently and records each outcome.

    Args:
        args: Parsed command-line arguments.
        output_dir: Parent of all output: a job's run folder is ``<output_dir>/<dataset>_<aorta_exclusion_mm>mm``.
        threads: Native threads allowed per patient subprocess.
    """

    def __init__(self, args: argparse.Namespace, output_dir: str, threads: int) -> None:
        self.args = args
        self.output_dir = output_dir
        self.env = worker_environment(threads)
        self.running: set[subprocess.Popen] = set()
        self.lock = threading.Lock()
        self.stopping = False

    def command(self, job: Job) -> list[str]:
        """Command line that processes one scan."""
        cmd = [
            sys.executable, WORKER_SCRIPT, "--patient-id", job.paths.patient_id, "--output-dir", self.output_dir,
            "--dataset", job.dataset, "--aorta-exclusion-mm", str(self.args.aorta_exclusion_mm),
            "--image", job.paths.image, "--segmentation", job.paths.segmentation,
        ]
        if self.args.no_plots:
            cmd.append("--no-plots")
        if not self.args.debug_meshes:
            cmd.append("--no-debug-meshes")
        return cmd

    def run_one(self, job: Job) -> dict[str, object]:
        """Process one scan in a subprocess, logging to ``<save_dir>/pipeline.log``.

        Returns:
            One summary row.
        """
        paths = job.paths
        os.makedirs(paths.save_dir, exist_ok=True)
        log_path = os.path.join(paths.save_dir, "pipeline.log")
        start = time.perf_counter()
        return_code: int | None = None
        status = "failed"
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            with self.lock:
                if self.stopping:
                    return {"dataset": job.dataset, "patient_id": paths.patient_id, "status": "cancelled",
                            "log": log_path}
                proc = subprocess.Popen(
                    self.command(job), stdout=log, stderr=subprocess.STDOUT, env=self.env, cwd=HERE
                )
                self.running.add(proc)
            try:
                return_code = proc.wait(timeout=self.args.timeout_min * 60)
                status = "ok" if return_code == 0 and paths.is_done() else "failed"
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                status = "timeout"
            finally:
                with self.lock:
                    self.running.discard(proc)
        if self.stopping and status != "ok":
            status = "cancelled"
        return {
            "dataset": job.dataset,
            "patient_id": paths.patient_id,
            "status": status,
            "wall_seconds": round(time.perf_counter() - start, 1),
            "peak_memory_gb": self._peak_memory(paths) if status == "ok" else None,
            "return_code": return_code,
            "log": log_path,
        }

    def stop(self) -> None:
        """Stop launching patients and kill the ones in flight."""
        with self.lock:
            self.stopping = True
            for proc in self.running:
                proc.kill()

    @staticmethod
    def _peak_memory(paths: PatientPaths) -> float | None:
        try:
            with open(paths.done_marker) as f:
                return json.load(f).get("peak_memory_gb")
        except (OSError, ValueError):
            return None


def run_batch(
    args: argparse.Namespace, todo: list[Job], parent_dir: str, workers: int, threads: int
) -> tuple[list[dict[str, object]], list[str]]:
    """Run the jobs in parallel, writing one ``batch_summary_<time>.csv`` to the run folder of each dataset.

    Args:
        args: Parsed command-line arguments.
        todo: The jobs to run.
        parent_dir: Parent of the run folders.
        workers: Jobs run at once.
        threads: Native threads per job.

    Returns:
        Tuple of (one summary row per finished job, paths of the summary files).
    """
    stamp = time.strftime("%Y%m%d_%H%M%S")
    runner = BatchRunner(args, parent_dir, threads)
    results: list[dict[str, object]] = []
    with ExitStack() as stack:
        writers = {}
        for dataset, run_dir in sorted({(job.dataset, os.path.dirname(job.paths.save_dir)) for job in todo}):
            os.makedirs(run_dir, exist_ok=True)
            summary_file = stack.enter_context(
                open(os.path.join(run_dir, f"batch_summary_{stamp}.csv"), "w", newline="")
            )
            writers[dataset] = (csv.DictWriter(summary_file, fieldnames=SUMMARY_FIELDS), summary_file)
            writers[dataset][0].writeheader()
        pool = ThreadPoolExecutor(max_workers=workers)
        pending: set[Future] = {pool.submit(runner.run_one, job) for job in todo}
        progress = tqdm(total=len(todo), unit="scan", dynamic_ncols=True)
        try:
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    row = future.result()
                    results.append(row)
                    writer, summary_file = writers[row["dataset"]]
                    writer.writerow(row)
                    summary_file.flush()
                    failed = sum(r["status"] != "ok" for r in results)
                    progress.set_postfix(ok=len(results) - failed, failed=failed, last=row["patient_id"])
                    progress.update()
                    if row["status"] != "ok":
                        tqdm.write(f"[{row['status'].upper()}] {row['dataset']} patient {row['patient_id']} - "
                                   f"see {row['log']}")
        except KeyboardInterrupt:
            tqdm.write("\nInterrupted: stopping workers. Finished patients are kept; rerun to resume.")
            runner.stop()
            for future in pending:
                future.cancel()
        finally:
            progress.close()
            pool.shutdown(wait=True, cancel_futures=True)
        summary_paths = [summary_file.name for _, summary_file in writers.values()]
    return results, summary_paths


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run the LVM thickness pipeline over the whole dataset.")
    parser.add_argument("--workers", type=int, default=None,
                        help="Patients processed at once (default: as many as fit in free RAM and physical cores).")
    parser.add_argument("--threads-per-worker", type=int, default=None,
                        help="Native threads per patient (default: physical cores / workers).")
    parser.add_argument("--memory-per-worker-gb", type=float, default=5.0,
                        help="Peak RAM budgeted per patient when choosing --workers (default: 5; ~3.7 GB measured "
                             "on the smallest scan, ~5 GB expected on the median 512x512x275 scan).")
    parser.add_argument("--patients", nargs="+", default=None, help="Only these patient ids.")
    parser.add_argument("--shard", default=None, metavar="INDEX/COUNT",
                        help="Take every COUNT-th patient starting at INDEX, e.g. $SLURM_ARRAY_TASK_ID/8.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most this many patients.")
    parser.add_argument("--dataset", default=None,
                        help="Default: the CGPS1 and CGPS10 scans linked in COMPARISON_DATA_FILE, with the links "
                             f"table and their status written to df/{LINKS_FILE}. {' or '.join(LINKED_DATASETS)}: the "
                             "linked scans of that dataset only. Any other name (e.g. ImageCAS_1-200): every patient "
                             "in IMAGE_FOLDER and SEGMENTATION_FOLDER. Results go to "
                             "<output-dir>/<dataset>_<aorta-exclusion-mm>mm/.")
    parser.add_argument("--output-dir", default=None,
                        help="Parent of the run folders (default: <PROJECT_ROOT>/output).")
    parser.add_argument("--overwrite", action="store_true", help="Reprocess patients that already have done.json.")
    parser.add_argument("--no-plots", action="store_true", help="Skip the histogram and bullseye figures (~25s each).")
    parser.add_argument("--debug-meshes", action="store_true", help="Also write the QA-only vectors.vtk mesh (~7s).")
    parser.add_argument("--aorta-exclusion-mm", type=float, default=0.0,
                        help=f"Ignore thickness within this distance (mm) of the aorta; 0 disables it "
                             f"(default: {AORTA_EXCLUSION_MM}).")
    parser.add_argument("--timeout-min", type=float, default=30.0,
                        help="Kill a patient that runs longer than this (default: 30).")
    parser.add_argument("--dry-run", action="store_true", help="List what would run and exit.")
    return parser.parse_args()


def main() -> int:
    """Run the batch.

    Returns:
        Process exit code: 0 if every attempted patient succeeded, else 1.
    """
    args = parse_args()
    root, data = load_environment()
    parent_dir = os.path.abspath(args.output_dir or os.path.join(root, "output"))

    links: pd.DataFrame | None = None
    if args.dataset and args.dataset not in LINKED_DATASETS:
        all_jobs = discovered_jobs(root, data, args.dataset, run_output_dir(root, args.dataset,
                                                                            args.aorta_exclusion_mm, parent_dir))
        jobs = all_jobs
    else:
        links, all_jobs = load_link_jobs(args, root, parent_dir)
        jobs = [job for job in all_jobs if not args.dataset or job.dataset == args.dataset]
        report_problems(jobs)
        jobs = [job for job in jobs if not job.problem]

    selected = select_jobs(args, jobs)
    todo = [job for job in selected if args.overwrite or not job.paths.is_done()]

    workers = args.workers or default_workers(args.memory_per_worker_gb)
    workers = max(1, min(workers, len(todo))) if todo else 0
    threads = args.threads_per_worker or max(1, physical_cores() // max(workers, 1))

    free = available_memory_gb()
    for dataset in sorted({job.dataset for job in selected}):
        n_selected = sum(job.dataset == dataset for job in selected)
        n_todo = sum(job.dataset == dataset for job in todo)
        print(f"{dataset}: patients selected: {n_selected}  already done (skipped): {n_selected - n_todo}  "
              f"to run: {n_todo}  output: {run_output_dir(root, dataset, args.aorta_exclusion_mm, parent_dir)}")
    print(f"Workers: {workers}  threads/worker: {threads}  "
          f"free RAM: {'unknown' if free is None else f'{free:.1f} GB'}")
    if workers and free is not None and workers * args.memory_per_worker_gb > free:
        print(f"[WARN] {workers} workers x {args.memory_per_worker_gb:.1f} GB exceeds free RAM; expect swapping.")
    if args.dry_run:
        for job in todo:
            print(f"  would run {job.dataset} {job.paths.patient_id}: {os.path.basename(job.paths.image)}")
        return 0

    start = time.perf_counter()
    results, summary_paths = run_batch(args, todo, parent_dir, workers, threads) if todo else ([], [])
    elapsed = time.perf_counter() - start

    if links is not None:
        table_path = os.path.join(root, "df", LINKS_FILE)
        table = links_with_status(links, all_jobs)
        write_table(table, table_path)
        counts = {dataset: table[f"{dataset}_status"].value_counts().to_dict() for dataset in LINKED_DATASETS}
        print(f"Links table ({len(table)} links, status per dataset {counts}): {table_path}")

    if not todo:
        return 0
    ok = [r for r in results if r["status"] == "ok"]
    bad = [r for r in results if r["status"] != "ok"]
    peaks = [r["peak_memory_gb"] for r in ok if r.get("peak_memory_gb")]
    print(f"\nFinished {len(ok)}/{len(todo)} in {elapsed / 60:.1f} min"
          + (f" ({elapsed / len(ok):.0f}s wall per patient)" if ok else "")
          + (f", peak memory per patient {min(peaks):.1f}-{max(peaks):.1f} GB" if peaks else ""))
    if bad:
        print(f"Not ok ({len(bad)}): {' '.join(str(r['dataset']) + ':' + str(r['patient_id']) for r in bad)}")
        for dataset in sorted({str(r["dataset"]) for r in bad}):
            ids = " ".join(str(r["patient_id"]) for r in bad if r["dataset"] == dataset)
            print(f"Retry with: --dataset {dataset} --patients {ids}")
    print(f"Summaries: {' '.join(summary_paths)}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
