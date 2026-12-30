"""Tests for the GloViTa training CLI in side_project/valve_planes/valve.py (no GloViTa or GPU needed)."""
import csv
import json
import math
import os
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "side_project" / "valve_planes"))

import valve  # noqa: E402
from train_glovita import checkpoint_files, split_mirror_axes  # noqa: E402

RUN_NAME = "20261104_124730_nnfoundationencoder_classificationhead_full_finetuning_04f53122"


def make_run(
    experiments: Path,
    name: str,
    data_root_dir: str,
    val_values: list[float],
    done: bool,
    fold: str = "0",
    cv_folds: int | None = None,
    metric: str | None = None,
) -> Path:
    """Write a minimal GloViTa fold folder of run ``name`` and return it."""
    fold_dir = experiments / "generic_3d_dataset" / name / fold
    (fold_dir / "checkpoints").mkdir(parents=True)
    if done:
        (fold_dir / "checkpoints" / "best.pt").write_bytes(b"")
    training = {"epochs": 100, **({"cv_folds": cv_folds} if cv_folds else {})}
    if metric:
        training["best_checkpoint_metric"] = metric
    resolved = {
        "data": {"data_root_dir": data_root_dir},
        "model": {"encoder": {"checkpoint_path": "checkpoints/nnFoundationViT/checkpoint_final.pth"}},
        "peft": {"method": "full_finetuning"},
        "optimizer": {"lr": 1e-4},
        "training": training,
        "add_log": {"note": "baseline"},
    }
    (fold_dir / "resolved_config.json").write_text(json.dumps(resolved))
    key = metric or "val_AUROC"
    val = [{"epoch": epoch, key: value} for epoch, value in enumerate(val_values)]
    (fold_dir / "metrics.json").write_text(json.dumps({"train": [], "val": val}))
    if done:
        final = {"final_val_F1": 0.9, "final_val_Balanced_Accuracy": max(val_values)}
        (fold_dir / "final_val_metrics.json").write_text(json.dumps(final))
    return fold_dir


def write_predictions(path: Path, rows: list[tuple[str, int, int, float]]) -> None:
    """Write a predictions CSV in the format of predictions_to_csv.py."""
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case_id", "label", "pred", "p_open"])
        writer.writerows(rows)


@pytest.fixture
def config() -> dict:
    return valve.load_config()


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    data_dir, glovita_dir = tmp_path / "data", tmp_path / "glovita"
    data_dir.mkdir()
    glovita_dir.mkdir()
    monkeypatch.setenv("VALVE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("GLOVITA_DIR", str(glovita_dir))
    monkeypatch.setenv("VALVE_RESULTS_DIR", str(tmp_path / "results"))
    return data_dir, glovita_dir


def test_split_mirror_axes_removes_the_option() -> None:
    axes, rest = split_mirror_axes(["--mirror_axes", "0", "1", "--task.metrics", "f1", "data:x"])
    assert axes == [0, 1]
    assert rest == ["--task.metrics", "f1", "data:x"]


def test_split_mirror_axes_defaults_when_absent() -> None:
    assert split_mirror_axes(["data:x"]) == ([0, 1], ["data:x"])


def test_checkpoint_files_keep_only_best_and_final_last() -> None:
    assert checkpoint_files(epoch=7, n_epochs=100, is_best=True) == ["best.pt"]
    assert checkpoint_files(epoch=7, n_epochs=100, is_best=False) == []
    assert checkpoint_files(epoch=99, n_epochs=100, is_best=False) == ["last.pt"]


def test_save_lean_checkpoint_writes_weights_without_optimizer(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from train_glovita import save_lean_checkpoint

    model = torch.nn.Linear(2, 1)
    trainer = SimpleNamespace(
        cfg=SimpleNamespace(epochs=3), log_dir=tmp_path, accelerator=SimpleNamespace(unwrap_model=lambda m: m)
    )
    save_lean_checkpoint(trainer, model, None, epoch=0, is_best=True)
    save_lean_checkpoint(trainer, model, None, epoch=1, is_best=False)
    save_lean_checkpoint(trainer, model, None, epoch=2, is_best=False)
    files = sorted(path.name for path in (tmp_path / "checkpoints").iterdir())
    assert files == ["best.pt", "last.pt"]
    state = torch.load(tmp_path / "checkpoints" / "best.pt")
    assert set(state) == {"epoch", "model"} and state["epoch"] == 0


def test_train_settings_applies_smoke_then_command_line(config: dict) -> None:
    settings = valve.train_settings(config, smoke=True, overrides={"lr": 1e-5, "epochs": None})
    assert settings["epochs"] == config["smoke"]["epochs"]
    assert settings["lr"] == 1e-5
    assert settings["batch_size"] == config["train"]["batch_size"]


def test_build_train_args_full_run(config: dict) -> None:
    settings = valve.train_settings(config, smoke=False, overrides={"note": "baseline"})
    args = valve.build_train_args(config, settings, Path("/data/crops/mitral"))
    assert args[:3] == ["--mirror_axes", "0", "1"]
    assert args[args.index("--optimizer.lr") + 1] == "0.0001"
    assert args[args.index("--add_log.note") + 1] == "baseline"
    assert args[args.index("--model.encoder.checkpoint_path") + 1] == config["encoders"]["vit"]
    assert "--training.train_steps_per_epoch" not in args
    assert args[args.index("--training.cv_folds") + 1] == str(config["train"]["cv_folds"])
    assert args[args.index("--model.head.dropout") + 1] == str(float(config["train"]["head_dropout"]))
    assert args.index("model.head:classification_head_config") < args.index("--model.head.dropout")
    assert args.index("data:generic3d_dataset_config") < args.index("model.encoder:nnfoundation_encoder_config")
    assert args[-1] == "logger:no_logger_config"


def test_build_train_args_smoke_linear_probe_cnn(config: dict) -> None:
    overrides = {"linear_probe": True, "encoder": "cnn"}
    args = valve.build_train_args(config, valve.train_settings(config, True, overrides), Path("crops/aortic"))
    assert args[args.index("--training.train_steps_per_epoch") + 1] == "10"
    assert args[args.index("--training.cv_folds") + 1] == "1"
    assert args[args.index("--model.encoder.checkpoint_path") + 1] == config["encoders"]["cnn"]
    assert args[-1] == "peft:linear_probing_config"


@pytest.mark.parametrize("path", ["/data/crops/mitral", "C:\\data\\crops\\mitral", "/data/crops/mitral/"])
def test_valve_of_handles_linux_and_windows_paths(path: str) -> None:
    assert valve.valve_of(path) == "mitral"


def test_find_select_and_summarize_runs(tmp_path: Path, env: tuple[Path, Path]) -> None:
    _, glovita_dir = env
    experiments = glovita_dir / "experiments"
    make_run(experiments, RUN_NAME, "/data/crops/mitral", [0.7, 0.9, 0.8], done=True)
    later = RUN_NAME.replace("124730", "150000").replace("04f53122", "aaaaaaaa")
    make_run(experiments, later, "C:\\data\\crops\\mitral", [0.6], done=True)
    unfinished = RUN_NAME.replace("124730", "160000").replace("04f53122", "cccccccc")
    make_run(experiments, unfinished, "/data/crops/mitral", [0.6], done=False)
    make_run(experiments, RUN_NAME.replace("04f53122", "bbbbbbbb"), "/data/crops/aortic", [0.5], done=True)

    paths = valve.load_paths()
    assert [run.valve for run in valve.find_runs(experiments)] == ["mitral", "aortic", "mitral", "mitral"]
    assert valve.select_experiment(paths, "mitral", None).name == later
    assert valve.select_experiment(paths, "mitral", "04f53122").name == RUN_NAME

    summary = valve.summarize_experiment(valve.select_experiment(paths, "mitral", "04f53122"))
    assert summary["run"] == "20261104_124730_04f53122"
    assert (summary["encoder"], summary["best_metric"], summary["best_val_mean"], summary["best_epochs"]) == (
        "vit",
        "AUROC",
        0.9,
        [1],
    )
    assert (summary["epochs"], summary["status"], summary["note"]) == ("3/100", "done", "baseline")
    assert (summary["n_folds"], summary["folds_done"], summary["best_val_spread"]) == (1, 1, 0.0)


def test_summarize_cross_validation_averages_the_folds(env: tuple[Path, Path]) -> None:
    _, glovita_dir = env
    experiments = glovita_dir / "experiments"
    metric = "val_Balanced_Accuracy"
    for fold, values in enumerate([[0.5, 0.8], [0.6, 1.0], [0.9, 0.7]]):
        make_run(experiments, RUN_NAME, "/data/crops/aortic", values, True, str(fold), cv_folds=3, metric=metric)

    (experiment,) = valve.find_experiments(experiments)
    assert [run.path.name for run in experiment.folds] == ["0", "1", "2"]
    summary = valve.summarize_experiment(experiment)
    assert summary["best_metric"] == "Balanced_Accuracy"
    assert summary["best_vals"] == [0.8, 1.0, 0.9]
    assert summary["best_epochs"] == [1, 1, 0]
    assert summary["best_val_mean"] == pytest.approx(0.9)
    assert summary["best_val_spread"] == pytest.approx(0.1)
    assert summary["final_val_balanced_accuracy"] == pytest.approx(0.9)
    assert (summary["folds_done"], summary["status"]) == (3, "done")


def test_cli_test_refuses_unfinished_cross_validation(env: tuple[Path, Path]) -> None:
    data_dir, glovita_dir = env
    experiments = glovita_dir / "experiments"
    crops = str(data_dir / "crops" / "aortic")
    make_run(experiments, RUN_NAME, crops, [0.8], done=True, fold="0", cv_folds=5)
    make_run(experiments, RUN_NAME, crops, [0.8], done=False, fold="1", cv_folds=5)
    result = CliRunner().invoke(valve.app, ["test", "aortic"])
    assert result.exit_code == 1
    assert "Only 1 of 5 folds" in " ".join(result.output.split())


def test_select_experiment_without_runs_exits(env: tuple[Path, Path]) -> None:
    with pytest.raises(valve.typer.Exit):
        valve.select_experiment(valve.load_paths(), "mitral", None)


def test_compute_metrics_worked_example() -> None:
    rows = [{"label": 0, "pred": 0, "p_open": 0.1}] * 54 + [{"label": 0, "pred": 1, "p_open": 0.6}] * 6
    rows += [{"label": 1, "pred": 0, "p_open": 0.4}] * 10 + [{"label": 1, "pred": 1, "p_open": 0.9}] * 30
    metrics = valve.compute_metrics(rows)
    assert metrics["accuracy"] == pytest.approx(0.84)
    assert metrics["balanced_accuracy"] == pytest.approx(0.825)
    assert metrics["f1_macro"] == pytest.approx((60 / 76 + 108 / 124) / 2)
    assert metrics["confusion"]["true open"] == {"pred closed": 10, "pred open": 30}


def test_compute_metrics_without_both_classes_has_no_auroc() -> None:
    assert valve.compute_metrics([{"label": 0, "pred": 0, "p_open": 0.2}])["auroc"] is None


def test_split_counts(tmp_path: Path) -> None:
    (tmp_path / "labels.json").write_text(json.dumps({"S1": 0, "S2": 1, "S3": 1}))
    (tmp_path / "splits.json").write_text(json.dumps({"train": ["S1", "S2"], "val": ["S3"], "test": []}))
    counts = valve.split_counts(tmp_path)
    assert (counts["train"][0], counts["train"][1], counts["val"][1], sum(counts["test"].values())) == (1, 1, 1, 0)


def test_split_counts_of_a_fold(tmp_path: Path) -> None:
    (tmp_path / "labels.json").write_text(json.dumps({"S1": 0, "S2": 1, "S3": 1}))
    folds = [{"train": ["S1"], "val": ["S2"], "test": ["S3"]}, {"train": ["S2"], "val": ["S1"], "test": ["S3"]}]
    (tmp_path / "splits.json").write_text(json.dumps(folds))
    assert len(valve.read_splits(tmp_path)) == 2
    assert valve.split_counts(tmp_path, fold=1)["val"] == {0: 1}


def test_cli_train_stops_when_splits_have_too_few_folds(env: tuple[Path, Path], config: dict) -> None:
    data_dir, glovita_dir = env
    python = glovita_dir / ".venv" / ("Scripts/python.exe" if valve.os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True)
    python.write_bytes(b"")
    weights = glovita_dir / config["encoders"]["vit"]
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"")
    crops = data_dir / "crops" / "aortic"
    crops.mkdir(parents=True)
    (crops / "dataset.json").write_text("{}")
    (crops / "splits.json").write_text(json.dumps({"train": [], "val": [], "test": []}))
    result = CliRunner().invoke(valve.app, ["train", "aortic", "--folds", "5"])
    assert result.exit_code == 1
    assert "--folds 5" in " ".join(result.output.split())


def test_cli_train_dry_run_prints_the_command(env: tuple[Path, Path]) -> None:
    data_dir, _ = env
    result = CliRunner().invoke(valve.app, ["train", "aortic", "--lr", "1e-5", "--linear-probe", "--dry-run"])
    assert result.exit_code == 0, result.output
    output = " ".join(result.output.split())
    assert "train_glovita.py" in output
    assert "--optimizer.lr 1e-05" in output
    assert "peft:linear_probing_config" in output
    assert "aortic" in output


def test_cli_errors_with_phase(env: tuple[Path, Path]) -> None:
    data_dir, glovita_dir = env
    fold = make_run(glovita_dir / "experiments", RUN_NAME, str(data_dir / "crops" / "mitral"), [0.9], done=True)
    write_predictions(
        fold / "test_predictions.csv", [("S1", 0, 0, 0.1), ("S2", 0, 1, 0.7), ("S3", 1, 1, 0.9), ("S4", 1, 1, 0.8)]
    )
    with open(data_dir / "blinded_key.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["scan_id", "patient_id", "phase"])
        writer.writerows([("S1", "P1", "ED"), ("S2", "P1", "ES"), ("S3", "P2", "ED"), ("S4", "P2", "ES")])

    result = CliRunner().invoke(valve.app, ["errors", "mitral", "--show-phase"])
    assert result.exit_code == 0, result.output
    assert "1 of 4 test scans misclassified" in result.output
    assert "S2" in result.output and "S1" not in result.output
    assert "Phase ED" in result.output and "Phase ES" in result.output


def test_cli_errors_without_predictions_explains(env: tuple[Path, Path]) -> None:
    data_dir, glovita_dir = env
    make_run(glovita_dir / "experiments", RUN_NAME, str(data_dir / "crops" / "mitral"), [0.9], done=True)
    result = CliRunner().invoke(valve.app, ["errors", "mitral"])
    assert result.exit_code == 1
    assert "valve.py test mitral" in " ".join(result.output.split())


def test_gallery_rows_misclassified_with_references() -> None:
    rows = [
        {"case_id": "A", "label": 0, "pred": 0, "p_open": 0.05},
        {"case_id": "B", "label": 0, "pred": 0, "p_open": 0.3},
        {"case_id": "C", "label": 0, "pred": 1, "p_open": 0.6},
        {"case_id": "D", "label": 1, "pred": 1, "p_open": 0.97},
    ]
    chosen = valve.gallery_rows(rows, show_all=False, reference=True)
    assert [(kind, row["case_id"]) for kind, row in chosen] == [
        ("reference", "A"),
        ("misclassified", "C"),
        ("reference", "D"),
    ]
    assert len(valve.gallery_rows(rows, show_all=True, reference=True)) == 4


def test_crop_mid_slices_orientation() -> None:
    import numpy as np
    import valve_plots

    crop = np.zeros((1, 4, 6, 8))
    en_face, long_a, long_b = valve_plots.crop_mid_slices(crop)
    assert en_face.shape == (6, 4)
    assert long_a.shape == (8, 4)
    assert long_b.shape == (8, 6)


def test_cli_plots_writes_all_figures(env: tuple[Path, Path]) -> None:
    import blosc2
    import numpy as np
    from PIL import Image

    data_dir, glovita_dir = env
    fold = make_run(glovita_dir / "experiments", RUN_NAME, str(data_dir / "crops" / "mitral"), [0.6, 0.9], done=True)
    history = {
        "train": [{"epoch": 0, "train_loss": 0.7}, {"epoch": 1, "train_loss": 0.4}],
        "val": [
            {"epoch": 0, "val_loss": 0.8, "val_AUROC": 0.6, "val_Balanced_Accuracy": 0.5, "val_F1": 0.4},
            {"epoch": 1, "val_loss": 0.5, "val_AUROC": 0.9, "val_Balanced_Accuracy": 0.8, "val_F1": 0.8},
        ],
    }
    (fold / "metrics.json").write_text(json.dumps(history))
    write_predictions(fold / "test_predictions.csv", [("S1", 0, 0, 0.1), ("S2", 0, 1, 0.7), ("S3", 1, 1, 0.9)])
    planes = data_dir / "valve_planes"
    planes.mkdir()
    for view in ("en_face", "long_axis_a", "long_axis_b"):
        Image.fromarray(np.full((20, 20), 128, dtype=np.uint8)).save(planes / f"S2_mitral_{view}.png")
    (data_dir / "crops" / "mitral" / "images").mkdir(parents=True)
    blosc2.asarray(np.zeros((1, 8, 8, 8), dtype=np.float32), urlpath=str(data_dir / "crops/mitral/images/S2.b2nd"))

    result = CliRunner().invoke(valve.app, ["plots", "mitral"])
    assert result.exit_code == 0, result.output
    for name in ("mitral_training_curves.png", "mitral_confusion_matrix.png", "mitral_misclassified_scans.png"):
        assert (data_dir.parent / "results" / "runs" / "mitral" / fold.parent.name / "plots" / name).stat().st_size > 0


def test_cli_plots_writes_one_curve_per_fold(env: tuple[Path, Path]) -> None:
    data_dir, glovita_dir = env
    crops = str(data_dir / "crops" / "aortic")
    for fold in ("0", "1"):
        make_run(glovita_dir / "experiments", RUN_NAME, crops, [0.6, 0.9], True, fold, cv_folds=2)
    result = CliRunner().invoke(valve.app, ["plots", "aortic"])
    assert result.exit_code == 0, result.output
    plots = data_dir.parent / "results" / "runs" / "aortic" / RUN_NAME / "plots"
    assert sorted(path.name for path in plots.glob("*.png")) == [
        "aortic_training_curves_fold0.png",
        "aortic_training_curves_fold1.png",
    ]


def test_read_manual_labels_skips_unclear_and_empty(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    path.write_text("patient_id,aortic,mitral,updated\nS1,open,closed,\nS2,unclear,open,\nS3,,,\n")
    assert valve.read_manual_labels(path, "mitral") == {"S1": 0, "S2": 1}
    assert valve.read_manual_labels(path, "aortic") == {"S1": 1}


def test_write_review_dataset_puts_every_labelled_crop_in_test(tmp_path: Path) -> None:
    crops = tmp_path / "crops" / "mitral"
    (crops / "images").mkdir(parents=True)
    (crops / "dataset.json").write_text('{"num_classes": 2, "subtask": "multiclass"}')
    for scan in ("S1", "S2"):
        (crops / "images" / f"{scan}.b2nd").write_bytes(b"")
    review_dir = tmp_path / "review" / "mitral"
    try:
        scans = valve.write_review_dataset(review_dir, crops, {"S1": 0, "S2": 1, "S9": 1})
    except OSError:
        pytest.skip("symlinks not permitted")
    assert scans == ["S1", "S2"]
    assert json.loads((review_dir / "splits.json").read_text())["test"] == ["S1", "S2"]
    assert json.loads((review_dir / "labels.json").read_text()) == {"S1": 0, "S2": 1}
    assert (review_dir / "images" / "S1.b2nd").exists()


def test_find_disagreements_most_confident_first() -> None:
    rows = [
        {"case_id": "A", "label": 0, "pred": 0, "p_open": 0.1},
        {"case_id": "B", "label": 0, "pred": 1, "p_open": 0.6},
        {"case_id": "C", "label": 1, "pred": 0, "p_open": 0.05},
    ]
    assert [row["case_id"] for row in valve.find_disagreements(rows)] == ["C", "B"]


def test_input_folder_prefers_option_then_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    option_dir, env_dir = tmp_path / "option", tmp_path / "env"
    option_dir.mkdir()
    env_dir.mkdir()
    monkeypatch.setenv("IMAGE_FOLDER", str(env_dir))
    assert valve.input_folder(str(option_dir), "IMAGE_FOLDER", "--images") == option_dir
    assert valve.input_folder(None, "IMAGE_FOLDER", "--images") == env_dir


def test_cli_classify_without_input_says_so(env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(valve, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.delenv("IMAGE_FOLDER", raising=False)
    result = CliRunner().invoke(valve.app, ["classify", "aortic"])
    assert result.exit_code == 1
    assert "No input: pass --images or set IMAGE_FOLDER" in result.output


def test_cli_classify_env_prefix_reads_prefixed_variables(
    env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(valve, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("IMAGE_FOLDER", str(env[0]))
    monkeypatch.delenv("CFA_IMAGE_FOLDER", raising=False)
    result = CliRunner().invoke(valve.app, ["classify", "aortic", "--env-prefix", "cfa"])
    assert result.exit_code == 1
    assert "No input: pass --images or set CFA_IMAGE_FOLDER" in result.output


def test_classification_rows_has_a_column_per_valve_and_marks_failures() -> None:
    scans = {"A": "a.nii.gz", "B": "b.nii.gz"}
    predictions = {
        "aortic": [{"case_id": "A", "label": 0, "pred": 1, "p_open": 0.91}],
        "mitral": [
            {"case_id": "A", "label": 0, "pred": 0, "p_open": 0.02},
            {"case_id": "B", "label": 0, "pred": 1, "p_open": 0.7},
        ],
    }
    rows = valve.classification_rows(scans, predictions)
    assert rows == [
        {"scan_id": "A", "aortic": "open", "aortic_p_open": "0.9100", "mitral": "closed", "mitral_p_open": "0.0200",
         "image": "a.nii.gz"},
        {"scan_id": "B", "aortic": "failed", "aortic_p_open": "", "mitral": "open", "mitral_p_open": "0.7000",
         "image": "b.nii.gz"},
    ]  # fmt: skip


def test_classification_rows_adds_the_segmentation_when_given() -> None:
    predictions = {"aortic": [{"case_id": "A", "label": 0, "pred": 0, "p_open": 0.1}]}
    rows = valve.classification_rows({"A": "a.nii.gz"}, predictions, {"A": "a/seg.nii.gz"})
    assert rows[0]["segmentation"] == "a/seg.nii.gz"


def write_done(run_dir: Path, patient_id: str, image: Path | None, segmentation: Path | None) -> None:
    """Write a pipeline ``done.json`` recording the image and segmentation of a patient."""
    folder = run_dir / patient_id
    folder.mkdir(parents=True)
    recorded = {"image": str(image) if image else None, "segmentation": str(segmentation) if segmentation else None}
    (folder / "done.json").write_text(json.dumps(recorded))


def test_pipeline_scans_takes_the_inputs_recorded_by_the_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    files = {}
    for name in ("S1", "S1b", "S2", "S4"):
        files[name] = tmp_path / "nifti" / f"CGPS-1_{name}.nii.gz"
        files[name].parent.mkdir(exist_ok=True)
        files[name].write_text("")
    segmentation = tmp_path / "seg.nii.gz"
    segmentation.write_text("")
    run_dir = tmp_path / "output" / "CGPS1_0mm"
    write_done(run_dir, "00001", files["S1"], segmentation)
    write_done(run_dir, "00002", files["S1b"], segmentation)
    write_done(run_dir, "00004", files["S4"], None)
    write_done(run_dir, "00005", files["S2"], segmentation)
    (tmp_path / "df").mkdir()
    rows = [
        "CGPS1,CGPS10,CGPS1_scan,CGPS10_scan,CGPS1_status,CGPS10_status",
        "00001,0001,CGPS-1_S1,x,done,done",
        "00001,0009,CGPS-1_S1,y,done,done",
        "00002,0002,CGPS-1_S2,x,done,done",
        "00003,0003,CGPS-1_S3,x,done,done",
        "00004,0004,CGPS-1_S4,x,done,done",
        "00005,0005,CGPS-1_S2,x,done,failed",
    ]
    (tmp_path / "df" / "CGPS1_CGPS10_links.csv").write_text("\n".join(rows) + "\n")

    scans, segmentations, skipped, _, found_run_dir = valve.pipeline_scans("CGPS1")

    assert found_run_dir == run_dir
    assert scans == {"00001": str(files["S1"])}
    assert segmentations == {"00001": str(segmentation)}
    assert set(skipped) == {"00002", "00003", "00004", "00005"}
    assert "the link is CGPS-1_S2" in skipped["00002"]
    assert "no done.json" in skipped["00003"]
    assert "no image or segmentation" in skipped["00004"]
    assert "CGPS10_status failed" in skipped["00005"]


def test_pipeline_scans_needs_the_dataset_column(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    (tmp_path / "df").mkdir()
    (tmp_path / "df" / "CGPS1_CGPS10_links.csv").write_text("CGPS1,CGPS10\n00001,0001\n")
    with pytest.raises(valve.typer.Exit):
        valve.pipeline_scans("CGPS2")


def test_print_classification_counts_shows_both_valves_together(capsys: pytest.CaptureFixture[str]) -> None:
    rows = [
        {"scan_id": "A", "aortic": "open", "mitral": "closed"},
        {"scan_id": "B", "aortic": "closed", "mitral": "open"},
        {"scan_id": "C", "aortic": "closed", "mitral": "open"},
    ]
    valve.print_classification_counts(rows, ["aortic", "mitral"], "run1")
    output = capsys.readouterr().out
    assert "2 (66.7%)" in output
    assert "aortic and mitral together" in output


def test_infer_command_always_passes_the_batch_size(tmp_path: Path) -> None:
    paths = valve.Paths(data_dir=tmp_path, glovita_dir=tmp_path / "glovita", planes_dir=tmp_path)
    command = valve.infer_command(paths, tmp_path / "run", tmp_path / "p.pt", tmp_path / "crops", 8)
    assert command[command.index("--dataloading.eval_batch_size") + 1] == "8"
    assert "--dataloading.num_workers" not in command
    assert command[-2:] == ["--data.data_root_dir", str(tmp_path / "crops")]
    with_workers = valve.infer_command(paths, tmp_path / "run", tmp_path / "p.pt", tmp_path / "crops", 4, 2)
    assert with_workers[with_workers.index("--dataloading.num_workers") + 1] == "2"


def test_progress_line_round_trip_and_other_output_ignored() -> None:
    from infer_glovita import parse_progress_line, progress_line

    assert parse_progress_line(progress_line(1, 5, 20) + "\n") == (1, 5, 20)
    assert parse_progress_line("  Loading /run/0/checkpoints/best.pt\n") is None
    assert parse_progress_line("@progress a b c") is None


def test_progress_loader_reports_each_pass_and_passes_attributes_on(capsys: pytest.CaptureFixture[str]) -> None:
    from infer_glovita import ProgressLoader

    class Loader(list):
        dataset = "the dataset"

    loader = ProgressLoader(Loader(["b1", "b2"]))
    assert loader.dataset == "the dataset"
    assert list(loader) == ["b1", "b2"]
    assert list(loader) == ["b1", "b2"]
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "@progress 0 0 2", "@progress 0 1 2", "@progress 0 2 2",
        "@progress 1 0 2", "@progress 1 1 2", "@progress 1 2 2",
    ]  # fmt: skip


def test_run_result_prefers_the_results_folder_over_the_run_folder(env: tuple[Path, Path]) -> None:
    _, glovita_dir = env
    make_run(glovita_dir / "experiments", RUN_NAME, "/data/crops/mitral", [0.7], done=True)
    paths = valve.load_paths()
    experiment = valve.select_experiment(paths, "mitral", None)
    new = paths.results_dir / "runs" / "mitral" / RUN_NAME / "test_metrics.json"
    assert valve.run_result(paths.results_dir, experiment, "test_metrics.json") == new
    (experiment.path / "test_metrics.json").write_text('{"F1": 0.5}')
    assert valve.run_result(paths.results_dir, experiment, "test_metrics.json") == experiment.path / "test_metrics.json"
    new.parent.mkdir(parents=True)
    new.write_text('{"F1": 0.9}')
    assert valve.run_result(paths.results_dir, experiment, "test_metrics.json") == new
    assert valve.summarize_experiment(experiment, paths.results_dir)["test"] == {"F1": 0.9}
    assert paths.classify_results("CFA") == paths.results_dir / "classify" / "CFA"


def test_build_train_args_regularisation_options(config: dict) -> None:
    overrides = {
        "label_smoothing": 0.1,
        "drop_path": 0.3,
        "undecay_norm": True,
        "layer_decay": 0.75,
        "freeze_blocks": 6,
        "weight_decay": 0.02,
    }
    args = valve.build_train_args(config, valve.train_settings(config, False, overrides), Path("crops/mitral"))
    assert args[args.index("--layer_decay") + 1] == "0.75"
    assert args[args.index("--freeze_blocks") + 1] == "6"
    assert args[args.index("--task.label_smoothing") + 1] == "0.1"
    assert args[args.index("--optimizer.weight_decay") + 1] == "0.02"
    assert "--optimizer.undecay_norm" in args
    assert args[args.index("--model.encoder.drop_path_rate") + 1] == "0.3"
    assert args.index("--task.label_smoothing") < args.index("data:generic3d_dataset_config")
    assert args.index("model.encoder:nnfoundation_encoder_config") < args.index("--model.encoder.drop_path_rate")
    assert args.index("--model.encoder.drop_path_rate") < args.index("model.head:classification_head_config")


def test_build_train_args_defaults_leave_regularisation_options_out(config: dict) -> None:
    args = valve.build_train_args(config, valve.train_settings(config, False, {}), Path("crops/mitral"))
    for option in ("--layer_decay", "--freeze_blocks", "--task.label_smoothing", "--model.encoder.drop_path_rate"):
        assert option not in args
    assert "--optimizer.undecay_norm" not in args


def test_cli_train_refuses_vit_options_with_the_cnn(env: tuple[Path, Path]) -> None:
    result = CliRunner().invoke(
        valve.app, ["train", "mitral", "--encoder", "cnn", "--layer-decay", "0.75", "--dry-run"]
    )
    assert result.exit_code == 1
    assert "layer_decay" in result.output


def test_regularisation_summary_lists_only_what_is_on() -> None:
    resolved = {
        "optimizer": {"weight_decay": 0.05, "undecay_norm": True},
        "task": {"label_smoothing": 0.0},
        "model": {"head": {"dropout": 0.1}, "encoder": {"drop_path_rate": None}},
        "add_log": {"note": "x", "layer_decay": 0.75},
    }
    assert valve.regularisation_summary(resolved) == "wd 0.05, undecay norm, head dropout 0.1, layer decay 0.75"


def test_split_wrapper_options_removes_all_wrapper_options() -> None:
    from train_glovita import split_wrapper_options

    options, rest = split_wrapper_options(
        ["--mirror_axes", "0", "1", "--layer_decay", "0.75", "--freeze_blocks", "4", "--task.metrics", "f1"]
    )
    assert (options.mirror_axes, options.layer_decay, options.freeze_blocks) == ([0, 1], 0.75, 4)
    assert rest == ["--task.metrics", "f1"]
    options, rest = split_wrapper_options(["data:x"])
    assert (options.layer_decay, options.freeze_blocks, rest) == (None, 0, ["data:x"])


@pytest.mark.parametrize(
    ("name", "depth"),
    [
        ("encoder.model.down_projection.proj.weight", 0),
        ("encoder.model.eva.pos_embed", 0),
        ("encoder.model.eva.blocks.0.attn.qkv.weight", 1),
        ("encoder.model.eva.blocks.11.mlp.fc2.weight", 12),
        ("encoder.model.eva.norm.weight", 13),
        ("cls_head.fc.fc.weight", 13),
    ],
)
def test_parameter_depth_of_primus_names(name: str, depth: int) -> None:
    from train_glovita import parameter_depth

    assert parameter_depth(name, n_blocks=12) == depth


def tiny_primus_model():
    """Return a stand-in for GloViTa's ComposedModel with a 4-block PRIMUS encoder."""
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class Eva(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pos_embed = nn.Parameter(torch.zeros(1, 3, 2))
            self.blocks = nn.ModuleList(nn.Linear(2, 2) for _ in range(4))
            self.norm = nn.LayerNorm(2)

    class Primus(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down_projection = nn.Linear(2, 2)
            self.eva = Eva()

    class Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = Primus()

    class Composed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = Encoder()
            self.model = self.encoder.model
            self.cls_head = nn.Linear(2, 2)

    return Composed()


def test_parameter_groups_layer_decay_freeze_and_undecay() -> None:
    from train_glovita import parameter_groups

    model = tiny_primus_model()
    groups = parameter_groups(model, lr=1.0, weight_decay=0.1, layer_decay=0.5, freeze_blocks=2, undecay=True)
    assert not model.encoder.model.down_projection.weight.requires_grad
    assert not model.encoder.model.eva.pos_embed.requires_grad
    assert not model.encoder.model.eva.blocks[1].weight.requires_grad
    assert model.encoder.model.eva.blocks[2].weight.requires_grad

    def group_of(param):
        return next(group for group in groups if any(p is param for p in group["params"]))

    head = group_of(model.cls_head.weight)
    assert (head["lr"], head["weight_decay"]) == (1.0, 0.1)
    assert group_of(model.cls_head.bias)["weight_decay"] == 0.0
    assert group_of(model.encoder.model.eva.norm.weight)["lr"] == 1.0
    assert group_of(model.encoder.model.eva.blocks[3].weight)["lr"] == 0.5
    assert group_of(model.encoder.model.eva.blocks[2].weight)["lr"] == 0.25
    n_grouped = sum(len(group["params"]) for group in groups)
    assert n_grouped == sum(param.requires_grad for param in model.parameters())


def test_parameter_groups_undecay_only_keeps_one_learning_rate() -> None:
    from train_glovita import parameter_groups

    model = tiny_primus_model()
    groups = parameter_groups(model, lr=0.1, weight_decay=0.05, layer_decay=None, freeze_blocks=0, undecay=True)
    assert {group["lr"] for group in groups} == {0.1}
    assert {group["weight_decay"] for group in groups} == {0.0, 0.05}
    assert all(param.requires_grad for param in model.parameters())


def test_parameter_groups_refuses_freezing_every_block() -> None:
    from train_glovita import parameter_groups

    with pytest.raises(ValueError, match="below the number"):
        parameter_groups(
            tiny_primus_model(), lr=1.0, weight_decay=0.0, layer_decay=None, freeze_blocks=4, undecay=False
        )


def test_layer_decay_on_a_cnn_raises() -> None:
    torch = pytest.importorskip("torch")
    from train_glovita import parameter_groups

    with pytest.raises(ValueError, match="ViT"):
        parameter_groups(
            torch.nn.Linear(2, 2), lr=1.0, weight_decay=0.0, layer_decay=0.75, freeze_blocks=0, undecay=False
        )


@pytest.mark.parametrize(
    ("phase", "expected"),
    [("ED", "ED"), ("CFA_75", "CFA ES"), ("CFA_05", "CFA ED+10"), ("CFA_85", "CFA ED-10"), ("CFA_70", "CFA ES-5")],
)
def test_phase_group_names_cfa_phases_by_offset(phase: str, expected: str) -> None:
    assert valve.phase_group(phase, "P1", {"P1": (95.0, 75.0)}) == expected


def test_phase_group_keeps_the_phase_without_a_curve() -> None:
    assert valve.phase_group("CFA_35", "P9", {}) == "CFA_35"


def test_phase_group_order() -> None:
    groups = ["CFA ES+5", "CFA ED-10", "ES", "CFA ES-5", "CFA ED", "ED", "CFA ED+5"]
    assert sorted(groups, key=valve.phase_group_order) == [
        "ED", "ES", "CFA ED-10", "CFA ED", "CFA ED+5", "CFA ES-5", "CFA ES+5"
    ]  # fmt: skip


def test_summarize_by_group_worked_example() -> None:
    fold_rows = {
        "0": [
            {"case_id": "S1", "label": 0, "pred": 0, "p_open": 0.1},
            {"case_id": "S2", "label": 1, "pred": 0, "p_open": 0.2},
        ],
        "1": [{"case_id": "S3", "label": 1, "pred": 1, "p_open": 0.8}],
    }
    key = {
        "S1": {"patient_id": "P1", "phase": "ED"},
        "S2": {"patient_id": "C1", "phase": "CFA_05"},
        "S3": {"patient_id": "C1", "phase": "CFA_00"},
    }
    rows = valve.out_of_fold_rows(fold_rows, key, {"C1": (0.0, 35.0)})
    summaries = {summary["group"]: summary for summary in valve.summarize_by_group(rows)}
    assert list(summaries) == ["ED", "CFA ED", "CFA ED+5", "all"]
    assert summaries["CFA ED+5"]["errors"] == 1
    assert summaries["CFA ED+5"]["mean_loss"] == pytest.approx(-math.log(0.2))
    total = -math.log(0.9) - math.log(0.2) - math.log(0.8)
    assert summaries["CFA ED+5"]["loss_share"] == pytest.approx(-math.log(0.2) / total)
    assert summaries["all"]["balanced_accuracy"] == pytest.approx(0.75)
    assert summaries["all"]["n"] == 3


def test_read_cardiac_cycle_skips_missing_phases(tmp_path: Path) -> None:
    path = tmp_path / "patient_curves.csv"
    path.write_text("patient_id,ed_phase_pct,es_phase_pct\nA,95,35\nB,,\n")
    assert valve.read_cardiac_cycle(path) == {"A": (95.0, 35.0)}
    assert valve.read_cardiac_cycle(tmp_path / "missing.csv") == {}


def test_infer_command_for_one_fold(tmp_path: Path) -> None:
    paths = valve.Paths(data_dir=tmp_path, glovita_dir=tmp_path, planes_dir=tmp_path)
    command = valve.infer_command(paths, tmp_path / "run", tmp_path / "p.pt", tmp_path / "data", 4, fold="2")
    assert command[command.index("--fold") + 1] == "2"
    assert command.index("--fold") < command.index("data:generic3d_dataset_config")


def test_cli_oof_refuses_a_run_without_folds(env: tuple[Path, Path]) -> None:
    data_dir, glovita_dir = env
    make_run(glovita_dir / "experiments", RUN_NAME, str(data_dir / "crops" / "mitral"), [0.9], done=True)
    result = CliRunner().invoke(valve.app, ["oof", "mitral"])
    assert result.exit_code == 1
    assert "no cross-validation folds" in " ".join(result.output.split())


def test_cli_oof_summarises_existing_fold_predictions(env: tuple[Path, Path]) -> None:
    data_dir, glovita_dir = env
    experiments = glovita_dir / "experiments"
    for fold in ("0", "1"):
        make_run(experiments, RUN_NAME, str(data_dir / "crops" / "mitral"), [0.9], done=True, fold=fold, cv_folds=2)
    crops = data_dir / "crops" / "mitral"
    crops.mkdir(parents=True)
    (crops / "labels.json").write_text(json.dumps({"S1": 0, "S2": 1, "S3": 1}))
    (crops / "splits.json").write_text(json.dumps([{"val": ["S1", "S2"]}, {"val": ["S3"]}]))
    out_dir = Path(os.environ["VALVE_RESULTS_DIR"]) / "runs" / "mitral" / RUN_NAME / "oof"
    out_dir.mkdir(parents=True)
    write_predictions(out_dir / "fold0_predictions.csv", [("S1", 0, 0, 0.1), ("S2", 1, 0, 0.2)])
    write_predictions(out_dir / "fold1_predictions.csv", [("S3", 1, 1, 0.8)])
    with open(data_dir / "blinded_key.csv", "w", newline="") as file:
        csv.writer(file).writerows([("scan_id", "patient_id", "phase"), ("S1", "P1", "ED"), ("S2", "P1", "ES")])

    result = CliRunner().invoke(valve.app, ["oof", "mitral", "--curves", str(data_dir / "none.csv")])
    assert result.exit_code == 0, result.output
    assert (out_dir / "oof_by_phase.csv").exists()
    with open(out_dir / "oof_predictions.csv", newline="") as file:
        first = next(csv.DictReader(file))
    assert first["case_id"] == "S2" and first["fold"] == "0"
    assert "all" in result.output
