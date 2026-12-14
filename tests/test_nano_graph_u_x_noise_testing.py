"""Frozen-winner cross-mode testing and summaries for the X-noise experiment."""

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from tabicl.nano_graph_u import x_noise_banks as banks
from tabicl.nano_graph_u import x_noise_testing as testing
from tabicl.nano_graph_u import x_noise_tuning as tuning
from tabicl.nano_graph_u.pool_experiment import METRIC_NAMES
from tabicl.nano_graph_u.train import BATCH_ORDER_SCHEME, PAPER_MODEL_CONFIG, _sha256_file
from tabicl.nano_graph_u.tune import LEARNING_RATES
from test_nano_graph_u_x_noise_banks import _write_bank


def _selection(root, selected_ids):
    """Retain real checkpoint contracts without training candidates or allocating tables."""
    root, source = banks._initialize(root)
    specs = [tuning.winner_spec(root, task) for task in range(1, 91)]
    selected_ids = set(selected_ids)
    required = set()
    for spec in specs:
        if spec["task_id"] in selected_ids:
            required.add(spec["train_dump"])
            required.update(bank["dump"] for bank in testing.test_banks(spec))
    metadata = {bank["dump"]: _write_bank(bank) for bank in source if bank["dump"] in required}
    records = []
    for spec in specs:
        rate = LEARNING_RATES[(spec["task_id"] - 1) % len(LEARNING_RATES)]
        path = Path(spec["checkpoint"])
        if spec["task_id"] in selected_ids:
            data = metadata[spec["train_dump"]]
            config = {"seed": spec["model_seed"], "batch_size": 32, "learning_rate": rate,
                      "optimizer": "schedulefree.AdamWScheduleFree", "weight_decay": 0.0,
                      "gradient_clip_norm": 1.0, "loss": "query_cross_entropy", "precision": "float32",
                      "dump_path": spec["train_dump"], "dump_sha256": _sha256_file(Path(spec["train_dump"])),
                      "shuffle_batches": True, "batch_order_scheme": BATCH_ORDER_SCHEME}
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"format": "nano_graph_u_v1", "step": 2500,
                        "model_config": PAPER_MODEL_CONFIG, "model": {"fixture": torch.tensor(0)},
                        "prior_config": data["prior_config"], "dump_metadata": data,
                        "train_config": config}, path)
        winner = {**spec, "learning_rate": rate, "validation_roc_auc": 0.9,
                  "source_checkpoint": str(root / "removed candidates" / str(spec["task_id"]) / "latest.pt"),
                  "checkpoint_sha256": _sha256_file(path) if path.exists() else "1" * 64,
                  "train_dump_sha256": _sha256_file(Path(spec["train_dump"])) if path.exists() else "2" * 64,
                  "validation_dump_sha256": "3" * 64}
        records.append(winner)
        if path.exists():
            (path.parent / "winner.json").write_text(json.dumps(winner), encoding="utf-8")
    manifest = {"format": "nano_graph_u_x_noise_winners_v1",
                "recipe": tuning._training_recipe(tuning.read_manifest(root)),
                "trial_count": 900, "winner_count": 90, "winners": records}
    directory = root / "winners"
    directory.mkdir(exist_ok=True)
    (directory / "winners.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


@pytest.fixture
def experiment(tmp_path):
    root = _selection(tmp_path / "frozen experiment", [31])
    return root, testing.evaluation_spec(root, 31)


@pytest.fixture
def scoring(monkeypatch):
    h5py = pytest.importorskip("h5py")
    calls = []

    def forbidden(*args, **kwargs):
        raise AssertionError("Testing must not train, generate data or select models")

    def evaluate(checkpoint, dump, **options):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config, prior = payload["train_config"], payload["prior_config"]
        with h5py.File(dump, "r") as stream:
            data = json.loads(stream.attrs["metadata_json"])
        own = str(Path(dump).resolve()) == config["dump_path"]
        assert options == {"batch_size": 32, "device": "cpu", "allow_training_dump": own}
        assert data["prior_config"].get("graph_u_x_noise_std_fraction", 0) == prior.get("graph_u_x_noise_std_fraction", 0)
        repetition = config["seed"] - 41
        assert data["seed"] == (1000 if own else 2000) + repetition
        assert data["steps"] == (2500 if own else 100)
        if own:
            assert data["prior_config"] == prior
        test_prior = data["prior_config"]
        profile = ("uniform", "gaussian", "mixed").index(test_prior["graph_u_pool_sampling"])
        score = (0.7 + 0.001 * repetition + 0.01 * profile
                 + 0.02 * (test_prior["graph_u_mode"] == "covariate") + 0.03 * own)
        count = data["steps"] * 32
        calls.append((str(checkpoint), str(dump), own))
        return {"format": "nano_graph_u_evaluation_v1", "checkpoint": str(Path(checkpoint).resolve()),
                "checkpoint_sha256": _sha256_file(Path(checkpoint)), "checkpoint_step": 2500,
                "dump": str(Path(dump).resolve()), "dump_sha256": _sha256_file(Path(dump)),
                "dump_metadata": data, "task_count": count, "query_row_count": count * 75,
                "metrics": {name: score for name in METRIC_NAMES},
                "metric_task_counts": {name: count for name in METRIC_NAMES}}

    monkeypatch.setattr(testing, "evaluate_checkpoint", evaluate)
    monkeypatch.setattr(tuning, "train_model", forbidden)
    monkeypatch.setattr(tuning, "select_winners", forbidden)
    monkeypatch.setattr(banks, "generate_dump", forbidden)
    return calls


def test_all_90_tasks_cover_two_graph_modes_and_seven_profiles_at_own_noise(tmp_path):
    root = tmp_path / "preview"
    specs = [testing.evaluation_spec(root, task) for task in range(1, 91)]
    assert testing.WINNER_COUNT == 90
    assert len({spec["result_path"] for spec in specs}) == 90
    for index, spec in enumerate(specs):
        selected = testing.test_banks(spec)
        assert len(selected) == 14 and len({bank["dump"] for bank in selected}) == 14
        assert {(bank["mode"], bank["profile"]) for bank in selected} == {
            (mode, profile) for mode in banks.MODES for profile in banks.TEST_PROFILES}
        assert all(bank["noise"] == spec["noise"] and bank["repetition"] == spec["repetition"]
                   and bank["split"] == "test" and bank["seed"] == 2000 + spec["repetition"]
                   for bank in selected)
        assert spec["noise"] == banks.NOISE_LEVELS[index // 30]
        assert Path(spec["results_directory"]) == root.resolve() / "results" / tuning._suffix(spec)
    assert not root.exists()


@pytest.mark.parametrize("task_id", [0, -1, True, "1", 91])
def test_invalid_tasks_create_no_outputs(tmp_path, task_id):
    with pytest.raises(ValueError):
        testing.evaluation_spec(tmp_path / "bad", task_id)
    assert not (tmp_path / "bad").exists()


def test_one_winner_scores_14_tests_and_only_its_own_training_bank(experiment, scoring):
    root, spec = experiment
    before = (root / "experiment.json").read_bytes(), (root / "winners/winners.json").read_bytes()
    result = testing.evaluate_winner(root, 31, device="cpu")
    assert result["format"] == "nano_graph_u_x_noise_test_v1"
    assert len(result["test_rows"]) == 14
    assert {row["test_condition"] for row in result["test_rows"]} == set(banks.TEST_PROFILES)
    assert all(row["task_count"] == 3200 and row["noise"] == 0.5 for row in result["test_rows"])
    assert result["training_row"]["task_count"] == 80000
    assert result["training_row"]["scored_rows"] == "query"
    assert sum(own for _, _, own in scoring) == 1 and len(scoring) == 15
    assert next(dump for _, dump, own in scoring if own) == spec["train_dump"]
    assert not Path(spec["validation_dump"]).exists()
    assert testing.evaluate_winner(root, 31, device="cpu") == result
    assert len(scoring) == 15
    assert ((root / "experiment.json").read_bytes(), (root / "winners/winners.json").read_bytes()) == before


def test_interrupted_testing_reuses_only_completed_bank_reports(experiment, scoring, monkeypatch):
    root, _ = experiment
    original = testing.evaluate_checkpoint
    attempted = 0

    def interrupt(*args, **kwargs):
        nonlocal attempted
        attempted += 1
        if attempted == 4:
            raise RuntimeError("temporary interruption")
        return original(*args, **kwargs)

    monkeypatch.setattr(testing, "evaluate_checkpoint", interrupt)
    with pytest.raises(RuntimeError, match="temporary interruption"):
        testing.evaluate_winner(root, 31, device="cpu")
    assert len(scoring) == 3
    monkeypatch.setattr(testing, "evaluate_checkpoint", original)
    testing.evaluate_winner(root, 31, device="cpu")
    assert len(scoring) == 15 and len({dump for _, dump, _ in scoring}) == 15


@pytest.mark.parametrize("problem", ["partial_test", "wrong_noise", "missing_training", "checkpoint", "sidecar"])
def test_invalid_frozen_inputs_fail_before_prediction(experiment, scoring, problem):
    h5py = pytest.importorskip("h5py")
    root, spec = experiment
    if problem == "missing_training":
        Path(spec["train_dump"]).unlink()
    elif problem == "checkpoint":
        with Path(spec["checkpoint"]).open("ab") as stream:
            stream.write(b"changed")
    elif problem == "sidecar":
        path = Path(spec["checkpoint"]).parent / "winner.json"
        record = json.loads(path.read_text())
        record["condition"] = "mixed"
        path.write_text(json.dumps(record))
    else:
        path = Path(testing.test_banks(spec)[0]["dump"])
        with h5py.File(path, "r+") as stream:
            if problem == "partial_test":
                stream.attrs["committed_steps"] = 99
            else:
                metadata = json.loads(stream.attrs["metadata_json"])
                metadata["prior_config"]["graph_u_x_noise_std_fraction"] = 2
                stream.attrs["metadata_json"] = json.dumps(metadata)
    with pytest.raises((ValueError, FileNotFoundError, OSError)):
        testing.evaluate_winner(root, 31, device="cpu")
    assert not scoring


@pytest.mark.parametrize("problem", ["metric_count", "different_bank", "different_winner"])
def test_cached_bank_reports_cannot_be_silently_reused(experiment, scoring, problem):
    root, spec = experiment
    testing.evaluate_winner(root, 31, device="cpu")
    path = Path(spec["results_directory"]) / "test_confounding_uniform.json"
    saved = json.loads(path.read_text())
    if problem == "metric_count":
        saved["evaluation_report"]["metric_task_counts"]["roc_auc"] = 3199
    elif problem == "different_bank":
        saved["evaluation_report"]["dump"] = spec["train_dump"]
    else:
        saved["winner"]["noise"] = 2
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        testing.evaluate_winner(root, 31, device="cpu")
    assert len(scoring) == 15


def test_summary_requires_all_90_completed_winners(experiment, scoring):
    root, _ = experiment
    testing.evaluate_winner(root, 31, device="cpu")
    with pytest.raises(FileNotFoundError, match="89"):
        testing.summarize_results(root)
    assert not (root / "results/summary.csv").exists()


def test_full_90_winner_summary_uses_sample_sd_and_existing_frozen_results(tmp_path, scoring, monkeypatch):
    root = _selection(tmp_path / "full experiment", range(1, 91))
    frozen = (root / "experiment.json").read_bytes(), (root / "winners/winners.json").read_bytes()
    for task in range(1, 91):
        testing.evaluate_winner(root, task, device="cpu")
    assert len(scoring) == 1350 and sum(own for _, _, own in scoring) == 90

    def no_inference(*args, **kwargs):
        raise AssertionError("Summary must only read completed evaluations")

    monkeypatch.setattr(testing, "evaluate_checkpoint", no_inference)
    result = testing.summarize_results(root)
    assert len(result["cells"]) == 252 and len(result["training_cells"]) == 18
    raw = pd.read_csv(root / "results/per_repetition.csv")
    summary = pd.read_csv(root / "results/summary.csv")
    assert len(raw) == 1260 and len(summary) == 252 and raw["task_count"].eq(3200).all()
    keys = ["noise", "training_graph_u_mode", "training_condition", "test_graph_u_mode", "test_condition"]
    expected = raw.groupby(keys)[list(METRIC_NAMES)].agg(["mean", "std"])
    expected.columns = [f"{name}_{stat}" for name, stat in expected.columns]
    pd.testing.assert_frame_equal(summary.set_index(keys).sort_index()[expected.columns], expected,
                                  check_exact=False, atol=1e-12, rtol=0)
    own = pd.read_csv(root / "results/training_per_repetition.csv")
    assert len(own) == 90 and own["task_count"].eq(80000).all()
    assert len(pd.read_csv(root / "results/training_summary.csv")) == 18
    assert len(pd.read_csv(root / "results/winners.csv")) == 90
    assert testing.summarize_results(root) == result
    assert ((root / "experiment.json").read_bytes(), (root / "winners/winners.json").read_bytes()) == frozen


def test_read_only_plan_needs_no_models_or_banks(tmp_path, capsys):
    root = tmp_path / "plan"
    testing.print_plan(root, task_id=90)
    output = capsys.readouterr().out
    assert "test_banks=14" in output and "80000" in output and "--task-id 90" in output
    assert not root.exists()
