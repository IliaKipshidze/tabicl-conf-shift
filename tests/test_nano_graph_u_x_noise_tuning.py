"""Matching-validation tuning and winner retention for the X-noise banks."""

import json
from pathlib import Path

import pytest
import torch

from tabicl.nano_graph_u import x_noise_banks as banks
from tabicl.nano_graph_u import x_noise_tuning as tuning
from tabicl.nano_graph_u.pool_experiment import METRIC_NAMES
from tabicl.nano_graph_u.train import BATCH_ORDER_SCHEME, PAPER_MODEL_CONFIG, _sha256_file
from tabicl.nano_graph_u.tune import LEARNING_RATES
from test_nano_graph_u_x_noise_banks import _write_bank


def _inputs(root, spec, *, fingerprint=None):
    selected = [bank for bank in banks.bank_specs(root)
                if bank["dump"] in (spec["train_dump"], spec["validation_dump"])]
    assert len(selected) == 2
    for bank in selected:
        _write_bank(bank, fingerprint=fingerprint)
    return {bank["split"]: bank for bank in selected}


@pytest.fixture
def experiment(tmp_path):
    root, _ = banks._initialize(tmp_path / "x-noise experiment")
    spec = tuning.trial_spec(root, 301)
    return root, spec, _inputs(root, spec)


@pytest.fixture
def compute(monkeypatch):
    h5py = pytest.importorskip("h5py")
    calls = {"train": [], "validation": []}

    def metadata(path):
        with h5py.File(path, "r") as stream:
            return json.loads(stream.attrs["metadata_json"])

    def train(dump, directory, **options):
        assert options["steps"] == 2500 and options["epochs"] == 1
        assert options["shuffle_batches"] is True and options["batch_size"] == 32
        assert options["save_every"] == 250 and options["log_every"] == 25
        assert options["seed"] in range(42, 47) and options["device"] == "cpu"
        calls["train"].append((str(dump), options))
        data = metadata(dump)
        config = {"seed": options["seed"], "batch_size": 32,
                  "learning_rate": options["learning_rate"],
                  "optimizer": "schedulefree.AdamWScheduleFree", "weight_decay": 0.0,
                  "gradient_clip_norm": 1.0, "loss": "query_cross_entropy", "precision": "float32",
                  "dump_path": str(Path(dump).resolve()), "dump_sha256": _sha256_file(Path(dump)),
                  "shuffle_batches": True, "batch_order_scheme": BATCH_ORDER_SCHEME}
        path = Path(directory) / "latest.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format": "nano_graph_u_v1", "step": 2500,
                    "model_config": PAPER_MODEL_CONFIG, "model": {"fixture": torch.tensor(0)},
                    "prior_config": data["prior_config"], "dump_metadata": data,
                    "train_config": config}, path)
        return path

    def evaluate(checkpoint, dump, **options):
        assert options == {"batch_size": 32, "device": "cpu"}
        assert "validation" in Path(dump).name
        calls["validation"].append((str(checkpoint), str(dump)))
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config, data = payload["train_config"], metadata(dump)
        assert data["prior_config"] == payload["prior_config"]
        assert data["seed"] == 3001
        prior = data["prior_config"]
        condition = ("uniform", "gaussian", "mixed").index(prior["graph_u_pool_sampling"])
        noise_index = banks.NOISE_LEVELS.index(prior.get("graph_u_x_noise_std_fraction", 0))
        best = (config["seed"] - 42 + condition + noise_index * 3
                + 2 * (prior["graph_u_mode"] == "covariate")) % 9
        score = 0.9 if LEARNING_RATES.index(config["learning_rate"]) in (best, best + 1) else 0.6
        return {"format": "nano_graph_u_evaluation_v1",
                "checkpoint": str(Path(checkpoint).resolve()),
                "checkpoint_sha256": _sha256_file(Path(checkpoint)), "checkpoint_step": 2500,
                "dump": str(Path(dump).resolve()), "dump_sha256": _sha256_file(Path(dump)),
                "dump_metadata": data, "task_count": 3200, "query_row_count": 3200 * 75,
                "metrics": {name: score for name in METRIC_NAMES},
                "metric_task_counts": {name: 3200 for name in METRIC_NAMES}}

    monkeypatch.setattr(tuning, "train_model", train)
    monkeypatch.setattr(tuning, "evaluate_checkpoint", evaluate)
    return calls


def test_all_900_candidates_match_90_models_and_18_validation_banks(tmp_path):
    root = tmp_path / "plan"
    specs = [tuning.trial_spec(root, task) for task in range(1, 901)]
    assert tuning.TRIAL_COUNT == 900 and tuning.WINNER_COUNT == 90
    assert len({spec["result_path"] for spec in specs}) == 900
    assert len({spec["checkpoint_dir"] for spec in specs}) == 900
    assert len({spec["train_dump"] for spec in specs}) == 90
    assert len({spec["validation_dump"] for spec in specs}) == 18
    source = {bank["dump"]: bank for bank in banks.bank_specs(root)}
    for index, spec in enumerate(specs):
        assert spec["noise"] == banks.NOISE_LEVELS[index // 300]
        assert spec["mode"] == banks.MODES[index % 300 // 150]
        assert spec["repetition"] == index % 150 // 30 + 1
        assert spec["condition"] == banks.TRAIN_PROFILES[index % 30 // 10]
        assert spec["learning_rate"] == LEARNING_RATES[index % 10]
        assert spec["model_seed"] == 41 + spec["repetition"]
        assert (spec["epochs"], spec["total_steps"]) == (1, 2500)
        for split, key in (("train", "train_dump"), ("validation", "validation_dump")):
            bank = source[spec[key]]
            assert (bank["noise"], bank["mode"], bank["profile"], bank["split"]) == (
                spec["noise"], spec["mode"], spec["condition"], split)
            assert bank["seed"] == (1000 + spec["repetition"] if split == "train" else 3001)
    winners = [tuning.winner_spec(root, task) for task in range(1, 91)]
    assert len({spec["checkpoint"] for spec in winners}) == 90
    assert not root.exists()


@pytest.mark.parametrize("function,count", [(tuning.trial_spec, 900), (tuning.winner_spec, 90)])
@pytest.mark.parametrize("invalid", [0, -1, True, "1", 901])
def test_invalid_ids_create_no_directories(tmp_path, function, count, invalid):
    with pytest.raises(ValueError):
        function(tmp_path / "bad", invalid)
    assert not (tmp_path / "bad").exists()


def test_completed_candidate_skips_and_partial_checkpoint_resumes(experiment, compute):
    root, spec, _ = experiment
    manifest = (root / "experiment.json").read_bytes()
    first = tuning.run_trial(root, 301, device="cpu")
    assert first["trial"] == spec
    assert first["format"] == "nano_graph_u_x_noise_trial_v1"
    tuning.run_trial(root, 301, device="cpu")
    assert len(compute["train"]) == len(compute["validation"]) == 1
    assert compute["train"][0][1]["resume"] is False
    Path(spec["result_path"]).unlink()
    checkpoint = Path(spec["checkpoint_dir"]) / "latest.pt"
    payload = torch.load(checkpoint, weights_only=True)
    payload["step"] = 1250
    torch.save(payload, checkpoint)
    tuning.run_trial(root, 301, device="cpu")
    assert len(compute["train"]) == len(compute["validation"]) == 2
    assert compute["train"][-1][1]["resume"] is True
    assert (root / "experiment.json").read_bytes() == manifest


def test_changed_tuning_recipe_cannot_be_overwritten(experiment, compute):
    root, _, _ = experiment
    tuning.run_trial(root, 301, device="cpu")
    path = root / "tuning.json"
    recipe = json.loads(path.read_text())
    recipe["epochs"] = 2
    path.write_text(json.dumps(recipe))
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        tuning.run_trial(root, 301, device="cpu")
    assert path.read_bytes() == before and len(compute["train"]) == 1


def test_invalid_checkpoint_cannot_reuse_completed_validation(experiment, compute):
    root, spec, _ = experiment
    tuning.run_trial(root, 301, device="cpu")
    path = Path(spec["checkpoint_dir"]) / "latest.pt"
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["step"] = 2499
    torch.save(checkpoint, path)
    with pytest.raises(ValueError):
        tuning.run_trial(root, 301, device="cpu")
    assert len(compute["train"]) == len(compute["validation"]) == 1


@pytest.mark.parametrize("split", ["train", "validation"])
@pytest.mark.parametrize("problem", ["partial", "missing", "wrong_noise"])
def test_invalid_input_banks_stop_before_training(experiment, compute, split, problem):
    h5py = pytest.importorskip("h5py")
    root, _, inputs = experiment
    path = Path(inputs[split]["dump"])
    if problem == "missing":
        path.unlink()
    else:
        with h5py.File(path, "r+") as stream:
            if problem == "partial":
                stream.attrs["committed_steps"] -= 1
            else:
                metadata = json.loads(stream.attrs["metadata_json"])
                metadata["prior_config"]["graph_u_x_noise_std_fraction"] = 2
                stream.attrs["metadata_json"] = json.dumps(metadata)
    with pytest.raises((ValueError, FileNotFoundError, OSError)):
        tuning.run_trial(root, 301, device="cpu")
    assert not compute["train"] and not compute["validation"]


@pytest.mark.parametrize("corruption", ["step", "count", "dump", "score", "trial"])
def test_cached_validation_is_checked_before_reuse(experiment, compute, corruption):
    root, spec, _ = experiment
    tuning.run_trial(root, 301, device="cpu")
    path = Path(spec["result_path"])
    result = json.loads(path.read_text())
    report = result["validation_report"]
    if corruption == "step":
        report["checkpoint_step"] = 2499
    elif corruption == "count":
        report["metric_task_counts"]["roc_auc"] = 3199
    elif corruption == "dump":
        report["dump"] = spec["train_dump"]
    elif corruption == "score":
        report["metrics"]["roc_auc"] = 2
    else:
        result["trial"]["noise"] = 2
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        tuning.run_trial(root, 301, device="cpu")
    assert len(compute["train"]) == len(compute["validation"]) == 1


def test_missing_candidates_prevent_any_winner_output(experiment):
    root, _, _ = experiment
    with pytest.raises(FileNotFoundError, match="900"):
        tuning.select_winners(root)
    assert not (root / "winners").exists()


def test_frozen_generator_version_is_validated_without_rewriting_manifest(experiment, compute):
    root, _, inputs = experiment
    path = root / "experiment.json"
    manifest = json.loads(path.read_text())
    manifest["generator_source_sha256"] = "1" * 64
    path.write_text(json.dumps(manifest))
    for spec in inputs.values():
        _write_bank(spec, fingerprint="1" * 64)
    before = path.read_bytes()
    tuning.run_trial(root, 301, device="cpu")
    assert len(compute["train"]) == 1 and path.read_bytes() == before


def test_full_selection_uses_matching_validation_only_and_retains_90_winners(tmp_path, compute):
    root, specs = banks._initialize(tmp_path / "selection")
    for spec in specs:
        if spec["split"] != "test":
            _write_bank(spec)
    manifest_before = (root / "experiment.json").read_bytes()
    for task in range(1, 901):
        tuning.run_trial(root, task, device="cpu")
    assert len(compute["train"]) == len(compute["validation"]) == 900
    result = tuning.select_winners(root)
    assert result["format"] == "nano_graph_u_x_noise_winners_v1"
    assert len(result["winners"]) == 90
    for winner in result["winners"]:
        profile = banks.TRAIN_PROFILES.index(winner["condition"])
        noise = banks.NOISE_LEVELS.index(winner["noise"])
        best = (winner["repetition"] - 1 + profile + noise * 3
                + 2 * (winner["mode"] == "covariate")) % 9
        assert winner["learning_rate"] == LEARNING_RATES[best]
        assert winner["validation_roc_auc"] == 0.9
        checkpoint = Path(winner["checkpoint"])
        assert checkpoint.is_file()
        assert _sha256_file(checkpoint) == winner["checkpoint_sha256"]
        assert json.loads((checkpoint.parent / "winner.json").read_text()) == winner
    assert (root / "winners/winners.json").is_file()
    assert (root / "experiment.json").read_bytes() == manifest_before
    assert tuning.select_winners(root) == result
    assert len(compute["train"]) == len(compute["validation"]) == 900


def test_plan_is_read_only(tmp_path, capsys):
    root = tmp_path / "preview"
    tuning.print_plan(root, task_id=900)
    output = capsys.readouterr().out
    assert "900" in output and "0.004" in output
    assert not root.exists()
