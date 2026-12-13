"""X-noise CLI, saved-bank provenance and frozen experiment compatibility."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tabicl.nano_graph_u import __main__ as cli
from tabicl.nano_graph_u import large_experiment as large
from tabicl.nano_graph_u import pool_experiment as pool
from tabicl.nano_graph_u.data import NanoPriorDumpLoader, _metadata, generate_dump
from tabicl.prior.graph_lib._config import PriorConfig


@pytest.mark.parametrize("fraction", [None, 0.5, 2.0])
def test_nano_generate_cli_passes_optional_x_noise(monkeypatch, tmp_path, fraction):
    calls = []
    monkeypatch.setattr(cli, "generate_dump", lambda *args, **kwargs: calls.append(kwargs))
    args = ["generate", "--dump", str(tmp_path / "new.h5")]
    if fraction is not None:
        args += ["--x-noise-std-fraction", str(fraction)]
    cli.main(args)
    assert len(calls) == 1
    assert calls[0]["prior_config"].graph_u_x_noise_std_fraction == (fraction or 0)
    assert calls[0]["prior_config"].graph_u_mode == "confounding"


def _saved_bank(spec, *, fraction=0, fingerprint="a" * 64):
    h5py = pytest.importorskip("h5py")
    is_pool = "rep_" in str(spec["dump"])
    config = (pool.prior_config(spec["condition"], spec["mode"]) if is_pool
              else large.experiment_prior_config(spec["condition"], spec["mode"]))
    config = replace(config, graph_u_x_noise_std_fraction=fraction)
    rows, features = (150, 5) if is_pool else (1000, 8)
    metadata = _metadata(config, steps=spec["steps"], batch_size=32, seed=spec["seed"],
                         rows=rows, features=features, min_train_size=0.3,
                         max_train_size=0.9, n_jobs=1)
    metadata["generator_source_sha256"] = fingerprint
    path = Path(spec["dump"])
    path.parent.mkdir(parents=True, exist_ok=True)
    count = spec["steps"] * 32
    with h5py.File(path, "w") as stream:
        stream.attrs["metadata_json"] = json.dumps(metadata)
        stream.attrs["committed_steps"] = spec["steps"]
        stream.create_dataset("x", (count, rows, features), chunks=(32, rows, features), dtype="f4")
        stream.create_dataset("y", (count, rows), chunks=(32, rows), dtype="i8")
        stream.create_dataset("train_sizes", (count,), chunks=(32,), dtype="i4")
    return metadata


@pytest.mark.parametrize("experiment", [pool, large])
def test_original_frozen_banks_remain_readable_without_relaxing_generation(
    tmp_path, experiment,
):
    spec = experiment.bank_spec(tmp_path / "frozen", 1)
    metadata = _saved_bank(spec)
    assert "graph_u_x_noise_std_fraction" not in metadata["prior_config"]
    before = Path(spec["dump"]).read_bytes()
    assert experiment._validate_bank(spec) == metadata
    with pytest.raises(ValueError, match="Bank does not match"):
        experiment._validate_bank(spec, for_generation=True)
    assert Path(spec["dump"]).read_bytes() == before


@pytest.mark.parametrize("experiment", [pool, large])
@pytest.mark.parametrize("change", ["noise", "missing_digest", "invalid_digest"])
def test_frozen_original_experiments_reject_changed_settings_or_missing_provenance(
    tmp_path, experiment, change,
):
    spec = experiment.bank_spec(tmp_path / change, 1)
    _saved_bank(spec, fraction=0.5 if change == "noise" else 0,
                fingerprint=None if change == "missing_digest" else
                "unrecognized" if change == "invalid_digest" else "a" * 64)
    with pytest.raises(ValueError, match="Bank does not match"):
        experiment._validate_bank(spec)


@pytest.mark.parametrize("mode", ["confounding", "covariate"])
@pytest.mark.parametrize("intervention", ["support_pool", "affine"])
def test_actual_noisy_classification_dump_can_load_and_resume(tmp_path, mode, intervention):
    config = PriorConfig(
        graph_u_enabled=True, graph_u_structure_mode="add_root", graph_u_mode=mode,
        graph_u_intervention_mode=intervention, graph_u_x_noise_std_fraction=0.5,
        fct_types="lin", cat_modes="neighbor", allow_kumaraswamy_warping=False,
    )
    path = tmp_path / "noise.h5"
    options = {"steps": 2, "batch_size": 2, "seed": 19, "prior_config": config,
               "rows": 64, "features": 3, "n_jobs": 1, "workers": 1}
    generate_dump(path, **options)
    loader = NanoPriorDumpLoader(path, batch_size=2)
    assert loader.committed_steps == 2
    assert loader.metadata["prior_config"]["graph_u_x_noise_std_fraction"] == 0.5
    batches = list(loader)
    for batch in batches:
        assert batch["x"].shape == (2, 64, 3)
        assert torch.isfinite(batch["x"]).all()
        assert set(batch["y"].unique().tolist()) == {0, 1}
    generate_dump(path, **options, resume=True)
    repeated = list(NanoPriorDumpLoader(path, batch_size=2))
    for first, second in zip(batches, repeated):
        assert torch.equal(first["x"], second["x"])
        assert torch.equal(first["y"], second["y"])
        assert first["train_test_split_index"] == second["train_test_split_index"]
    with pytest.raises(ValueError, match="different generation metadata"):
        generate_dump(path, **dict(options, prior_config=replace(
            config, graph_u_x_noise_std_fraction=1.0)), resume=True)


def test_noisy_dump_trains_and_evaluates_with_its_recorded_prior(tmp_path):
    pytest.importorskip("schedulefree")
    from tabicl.nano_graph_u.evaluate import evaluate_checkpoint
    from tabicl.nano_graph_u.train import train_model

    path = tmp_path / "train.h5"
    config = PriorConfig(
        graph_u_enabled=True, graph_u_structure_mode="add_root",
        graph_u_intervention_mode="support_pool", graph_u_x_noise_std_fraction=0.5,
        fct_types="lin", cat_modes="neighbor", allow_kumaraswamy_warping=False,
    )
    generate_dump(path, steps=2, batch_size=2, seed=19, prior_config=config,
                  rows=64, features=3, n_jobs=1, workers=1)
    checkpoint = train_model(path, tmp_path / "model", steps=2, batch_size=2,
                             device="cpu", learning_rate=0.001, save_every=2, log_every=2)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert payload["prior_config"]["graph_u_x_noise_std_fraction"] == 0.5
    report = evaluate_checkpoint(checkpoint, path, batch_size=2, device="cpu",
                                 allow_training_dump=True)
    assert report["task_count"] == 4
    assert report["dump_metadata"]["prior_config"]["graph_u_x_noise_std_fraction"] == 0.5
    assert all(torch.isfinite(torch.tensor(value)) for value in report["metrics"].values())
