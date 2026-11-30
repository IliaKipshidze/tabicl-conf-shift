"""Validation selection, frozen task scoring and resumable baseline results."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tabicl.nano_graph_u import pool_baselines as baseline
from tabicl.nano_graph_u import pool_experiment as pool
from tabicl.nano_graph_u.data import _metadata


def _sparse_bank(spec):
    """Keep full source-bank shapes while allocating only the smoke-test rows."""
    h5py = pytest.importorskip("h5py")
    path = Path(spec["dump"])
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = _metadata(
        pool.prior_config(spec["condition"], spec["mode"]),
        steps=100,
        batch_size=32,
        seed=spec["seed"],
        rows=150,
        features=5,
        min_train_size=0.3,
        max_train_size=0.9,
        n_jobs=1,
    )
    code = (
        pool.MODES.index(spec["mode"]) * 100
        + pool.CONDITIONS.index(spec["condition"]) * 10
        + (spec["repetition"] if spec["split"] == "test" else 0)
    )
    x = np.zeros((32, 150, 5), dtype="f4")
    x[..., 0] = code
    x[..., 1] = np.arange(32)[:, None]
    x[..., 2] = np.arange(150)[None, :]
    x[..., 3] = np.arange(150)[None, :] % 7
    x[..., 4] = 0.1
    y = np.tile(np.arange(150) % 2, (32, 1))
    with h5py.File(path, "w") as stream:
        stream.attrs["metadata_json"] = json.dumps(metadata, sort_keys=True)
        stream.attrs["committed_steps"] = 100
        stream.create_dataset("x", (3200, 150, 5), chunks=(32, 150, 5), dtype="f4")[
            :32
        ] = x
        stream.create_dataset("y", (3200, 150), chunks=(32, 150), dtype="i8")[:32] = y
        stream.create_dataset("train_sizes", (3200,), chunks=(32,), dtype="i4")[:32] = (
            100
        )
    return path


@pytest.fixture
def sources(tmp_path):
    root = pool._initialize(tmp_path / "source banks")
    for mode in pool.MODES:
        for condition in pool.CONDITIONS:
            _sparse_bank(pool._bank(root, mode, condition, "validation", None))
            for repetition in range(1, 6):
                _sparse_bank(pool._bank(root, mode, condition, "test", repetition))
    # In particular, no pretraining banks or pretrained Nano checkpoints exist.
    assert not list(root.rglob("*_train_*.h5"))
    return root


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def compute(monkeypatch):
    calls = []

    def candidates(algorithm, count=20, seed=0):
        key = "depth" if algorithm == "catboost" else "max_depth"
        return [{key: 2 + 2 * choice} for choice in range(count)]

    def fit(algorithm, parameters, x, y, n_support, seed):
        assert x.shape == (150, 5) and y.shape == (150,)
        assert n_support == 100
        code, task_index = int(x[0, 0]), int(x[0, 1])
        mode_index, remainder = divmod(code, 100)
        condition_index, repetition = divmod(remainder, 10)
        choice = (parameters.get("depth", parameters.get("max_depth")) - 2) // 2
        preferred = condition_index % 2
        calls.append(
            {
                "algorithm": algorithm,
                "parameters": copy.deepcopy(parameters),
                "mode_index": mode_index,
                "condition_index": condition_index,
                "repetition": repetition,
                "task_index": task_index,
                "seed": seed,
            }
        )
        # Support fit deliberately favors the other configuration. Selection must
        # use validation-query AUROC, irrespective of that training diagnostic.
        support = 0.99 if choice != preferred else 0.80
        query = (
            (0.90 if choice == preferred else 0.60) + task_index * 0.001
            if repetition == 0
            else 0.50 + 0.01 * repetition
        )
        metrics = {}
        for split, score in (("support", support), ("query", query)):
            for name in (
                "roc_auc",
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "nll",
                "brier",
            ):
                metrics[f"{split}_{name}"] = (
                    1 - score if name in ("nll", "brier") else score
                )
        return {"support_rows": 100, "query_rows": 50, **metrics}

    monkeypatch.setattr(baseline, "candidate_configs", candidates)
    monkeypatch.setattr(baseline, "fit_task", fit)
    monkeypatch.setattr(baseline, "package_versions", lambda: {"fixture": "1"})
    return calls


def _tables(output_root, run_mode="smoke"):
    folder = output_root / run_mode / "results"
    return {
        name: pd.read_csv(folder / filename)
        for name, filename in {
            "summary": "summary.csv",
            "per_repetition": "per_repetition.csv",
            "validation": "validation_scores.csv",
            "selected": "selected_params.csv",
            "tasks": "per_task.csv.gz",
            "validation_tasks": "validation_per_task.csv.gz",
        }.items()
    }


def test_profiles_preserve_agreed_search_and_full_evaluation_sizes():
    full, smoke = baseline.profile("full"), baseline.profile("smoke")
    assert full["configurations"] == 20
    assert full["validation_tasks"] == full["test_tasks"] == 3200
    assert full["repetitions"] == [1, 2, 3, 4, 5]
    assert smoke["configurations"] == 2
    assert smoke["validation_tasks"] == smoke["test_tasks"] == 4
    assert smoke["repetitions"] == [1]
    with pytest.raises(ValueError):
        baseline.profile("unexpected")


def test_complete_smoke_uses_validation_query_auc_and_preserves_sources(
    sources, compute, tmp_path
):
    output = tmp_path / "baseline results"
    before = {path: _digest(path) for path in sources.rglob("*.h5")}
    baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    frames = _tables(output)
    assert {key: len(frame) for key, frame in frames.items()} == {
        "summary": 12,
        "per_repetition": 12,
        "validation": 24,
        "selected": 12,
        "tasks": 48,
        "validation_tasks": 96,
    }
    assert len(compute) == 144
    validation_calls = [row for row in compute if row["repetition"] == 0]
    test_calls = [row for row in compute if row["repetition"] > 0]
    assert len(validation_calls) == 96 and len(test_calls) == 48
    assert all(row["repetition"] == 0 for row in compute[:96])
    assert all(row["repetition"] == 1 for row in compute[96:])
    for row in test_calls:
        value = row["parameters"].get("depth", row["parameters"].get("max_depth"))
        assert value == 2 + 2 * (row["condition_index"] % 2)
    # The same table uses the same fit seed across candidate configurations.
    grouped_seeds = {}
    for row in validation_calls:
        group = tuple(
            row[key]
            for key in ("algorithm", "mode_index", "condition_index", "task_index")
        )
        grouped_seeds.setdefault(group, set()).add(row["seed"])
    assert all(len(values) == 1 for values in grouped_seeds.values())
    np.testing.assert_allclose(frames["selected"]["validation_roc_auc"], 0.9015)
    assert frames["tasks"]["support_rows"].eq(100).all()
    assert frames["tasks"]["query_rows"].eq(50).all()
    assert frames["tasks"]["support_roc_auc"].eq(0.8).all()
    np.testing.assert_allclose(frames["tasks"]["query_roc_auc"], 0.51)
    assert frames["validation_tasks"]["task_index"].isin(range(4)).all()
    assert frames["tasks"]["task_index"].isin(range(4)).all()
    assert all(_digest(path) == digest for path, digest in before.items())
    assert (output / "smoke/results/complete.json").is_file()
    count = len(compute)
    baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    assert len(compute) == count


def test_all_five_test_repetitions_use_frozen_parameters_and_sample_sd(
    sources, compute, tmp_path, monkeypatch
):
    original_profile = baseline.profile
    monkeypatch.setattr(
        baseline,
        "profile",
        lambda name: {**original_profile(name), "repetitions": [1, 2, 3, 4, 5]},
    )
    output = tmp_path / "five repetitions"
    baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    frames = _tables(output)
    assert len(frames["per_repetition"]) == 60 and len(frames["tasks"]) == 240
    assert frames["summary"]["repetition_count"].eq(5).all()
    np.testing.assert_allclose(frames["summary"]["roc_auc_mean"], 0.53)
    np.testing.assert_allclose(
        frames["summary"]["roc_auc_std"], np.std([0.51, 0.52, 0.53, 0.54, 0.55], ddof=1)
    )
    for row in compute:
        if row["repetition"]:
            assert row["repetition"] in range(1, 6)
            value = row["parameters"].get("depth", row["parameters"].get("max_depth"))
            assert value == 2 + 2 * (row["condition_index"] % 2)


def test_interrupted_candidate_resumes_without_refitting_completed_chunks(
    sources, compute, tmp_path, monkeypatch
):
    output = tmp_path / "resumed"
    actual = baseline.fit_task

    def interrupted(*args, **kwargs):
        if len(compute) == 5:
            raise RuntimeError("interrupted model fit")
        return actual(*args, **kwargs)

    monkeypatch.setattr(baseline, "fit_task", interrupted)
    with pytest.raises(RuntimeError, match="Baseline fit failed") as error:
        baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    assert str(error.value.__cause__) == "interrupted model fit"
    assert not (output / "smoke/results/complete.json").exists()
    chunks = list((output / "smoke/chunks/validation").rglob("*.json"))
    assert len(chunks) == 1
    completed = chunks[0].read_bytes()
    monkeypatch.setattr(baseline, "fit_task", actual)
    baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    assert chunks[0].read_bytes() == completed
    assert (
        len(compute) == 145
    )  # One uncommitted fit is repeated; four committed fits are reused.
    assert len(_tables(output)["tasks"]) == 48


@pytest.mark.parametrize("corruption", ["task_index", "binding", "metric"])
def test_corrupt_cached_chunks_fail_without_additional_fits(
    sources, compute, tmp_path, corruption
):
    output = tmp_path / "corrupt cached result"
    baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    # An unfinished run must validate chunks on resume. A completed run instead
    # checks the hashes of its final exports and can leave unused caches alone.
    (output / "smoke/results/complete.json").unlink()
    path = next((output / "smoke/chunks/validation").rglob("*.json"))
    payload = json.loads(path.read_text())
    if corruption == "task_index":
        payload["tasks"][0]["task_index"] = 10000
    elif corruption == "metric":
        payload["tasks"][0]["query_roc_auc"] = 1.5
    else:
        payload["binding"]["algorithm"] = "another algorithm"
    path.write_text(json.dumps(payload))
    before = len(compute)
    with pytest.raises(ValueError):
        baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    assert len(compute) == before


def test_changed_input_bank_cannot_silently_reuse_selected_results(
    sources, compute, tmp_path
):
    h5py = pytest.importorskip("h5py")
    output = tmp_path / "pinned inputs"
    baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    path = pool._bank(sources, "confounding", "uniform", "test", 1)["dump"]
    with h5py.File(path, "r+") as stream:
        stream["x"][0, 0, 4] = 0.25
    count = len(compute)
    with pytest.raises((ValueError, FileExistsError)):
        baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    assert len(compute) == count


@pytest.mark.parametrize("corruption", ["seed", "incomplete", "shape"])
def test_bad_source_banks_fail_before_fitting(sources, compute, tmp_path, corruption):
    h5py = pytest.importorskip("h5py")
    path = pool._bank(sources, "confounding", "uniform", "validation", None)["dump"]
    with h5py.File(path, "r+") as stream:
        if corruption == "seed":
            metadata = json.loads(stream.attrs["metadata_json"])
            metadata["seed"] = 2001
            stream.attrs["metadata_json"] = json.dumps(metadata)
        elif corruption == "incomplete":
            stream.attrs["committed_steps"] = 99
        else:
            del stream["x"]
            stream.create_dataset("x", (1, 150, 5), dtype="f4")
    output = tmp_path / "invalid inputs"
    with pytest.raises(ValueError):
        baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    assert not compute
    assert not (output / "smoke/results/complete.json").exists()


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_invalid_workers_fail_before_creating_outputs(tmp_path, workers):
    output = tmp_path / "invalid workers"
    with pytest.raises((ValueError, TypeError)):
        baseline.run_experiment(
            tmp_path / "missing data", output, workers=workers, run_mode="smoke"
        )
    assert not output.exists()


def test_validation_ties_choose_lower_candidate_id(
    sources, compute, tmp_path, monkeypatch
):
    actual = baseline.fit_task

    def tied(*args, **kwargs):
        result = actual(*args, **kwargs)
        return dict(result, query_roc_auc=0.75)

    monkeypatch.setattr(baseline, "fit_task", tied)
    output = tmp_path / "tied validation"
    baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    selected = _tables(output)["selected"]
    assert selected["config_id"].eq(1).all()
    np.testing.assert_allclose(selected["validation_roc_auc"], 0.75)


def test_completed_exports_are_checked_before_cached_success(
    sources, compute, tmp_path
):
    output = tmp_path / "pinned exports"
    baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    path = output / "smoke/results/summary.csv"
    path.write_bytes(path.read_bytes() + b"\nchanged result\n")
    count = len(compute)
    with pytest.raises(ValueError, match="outputs changed"):
        baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    assert len(compute) == count


def _one_score_chunk(tmp_path, metric, value):
    bank = {
        **pool._bank(tmp_path / "banks", "confounding", "uniform", "validation", None),
        "sha256": "0" * 64,
        "stat": [1, 2],
    }
    unit = baseline._unit(tmp_path, "catboost", 2, {"depth": 4}, bank, 2560, 2561)
    row = {
        "task_index": 2560,
        "fit_seed": baseline._task_seed(unit["binding"], 2560),
        "support_rows": 100,
        "query_rows": 50,
        **{key: 0.5 for key in baseline.SCORE_KEYS},
        metric: value,
    }
    return unit, {
        "format": "nano_graph_u_boosting_chunk_v1",
        "binding": copy.deepcopy(unit["binding"]),
        "tasks": [row],
    }


@pytest.mark.parametrize("metric", ["support_roc_auc", "query_roc_auc"])
@pytest.mark.parametrize(
    "value,expected",
    [
        (float(np.nextafter(1.0, 2.0)), 1.0),
        (float(np.nextafter(0.0, -1.0)), 0.0),
        (1.0, 1.0),
        (0.0, 0.0),
    ],
)
def test_auc_boundary_roundoff_is_normalized_without_changing_other_scores(
    tmp_path, metric, value, expected
):
    unit, payload = _one_score_chunk(tmp_path, metric, value)
    actual = baseline._validate_chunk(unit, payload)
    assert actual[0][metric] == expected
    assert all(actual[0][key] == 0.5 for key in baseline.SCORE_KEYS if key != metric)
    assert actual[0]["task_index"] == 2560
    assert actual[0]["support_rows"] == 100 and actual[0]["query_rows"] == 50


@pytest.mark.parametrize("metric", ["support_roc_auc", "query_roc_auc"])
@pytest.mark.parametrize(
    "value",
    [
        1.5,
        -1e-10,
        1 + 1e-10,
        float("nan"),
        float("inf"),
        -float("inf"),
        "1.0",
        True,
        None,
    ],
)
def test_invalid_auc_values_still_fail_with_the_actual_value_and_task(
    tmp_path, metric, value
):
    unit, payload = _one_score_chunk(tmp_path, metric, value)
    with pytest.raises(ValueError) as error:
        baseline._validate_chunk(unit, payload)
    message = str(error.value)
    assert metric in message and repr(value) in message and "2560" in message


@pytest.mark.parametrize(
    "metric,value",
    [
        ("support_accuracy", float(np.nextafter(1.0, 2.0))),
        ("query_macro_f1", float(np.nextafter(1.0, 2.0))),
        ("query_nll", float(np.nextafter(0.0, -1.0))),
    ],
)
def test_auc_tolerance_does_not_relax_other_metric_checks(tmp_path, metric, value):
    unit, payload = _one_score_chunk(tmp_path, metric, value)
    with pytest.raises(ValueError):
        baseline._validate_chunk(unit, payload)


def test_real_workflow_accepts_one_ulp_auc_and_exports_exact_boundaries(
    sources, compute, tmp_path, monkeypatch
):
    actual = baseline.fit_task

    def rounded_perfect_auc(*args, **kwargs):
        result = actual(*args, **kwargs)
        call = compute[-1]
        parameters = call["parameters"]
        choice = (parameters.get("depth", parameters.get("max_depth")) - 2) // 2
        if choice == call["condition_index"] % 2:
            result["query_roc_auc"] = float(np.nextafter(1.0, 2.0))
        return result

    monkeypatch.setattr(baseline, "fit_task", rounded_perfect_auc)
    output = tmp_path / "one ulp query auc"
    baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    frames = _tables(output)
    assert len(compute) == 144
    assert frames["selected"]["validation_roc_auc"].eq(1.0).all()
    assert frames["tasks"]["query_roc_auc"].eq(1.0).all()
    assert frames["per_repetition"]["roc_auc"].eq(1.0).all()
    assert frames["summary"]["roc_auc_mean"].eq(1.0).all()
    for _, row in frames["selected"].iterrows():
        assert row["config_id"] == 1 + pool.CONDITIONS.index(row["test_condition"]) % 2
    selected_keys = [*baseline.CASE_KEYS, "config_id"]
    selected_validation = frames["validation_tasks"].merge(
        frames["selected"][selected_keys], on=selected_keys, validate="many_to_one"
    )
    assert len(selected_validation) == 48
    assert selected_validation["query_roc_auc"].eq(1.0).all()


def test_roundoff_fix_automatically_resumes_approved_legacy_chunks(
    sources, compute, tmp_path, monkeypatch
):
    from tabicl.nano_graph_u import _baseline_compat as compatibility

    actual = baseline.fit_task

    def interrupted(*args, **kwargs):
        if len(compute) == 4:
            raise RuntimeError("interrupted after the first committed chunk")
        return actual(*args, **kwargs)

    output = tmp_path / "legacy partial run"
    monkeypatch.setattr(baseline, "fit_task", interrupted)
    with pytest.raises(RuntimeError, match="Baseline fit failed"):
        baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    saved = {
        path: path.read_bytes() for path in (output / "smoke/chunks").rglob("*.json")
    }
    assert len(saved) == 1 and len(compute) == 4
    manifest_path = output / "smoke/experiment.json"
    previous = json.loads(manifest_path.read_text())
    previous["source_sha256"]["workflow"] = min(compatibility._LEGACY_WORKFLOW_HASHES)
    manifest_path.write_text(json.dumps(previous))
    monkeypatch.setattr(baseline, "fit_task", actual)
    baseline.run_experiment(sources, output, workers=1, run_mode="smoke")
    assert len(compute) == 144  # Previously committed fits were reused.
    assert all(path.read_bytes() == contents for path, contents in saved.items())
    audit = json.loads((output / "smoke" / compatibility._AUDIT_NAME).read_text())
    assert audit["original_manifest"] == previous
    assert len(_tables(output)["tasks"]) == 48
