"""Validation-only tuning and task-wise tree baselines on the X-noise banks."""

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tabicl.nano_graph_u import pool_baselines as core
from tabicl.nano_graph_u import x_noise_banks as banks
from tabicl.nano_graph_u import x_noise_baselines as baseline
from tabicl.nano_graph_u import x_noise_peak25 as peak
from tabicl.nano_graph_u.data import _generator_source_sha256, _metadata


def _family(profile):
    return "uniform" if profile == "uniform" else "mixed" if profile.startswith("mixed") else "shift"


def _write_bank(spec, *, peak25=False):
    h5py = pytest.importorskip("h5py")
    config = (peak if peak25 else banks).prior_config(spec["profile"], spec["mode"], spec["noise"])
    metadata = _metadata(config, steps=100, batch_size=32, seed=spec["seed"], rows=150,
                         features=5, min_train_size=0.3, max_train_size=0.9, n_jobs=1)
    noise = banks.NOISE_LEVELS.index(spec["noise"])
    mode = banks.MODES.index(spec["mode"])
    family = banks.TRAIN_PROFILES.index(_family(spec["profile"]))
    profile = banks.TEST_PROFILES.index(spec["profile"])
    code = noise * 100000 + mode * 10000 + family * 1000 + profile * 100 + 10 * peak25 + (spec["repetition"] or 0)
    x = np.zeros((32, 150, 5), dtype="f4")
    x[..., 0] = code
    x[..., 1] = np.arange(32)[:, None]
    x[..., 2] = np.arange(150)[None, :]
    x[..., 3] = np.arange(150)[None, :] % 7
    x[..., 4] = 0.1
    y = np.tile(np.arange(150) % 2, (32, 1))
    path = Path(spec["dump"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as stream:
        stream.attrs["metadata_json"] = json.dumps(metadata, sort_keys=True)
        stream.attrs["committed_steps"] = 100
        stream.create_dataset("x", (3200, 150, 5), chunks=(32, 150, 5), dtype="f4")[:32] = x
        stream.create_dataset("y", (3200, 150), chunks=(32, 150), dtype="i8")[:32] = y
        stream.create_dataset("train_sizes", (3200,), chunks=(32,), dtype="i4")[:32] = 100
    return path


def _sources(tmp_path, repetitions=(1,)):
    source, original = banks._initialize(tmp_path / "source banks")
    peak_root = tmp_path / "peak25 banks"
    new = peak.bank_specs(source, peak_root)
    peak_root.mkdir()
    (peak_root / "experiment.json").write_text(json.dumps(peak._recipe(
        source, peak_root, new, _generator_source_sha256(), "1" * 64)), encoding="utf-8")
    for spec in original:
        if spec["split"] == "validation" or (spec["split"] == "test" and spec["repetition"] in repetitions):
            _write_bank(spec)
    for spec in new:
        if spec["repetition"] in repetitions:
            _write_bank(spec, peak25=True)
    assert not list(source.rglob("*_train_*.h5"))
    assert not list(tmp_path.rglob("*.pt")) and not (source / "winners").exists()
    return source, peak_root


@pytest.fixture
def sources(tmp_path):
    return _sources(tmp_path)


@pytest.fixture
def compute(monkeypatch):
    calls = []

    def candidates(algorithm, count=20, seed=0):
        assert count == 20 and seed == 0
        key = "depth" if algorithm == "catboost" else "max_depth"
        return [{key: 2 + 2 * choice} for choice in range(count)]

    def fit(algorithm, parameters, x, y, n_support, seed):
        assert x.shape == (150, 5) and y.shape == (150,) and n_support == 100
        code = int(x[0, 0])
        noise, code = divmod(code, 100000)
        mode, code = divmod(code, 10000)
        family, code = divmod(code, 1000)
        profile, code = divmod(code, 100)
        peak25, repetition = divmod(code, 10)
        choice = (parameters.get("depth", parameters.get("max_depth")) - 2) // 2
        preferred = (noise + mode + family) % 2
        task = int(x[0, 1])
        calls.append({"algorithm": algorithm, "parameters": copy.deepcopy(parameters),
                      "noise": noise, "mode": mode, "family": family, "profile": profile,
                      "peak25": peak25, "repetition": repetition, "task": task,
                      "seed": seed, "choice": choice, "preferred": preferred})
        support = 0.8 if choice == preferred else 0.99
        query = ((0.90 if choice == preferred else 0.60) + task * 0.001 if repetition == 0
                 else 0.50 + 0.01 * repetition + 0.001 * noise + 0.002 * mode + 0.0001 * profile + 0.00001 * peak25)
        result = {"support_rows": 100, "query_rows": 50}
        for split, score in (("support", support), ("query", query)):
            result.update({f"{split}_{metric}": 1 - score if metric in ("nll", "brier") else score
                           for metric in core.METRIC_NAMES})
        return result

    monkeypatch.setattr(baseline, "candidate_configs", candidates)
    monkeypatch.setattr(baseline, "package_versions", lambda: {"fixture": "1"})
    monkeypatch.setattr(core, "fit_task", fit)
    monkeypatch.setattr(banks, "generate_dump", lambda *a, **k: pytest.fail("must use existing banks"))
    monkeypatch.setattr(peak, "generate_dump", lambda *a, **k: pytest.fail("must use existing banks"))
    return calls


def _tables(output):
    folder = output / "smoke/results"
    return {name: pd.read_csv(folder / filename) for name, filename in {
        "summary": "summary.csv", "per_rep": "per_repetition.csv", "validation": "validation_scores.csv",
        "selected": "selected_params.csv", "tasks": "per_task.csv.gz",
        "validation_tasks": "validation_per_task.csv.gz"}.items()}


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_inputs_cover_validation_and_both_test_peaks_without_pretraining(tmp_path):
    source, peak_root = _sources(tmp_path, range(1, 6))
    full = baseline.input_banks(source, peak_root, core.profile("full"))
    smoke = baseline.input_banks(source, peak_root, core.profile("smoke"))
    assert len(full) == 318 and len(smoke) == 78
    assert Counter(bank["split"] for bank in full) == {"validation": 18, "test": 300}
    assert len({bank["dump"] for bank in full}) == len(full)
    assert {bank["peak"] for bank in full} == {25, 75}
    for bank in full:
        assert bank["condition"] == _family(bank["profile"])
        assert bank["split"] != "train" and bank["metadata"]["steps"] == 100
        assert bank["metadata"]["prior_config"]["graph_u_pool_peak_percentile"] == bank["peak"]
        assert bank["metadata"]["prior_config"].get("graph_u_x_noise_std_fraction", 0) == bank["noise"]


def test_complete_smoke_selects_on_matching_validation_and_preserves_every_case(sources, compute, tmp_path):
    source, peak_root = sources
    output = tmp_path / "baselines"
    originals = {path: _digest(path) for directory in sources for path in directory.rglob("*.h5")}
    report = baseline.run_experiment(source, peak_root, output, workers=1, run_mode="smoke")
    frames = _tables(output)
    assert {name: len(frame) for name, frame in frames.items()} == {
        "summary": 120, "per_rep": 120, "validation": 72, "selected": 36,
        "tasks": 480, "validation_tasks": 288}
    assert len(compute) == 768
    assert all(call["repetition"] == 0 for call in compute[:288])
    assert all(call["repetition"] == 1 for call in compute[288:])
    assert all(call["choice"] == call["preferred"] for call in compute[288:])
    assert not any(call["peak25"] for call in compute[:288])
    assert report["validation_fit_count"] == 288 and report["test_fit_count"] == 480
    assert frames["tasks"]["support_rows"].eq(100).all() and frames["tasks"]["query_rows"].eq(50).all()
    assert frames["tasks"]["support_roc_auc"].eq(0.8).all()
    assert set(frames["tasks"]["noise"]) == {0, 0.5, 2}
    assert set(frames["tasks"]["test_peak_percentile"]) == {25, 75}
    assert set(frames["tasks"]["test_condition"]) == set(banks.TEST_PROFILES)
    assert frames["summary"]["repetition_count"].eq(1).all()
    assert frames["summary"]["roc_auc_std"].isna().all()
    seeds = {}
    for call in compute[:288]:
        key = tuple(call[name] for name in ("algorithm", "noise", "mode", "family", "task"))
        seeds.setdefault(key, set()).add(call["seed"])
    assert all(len(value) == 1 for value in seeds.values())
    chunks = list((output / "smoke").rglob("tasks_*.json"))
    assert len(chunks) == 192 and len({path for path in chunks}) == 192
    assert all(_digest(path) == digest for path, digest in originals.items())
    assert (output / "smoke/results/complete.json").exists()
    baseline.run_experiment(source, peak_root, output, workers=1, run_mode="smoke")
    assert len(compute) == 768


def test_five_repetitions_reuse_parameters_and_sample_sd(tmp_path, compute, monkeypatch):
    source, peak_root = _sources(tmp_path, range(1, 6))
    original = core.profile
    monkeypatch.setattr(core, "profile", lambda mode: {**original(mode), "repetitions": [1, 2, 3, 4, 5]})
    output = tmp_path / "baselines"
    baseline.run_experiment(source, peak_root, output, workers=1, run_mode="smoke")
    frames = _tables(output)
    assert len(frames["per_rep"]) == 600 and len(frames["tasks"]) == 2400
    assert frames["summary"]["repetition_count"].eq(5).all()
    keys = ["algorithm", "noise", "test_graph_u_mode", "test_condition", "test_peak_percentile"]
    expected = frames["per_rep"].groupby(keys)[[*core.METRIC_NAMES, "support_roc_auc"]].agg(["mean", "std"])
    expected.columns = [f"{metric}_{stat}" for metric, stat in expected.columns]
    pd.testing.assert_frame_equal(frames["summary"].set_index(keys).sort_index()[expected.columns],
                                  expected, check_exact=False, atol=1e-12, rtol=0)
    assert all(call["choice"] == call["preferred"] for call in compute if call["repetition"])


def test_interrupted_search_reuses_committed_chunks(sources, compute, tmp_path, monkeypatch):
    source, peak_root = sources
    output, original = tmp_path / "resumed", core.fit_task

    def interrupted(*args, **kwargs):
        if len(compute) == 5:
            raise RuntimeError("temporary failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(core, "fit_task", interrupted)
    with pytest.raises(RuntimeError, match="Baseline fit failed"):
        baseline.run_experiment(source, peak_root, output, workers=1, run_mode="smoke")
    chunks = list((output / "smoke").rglob("tasks_*.json"))
    assert len(chunks) == 1
    before = chunks[0].read_bytes()
    monkeypatch.setattr(core, "fit_task", original)
    baseline.run_experiment(source, peak_root, output, workers=1, run_mode="smoke")
    assert chunks[0].read_bytes() == before and len(compute) == 769


@pytest.mark.parametrize("problem", ["missing", "partial", "noise", "peak"])
def test_invalid_banks_fail_before_any_fits(sources, compute, tmp_path, problem):
    h5py = pytest.importorskip("h5py")
    source, peak_root = sources
    spec = next(spec for spec in peak.bank_specs(source, peak_root) if spec["repetition"] == 1)
    path = Path(spec["dump"])
    if problem == "missing":
        path.unlink()
    else:
        with h5py.File(path, "r+") as stream:
            if problem == "partial":
                stream.attrs["committed_steps"] = 99
            else:
                metadata = json.loads(stream.attrs["metadata_json"])
                metadata["prior_config"]["graph_u_pool_peak_percentile" if problem == "peak"
                                         else "graph_u_x_noise_std_fraction"] = 75 if problem == "peak" else 2
                stream.attrs["metadata_json"] = json.dumps(metadata)
    with pytest.raises((ValueError, FileNotFoundError, OSError)):
        baseline.run_experiment(source, peak_root, tmp_path / "invalid", workers=1, run_mode="smoke")
    assert not compute


@pytest.mark.parametrize("problem", ["final_csv", "cached_score", "input"])
def test_changed_results_or_inputs_are_not_reused(sources, compute, tmp_path, problem):
    h5py = pytest.importorskip("h5py")
    source, peak_root = sources
    output = tmp_path / "pinned"
    baseline.run_experiment(source, peak_root, output, workers=1, run_mode="smoke")
    if problem == "final_csv":
        with (output / "smoke/results/summary.csv").open("a") as stream:
            stream.write("changed\n")
    elif problem == "cached_score":
        (output / "smoke/results/complete.json").unlink()
        path = next(path for path in (output / "smoke").rglob("tasks_*.json") if "validation" in path.parts)
        payload = json.loads(path.read_text())
        payload["tasks"][0]["query_roc_auc"] = 1.5
        path.write_text(json.dumps(payload))
    else:
        path = next(spec["dump"] for spec in peak.bank_specs(source, peak_root) if spec["repetition"] == 1)
        with h5py.File(path, "r+") as stream:
            stream["x"][0, 0, 4] = 0.3
    count = len(compute)
    with pytest.raises((ValueError, FileExistsError)):
        baseline.run_experiment(source, peak_root, output, workers=1, run_mode="smoke")
    assert len(compute) == count


@pytest.mark.parametrize("workers", [0, -1, True])
def test_invalid_worker_count_rejected_before_outputs(sources, tmp_path, workers):
    with pytest.raises(ValueError):
        baseline.run_experiment(*sources, tmp_path / "invalid", workers=workers, run_mode="smoke")
    assert not (tmp_path / "invalid").exists()
