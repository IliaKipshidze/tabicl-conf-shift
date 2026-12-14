"""Peak-25 test-bank generation and scoring with fixed X-noise models."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from tabicl.nano_graph_u import x_noise_banks as banks
from tabicl.nano_graph_u import x_noise_peak25 as peak
from tabicl.nano_graph_u import x_noise_testing as testing
from tabicl.nano_graph_u import x_noise_tuning as tuning
from tabicl.nano_graph_u.data import _metadata
from tabicl.nano_graph_u.pool_experiment import METRIC_NAMES
from test_nano_graph_u_x_noise_testing import _selection, scoring

PROFILES = {"shift_std_0p2": 0.2, "shift_std_0p1": 0.1, "shift_std_0p05": 0.05}


def _write_bank(spec, *, committed=None, fingerprint=None):
    h5py = pytest.importorskip("h5py")
    metadata = _metadata(peak.prior_config(spec["profile"], spec["mode"], spec["noise"]),
                         steps=100, batch_size=32, seed=spec["seed"], rows=150, features=5,
                         min_train_size=0.3, max_train_size=0.9, n_jobs=1)
    if fingerprint is not None:
        metadata["generator_source_sha256"] = fingerprint
    path = Path(spec["dump"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as stream:
        stream.attrs["metadata_json"] = json.dumps(metadata, sort_keys=True)
        stream.attrs["committed_steps"] = 100 if committed is None else committed
        stream.create_dataset("x", (3200, 150, 5), chunks=(32, 150, 5), dtype="f4")
        stream.create_dataset("y", (3200, 150), chunks=(32, 150), dtype="i8")
        stream.create_dataset("train_sizes", (3200,), chunks=(32,), dtype="i4")
    assert path.stat().st_size < 100_000
    return metadata


@pytest.fixture
def source(tmp_path):
    return _selection(tmp_path / "source experiment", [])


@pytest.fixture
def ready(tmp_path, scoring):
    source = _selection(tmp_path / "source experiment", [31])
    testing.evaluate_winner(source, 31, device="cpu")
    scoring.clear()
    root = tmp_path / "peak25"
    peak._initialize(source, root)
    spec = peak.evaluation_spec(source, root, 31)
    for bank in peak.test_banks(spec):
        _write_bank(bank)
    return source, root, spec


def test_90_test_banks_cover_three_widths_noise_modes_and_repetitions(tmp_path):
    source, root = tmp_path / "source", tmp_path / "peak25"
    specs = peak.bank_specs(source, root)
    assert len(specs) == 90 and len({spec["dump"] for spec in specs}) == 90
    assert [spec["task_id"] for spec in specs] == list(range(1, 91))
    assert Counter(spec["noise"] for spec in specs) == {0: 30, 0.5: 30, 2: 30}
    assert {(spec["noise"], spec["mode"], spec["profile"], spec["repetition"])
            for spec in specs} == {
                (noise, mode, profile, repetition) for noise in banks.NOISE_LEVELS
                for mode in banks.MODES for profile in PROFILES for repetition in range(1, 6)}
    for spec in specs:
        assert spec["split"] == "test" and spec["steps"] == 100
        assert spec["seed"] == 2000 + spec["repetition"]
        assert Path(spec["dump"]).is_relative_to(root.resolve())
        assert "b32_r150_f5" in Path(spec["dump"]).name
    assert not root.exists() and not source.exists()


@pytest.mark.parametrize("mode", banks.MODES)
@pytest.mark.parametrize("noise", banks.NOISE_LEVELS)
def test_new_prior_changes_only_peak_and_keeps_source_families(mode, noise):
    for profile, width in PROFILES.items():
        old = banks.prior_config(profile, mode, noise)
        new = peak.prior_config(profile, mode, noise)
        assert new == replace(old, graph_u_pool_peak_percentile=25.0)
        assert old.graph_u_pool_peak_percentile == 75
        assert new.graph_u_pool_std_fraction == width
        assert new.graph_u_pool_sampling == "gaussian" and not new.graph_u_force_gaussian
        assert new.graph_u_intervention_mode == "support_pool"


@pytest.mark.parametrize("task_id", [0, -1, True, "1", 91])
def test_invalid_evaluation_ids_create_no_files(tmp_path, task_id):
    with pytest.raises(ValueError):
        peak.evaluation_spec(tmp_path / "source", tmp_path / "new", task_id)
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("overlap", ["same", "inside", "ancestor"])
def test_output_directory_cannot_overlap_original_experiment(tmp_path, overlap):
    source = tmp_path / "source"
    root = {"same": source, "inside": source / "new", "ancestor": tmp_path}[overlap]
    with pytest.raises(ValueError):
        peak.bank_specs(source, root)


def test_generation_skips_complete_and_resumes_partial_without_touching_source(source, tmp_path, monkeypatch):
    root = tmp_path / "peak25"
    spec = peak.bank_specs(source, root)[30]
    originals = [(source / name).read_bytes() for name in ("experiment.json", "winners/winners.json")]
    calls = []

    def generate(path, **options):
        assert str(path) == spec["dump"]
        assert options["steps"] == 100 and options["batch_size"] == 32
        assert options["rows"] == 150 and options["features"] == 5
        assert options["n_jobs"] == 1 and options["workers"] == 2
        assert options["seed"] == spec["seed"]
        assert options["prior_config"] == peak.prior_config(spec["profile"], spec["mode"], spec["noise"])
        calls.append(options)
        _write_bank(spec)

    monkeypatch.setattr(peak, "generate_dump", generate)
    peak.generate_bank(source, root, spec["task_id"], workers=2)
    peak.generate_bank(source, root, spec["task_id"], workers=2)
    assert len(calls) == 1 and not calls[0].get("resume", False)
    _write_bank(spec, committed=99)
    peak.generate_bank(source, root, spec["task_id"], workers=2)
    assert len(calls) == 2 and calls[-1]["resume"] is True
    assert [(source / name).read_bytes() for name in ("experiment.json", "winners/winners.json")] == originals


def test_generation_rejects_different_source_generator(source, tmp_path, monkeypatch):
    path = source / "experiment.json"
    manifest = json.loads(path.read_text())
    manifest["generator_source_sha256"] = "1" * 64
    path.write_text(json.dumps(manifest))
    path = source / "winners/winners.json"
    winners = json.loads(path.read_text())
    winners["recipe"] = tuning._training_recipe(tuning.read_manifest(source))
    path.write_text(json.dumps(winners))
    monkeypatch.setattr(peak, "generate_dump", lambda *a, **k: pytest.fail("must not generate"))
    with pytest.raises((ValueError, FileExistsError)):
        peak.generate_bank(source, tmp_path / "peak25", 1, workers=2)
    assert not list((tmp_path / "peak25").rglob("*.h5"))


def test_readiness_checks_all_90_committed_banks_and_is_read_only(source, tmp_path):
    root, specs = peak._initialize(source, tmp_path / "peak25")
    for spec in specs:
        _write_bank(spec)
    before = (root / "experiment.json").read_bytes()
    peak.check_banks(source, root)
    assert (root / "experiment.json").read_bytes() == before
    _write_bank(specs[-1], committed=99)
    with pytest.raises(ValueError):
        peak.check_banks(source, root)
    assert (root / "experiment.json").read_bytes() == before


def test_fixed_winner_scores_only_six_new_banks_and_reuses_all_original_scores(ready, scoring):
    source, root, spec = ready
    before = [(source / name).read_bytes() for name in ("experiment.json", "winners/winners.json")]
    result = peak.evaluate_winner(source, root, 31, device="cpu")
    assert result["format"] == "nano_graph_u_x_noise_peak25_test_v1"
    assert len(scoring) == 6 and not any(own for _, _, own in scoring)
    assert all(Path(dump).is_relative_to(root) for _, dump, _ in scoring)
    assert len(result["test_rows"]) == 20
    assert Counter(row["test_peak_percentile"] for row in result["test_rows"]) == {75: 14, 25: 6}
    new = [row for row in result["test_rows"] if row["test_peak_percentile"] == 25]
    assert {row["test_condition"] for row in new} == set(PROFILES)
    assert all(row["noise"] == 0.5 and row["repetition"] == 1 and row["task_count"] == 3200 for row in new)
    assert result["training_row"]["task_count"] == 80000
    assert peak.evaluate_winner(source, root, 31, device="cpu") == result
    assert len(scoring) == 6
    assert [(source / name).read_bytes() for name in ("experiment.json", "winners/winners.json")] == before


@pytest.mark.parametrize("problem", ["missing", "partial", "wrong_peak"])
def test_invalid_new_bank_stops_before_any_prediction(ready, scoring, problem):
    h5py = pytest.importorskip("h5py")
    source, root, spec = ready
    bank = peak.test_banks(spec)[-1]
    if problem == "missing":
        Path(bank["dump"]).unlink()
    elif problem == "partial":
        _write_bank(bank, committed=99)
    else:
        with h5py.File(bank["dump"], "r+") as stream:
            metadata = json.loads(stream.attrs["metadata_json"])
            metadata["prior_config"]["graph_u_pool_peak_percentile"] = 75
            stream.attrs["metadata_json"] = json.dumps(metadata)
    with pytest.raises((OSError, ValueError, FileNotFoundError)):
        peak.evaluate_winner(source, root, 31, device="cpu")
    assert not scoring


def test_missing_original_reports_are_not_silently_recomputed(ready, scoring):
    source, root, _ = ready
    old = testing.evaluation_spec(source, 31)
    (Path(old["results_directory"]) / "training.json").unlink()
    with pytest.raises(FileNotFoundError):
        peak.evaluate_winner(source, root, 31, device="cpu")
    assert not scoring


def test_summary_refuses_missing_model_evaluations(ready):
    source, root, _ = ready
    with pytest.raises(FileNotFoundError):
        peak.summarize_results(source, root)
    assert not (root / "results/summary.csv").exists()


def test_full_90_winner_results_keep_75_and_25_peaks_and_training_separate(tmp_path, scoring, monkeypatch):
    source = _selection(tmp_path / "source", range(1, 91))
    for task in range(1, 91):
        testing.evaluate_winner(source, task, device="cpu")
    scoring.clear()
    root, specs = peak._initialize(source, tmp_path / "peak25")
    for spec in specs:
        _write_bank(spec)
    frozen = (source / "winners/winners.json").read_bytes()
    for task in range(1, 91):
        peak.evaluate_winner(source, root, task, device="cpu")
    assert len(scoring) == 540 and not any(own for _, _, own in scoring)

    def no_inference(*args, **kwargs):
        raise AssertionError("Summary must only read completed scores")

    monkeypatch.setattr(testing, "evaluate_checkpoint", no_inference)
    result = peak.summarize_results(source, root)
    assert len(result["cells"]) == 360 and len(result["training_cells"]) == 18
    raw = pd.read_csv(root / "results/per_repetition.csv")
    summary = pd.read_csv(root / "results/summary.csv")
    assert len(raw) == 1800 and len(summary) == 360
    assert raw["test_peak_percentile"].value_counts().to_dict() == {75: 1260, 25: 540}
    keys = ["noise", "training_graph_u_mode", "training_condition", "test_graph_u_mode", "test_condition",
            "test_peak_percentile"]
    expected = raw.groupby(keys)[list(METRIC_NAMES)].agg(["mean", "std"])
    expected.columns = [f"{name}_{stat}" for name, stat in expected.columns]
    pd.testing.assert_frame_equal(summary.set_index(keys).sort_index()[expected.columns], expected,
                                  check_exact=False, atol=1e-12, rtol=0)
    own = pd.read_csv(root / "results/training_per_repetition.csv")
    assert len(own) == 90 and own["task_count"].eq(80000).all()
    assert len(pd.read_csv(root / "results/training_summary.csv")) == 18
    assert len(pd.read_csv(root / "results/winners.csv")) == 90
    assert peak.summarize_results(source, root) == result
    assert (source / "winners/winners.json").read_bytes() == frozen


@pytest.mark.parametrize("stage", ["generate", "test"])
def test_preview_is_read_only_and_does_not_require_existing_source(tmp_path, capsys, stage):
    source, root = tmp_path / "source", tmp_path / "new"
    peak.print_plan(source, root, stage=stage, task_id=90, workers=2)
    assert "90" in capsys.readouterr().out
    assert not source.exists() and not root.exists()
