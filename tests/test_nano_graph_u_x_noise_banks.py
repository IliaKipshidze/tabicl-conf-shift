"""Generate every X-noise experiment bank freshly, including zero-noise controls."""

import json
from collections import Counter
from pathlib import Path

import pytest
import torch

from tabicl.nano_graph_u import pool_experiment as pool
from tabicl.nano_graph_u import x_noise_banks as experiment
from tabicl.nano_graph_u.data import NanoPriorDumpLoader, _metadata, generate_dump

TRAIN_PROFILES = {"uniform", "shift", "mixed"}
EXTRA_PROFILES = {"shift_std_0p2", "shift_std_0p1", "shift_std_0p05", "mixed_stronger"}
TEST_PROFILES = TRAIN_PROFILES | EXTRA_PROFILES


def test_bank_plan_has_exact_counts_and_keeps_stronger_profiles_test_only(tmp_path):
    root = tmp_path / "new"
    specs = experiment.bank_specs(root)
    assert len(specs) == 318
    assert len({spec["dump"] for spec in specs}) == 318
    assert [spec["bank_id"] for spec in specs] == list(range(1, 319))
    assert Counter(spec["split"] for spec in specs) == {"train": 90, "validation": 18, "test": 210}
    assert [spec["task_id"] for spec in specs] == list(range(1, 319))
    assert all("reused" not in spec for spec in specs)
    assert Counter(spec["noise"] for spec in specs) == {0: 106, 0.5: 106, 2: 106}
    for noise in (0, 0.5, 2):
        for mode in ("confounding", "covariate"):
            setting = [spec for spec in specs if spec["noise"] == noise and spec["mode"] == mode]
            assert len(setting) == 53
            assert {spec["profile"] for spec in setting if spec["split"] == "train"} == TRAIN_PROFILES
            assert {spec["profile"] for spec in setting if spec["split"] == "validation"} == TRAIN_PROFILES
            assert {spec["profile"] for spec in setting if spec["split"] == "test"} == TEST_PROFILES
    assert not root.exists()


def test_seed_sizes_repetitions_and_output_paths_match_the_existing_protocol(tmp_path):
    root = tmp_path / "new"
    specs = experiment.bank_specs(root)
    for spec in specs:
        split, repetition = spec["split"], spec["repetition"]
        assert spec["steps"] == (2500 if split == "train" else 100)
        if split == "validation":
            assert repetition is None and spec["seed"] == 3001
        else:
            assert repetition in range(1, 6)
            assert spec["seed"] == (1000 if split == "train" else 2000) + repetition
        assert Path(spec["dump"]).is_relative_to(root.resolve())
        assert "b32_r150_f5" in Path(spec["dump"]).name
    groups = {(spec["noise"], spec["mode"], spec["split"], spec["profile"])
              for spec in specs}
    for noise, mode, split, profile in groups:
        records = [spec for spec in specs if (spec["noise"], spec["mode"], spec["split"], spec["profile"])
                   == (noise, mode, split, profile)]
        assert {record["repetition"] for record in records} == (
            {None} if split == "validation" else set(range(1, 6)))


def test_zero_noise_banks_are_fresh_paths_and_keep_original_data_settings(tmp_path):
    root = tmp_path / "new"
    source = tmp_path / "original"
    zero = [spec for spec in experiment.bank_specs(root) if spec["noise"] == 0]
    original = [pool.bank_spec(source, task) for task in range(1, 67)]
    assert len(zero) == 106
    assert not {spec["dump"] for spec in zero}.intersection(spec["dump"] for spec in original)
    previous_by_case = {(spec["mode"], spec["condition"], spec["split"], spec["repetition"]): spec
                        for spec in original}
    for spec in zero:
        if spec["profile"] not in TRAIN_PROFILES:
            continue
        previous = previous_by_case[(spec["mode"], spec["profile"], spec["split"], spec["repetition"])]
        for key in ("mode", "split", "repetition", "seed", "steps"):
            assert spec[key] == previous[key]


@pytest.mark.parametrize("mode", ["confounding", "covariate"])
@pytest.mark.parametrize("noise", [0, 0.5, 2])
def test_original_and_extra_profile_configs_preserve_common_support(mode, noise):
    widths = {"shift": 0.5, "shift_std_0p2": 0.2, "shift_std_0p1": 0.1, "shift_std_0p05": 0.05}
    for profile in TEST_PROFILES:
        config = experiment.prior_config(profile, mode, noise)
        assert config.graph_u_enabled and config.graph_u_structure_mode == "add_root"
        assert config.graph_u_mode == mode and config.graph_u_x_noise_std_fraction == noise
        assert config.graph_u_intervention_mode == "support_pool"
        assert config.graph_u_pool_peak_percentile == 75
        assert (config.graph_u_query_location, config.graph_u_query_scale) == (0, 1)
        assert not config.graph_u_force_gaussian
        assert config.filter_unpredictable_graphs and config.filter_unpredictable_datasets
        if profile in widths:
            assert config.graph_u_pool_sampling == "gaussian"
            assert config.graph_u_pool_std_fraction == widths[profile]
        elif profile == "uniform":
            assert config.graph_u_pool_sampling == "uniform"
        else:
            assert config.graph_u_pool_sampling == "mixed"
            assert config.graph_u_pool_mixed_std_fractions == (
                (0.2, 0.1, 0.05) if profile == "mixed_stronger" else (0.2, 0.5, 1.0))


@pytest.mark.parametrize("noise", [-1, 0.2, 3, True, float("nan")])
def test_experiment_config_rejects_unplanned_noise_levels(noise):
    with pytest.raises(ValueError):
        experiment.prior_config("uniform", "confounding", noise)


@pytest.mark.parametrize("layout", ["root", "repository", "inside_repository"])
def test_new_outputs_cannot_be_root_or_overlap_repository(layout):
    repository = Path(__file__).resolve().parents[1]
    root = {"root": Path(repository.anchor), "repository": repository,
            "inside_repository": repository / "new_banks"}[layout]
    with pytest.raises(ValueError):
        experiment.bank_specs(root)


def _write_bank(spec, *, committed=None, fingerprint=None):
    h5py = pytest.importorskip("h5py")
    metadata = _metadata(
        experiment.prior_config(spec["profile"], spec["mode"], spec["noise"]),
        steps=spec["steps"], batch_size=32, seed=spec["seed"], rows=150, features=5,
        min_train_size=0.3, max_train_size=0.9, n_jobs=1,
    )
    if fingerprint is not None:
        metadata["generator_source_sha256"] = fingerprint
    path = Path(spec["dump"])
    path.parent.mkdir(parents=True, exist_ok=True)
    count = spec["steps"] * 32
    with h5py.File(path, "w") as stream:
        stream.attrs["metadata_json"] = json.dumps(metadata, sort_keys=True)
        stream.attrs["committed_steps"] = spec["steps"] if committed is None else committed
        stream.create_dataset("x", (count, 150, 5), chunks=(32, 150, 5), dtype="f4")
        stream.create_dataset("y", (count, 150), chunks=(32, 150), dtype="i8")
        stream.create_dataset("train_sizes", (count,), chunks=(32,), dtype="i4")
    assert path.stat().st_size < 100_000
    return metadata


@pytest.fixture
def banks(tmp_path):
    root = tmp_path / "new experiment"
    return root, experiment.bank_specs(root)


def test_zero_noise_generation_creates_fresh_bank_skips_complete_and_resumes_partial(
    banks, monkeypatch,
):
    root, specs = banks
    spec = next(spec for spec in specs if spec["task_id"] == 1)
    calls = []

    def generate(path, **options):
        assert Path(path) == Path(spec["dump"])
        assert options["workers"] == 2 and options["n_jobs"] == 1
        assert options["rows"] == 150 and options["features"] == 5
        assert options["steps"] == 2500 and options["batch_size"] == 32
        assert options["prior_config"] == experiment.prior_config("uniform", "confounding", 0)
        calls.append(options)
        _write_bank(spec)

    monkeypatch.setattr(experiment, "generate_dump", generate)
    assert not Path(spec["dump"]).exists()
    experiment.generate_bank(root, 1, workers=2)
    experiment.generate_bank(root, 1, workers=2)
    assert len(calls) == 1 and not calls[0].get("resume", False)
    h5py = pytest.importorskip("h5py")
    with h5py.File(spec["dump"], "r+") as stream:
        stream.attrs["committed_steps"] = 2499
    experiment.generate_bank(root, 1, workers=2)
    assert len(calls) == 2 and calls[1]["resume"] is True
    assert (root / "experiment.json").is_file()


def test_generation_rejects_changed_noise_before_calling_generator(banks, monkeypatch):
    root, specs = banks
    experiment._initialize(root)
    spec = next(spec for spec in specs if spec["task_id"] == 107)
    _write_bank(spec)
    h5py = pytest.importorskip("h5py")
    with h5py.File(spec["dump"], "r+") as stream:
        metadata = json.loads(stream.attrs["metadata_json"])
        metadata["prior_config"]["graph_u_x_noise_std_fraction"] = 2.0
        stream.attrs["metadata_json"] = json.dumps(metadata)
    monkeypatch.setattr(experiment, "generate_dump", lambda *args, **kwargs: pytest.fail("must not generate"))
    with pytest.raises(ValueError):
        experiment.generate_bank(root, 107, workers=2)


@pytest.mark.parametrize("task_id", [0, -1, 319, True, "1"])
def test_invalid_task_ids_fail_without_creating_outputs(tmp_path, task_id):
    root = tmp_path / "invalid"
    with pytest.raises(ValueError):
        experiment.generate_bank(root, task_id, workers=2)
    assert not root.exists()


def test_existing_original_experiment_is_not_adopted_or_overwritten(tmp_path, monkeypatch):
    root = tmp_path / "old experiment"
    root.mkdir()
    old_manifest = json.dumps(pool._recipe())
    path = root / "experiment.json"
    path.write_text(old_manifest)
    monkeypatch.setattr(experiment, "generate_dump", lambda *args, **kwargs: pytest.fail("must not generate"))
    with pytest.raises((FileExistsError, ValueError)):
        experiment.generate_bank(root, 1, workers=2)
    assert path.read_text() == old_manifest
    assert not list(root.rglob("*.h5"))


def test_readiness_check_reports_missing_banks_without_generating(banks, monkeypatch):
    root, _ = banks
    experiment._initialize(root)
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    monkeypatch.setattr(experiment, "generate_dump", lambda *args, **kwargs: pytest.fail("must not generate"))
    with pytest.raises(ValueError, match="318 generation tasks"):
        experiment.check_banks(root)
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == before


def test_readiness_requires_all_fresh_banks_and_their_committed_batches(banks):
    root, specs = banks
    experiment._initialize(root)
    for spec in specs:
        _write_bank(spec)
    manifest_path = root / "experiment.json"
    before = manifest_path.read_bytes()
    manifest = experiment.check_banks(root)
    assert len(manifest["banks"]) == 318
    assert "source_root" not in manifest and "reused_sources" not in manifest
    assert manifest_path.read_bytes() == before
    first = next(spec for spec in specs if spec["task_id"] == 1)
    h5py = pytest.importorskip("h5py")
    with h5py.File(first["dump"], "r+") as stream:
        stream.attrs["committed_steps"] = first["steps"] - 1
    with pytest.raises(ValueError, match="1 generation tasks.*"):
        experiment.check_banks(root)


@pytest.mark.parametrize("mode", ["confounding", "covariate"])
def test_actual_stronger_mixed_noise_banks_generate_with_recorded_profile(tmp_path, mode):
    path = tmp_path / "mixed_stronger.h5"
    config = experiment.prior_config("mixed_stronger", mode, 2)
    generate_dump(path, steps=1, batch_size=2, seed=2001, prior_config=config,
                  rows=64, features=3, workers=1, n_jobs=1)
    loader = NanoPriorDumpLoader(path, batch_size=2)
    assert loader.committed_steps == 1
    stored = loader.metadata["prior_config"]
    assert stored["graph_u_pool_mixed_std_fractions"] == [0.2, 0.1, 0.05]
    assert stored["graph_u_x_noise_std_fraction"] == 2
    assert stored["graph_u_pool_sampling"] == "mixed"
    assert stored["graph_u_mode"] == mode
    batch = next(iter(loader))
    assert batch["x"].shape == (2, 64, 3) and batch["y"].shape == (2, 64)
    assert torch.isfinite(batch["x"]).all()
    assert set(batch["y"].unique().tolist()) == {0, 1}
    assert set(tmp_path.iterdir()) == {path}
