"""Configurable common-support mixture widths preserve the historical recipe."""

import argparse
import json
import subprocess
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from tabicl.evaluation._graph_u import (
    CheckpointDescriptor,
    build_prior_config,
    parse_condition,
    prior_reconstruction_details,
    resolve_conditions,
)
from tabicl.nano_graph_u import __main__ as cli
from tabicl.nano_graph_u._settings import experiment_prior_config
from tabicl.nano_graph_u.data import _metadata
from tabicl.nano_graph_u.tune import _validate_metadata
from tabicl.prior.graph_lib import _pool
from tabicl.prior.graph_lib._config import (
    GRAPH_U_POOL_MIXED_STD_FRACTIONS,
    PriorConfig,
    serialize_prior_config,
)
from tabicl.train._checkpoint import (
    checkpoint_training_metadata,
    get_matched_graph_u_config,
)

FIELD = "graph_u_pool_mixed_std_fractions"
CUSTOM = (0.2, 0.1, 0.05)


def _config(**kwargs):
    return PriorConfig(graph_u_enabled=True, graph_u_structure_mode="add_root",
                       graph_u_intervention_mode="support_pool", graph_u_pool_sampling="mixed",
                       **kwargs)


@pytest.mark.parametrize("value", [None, "0.2,0.1,0.05", [], [1, 2], [1, 2, 3, 4],
                                   [True, 1, 2], ["0.1", 1, 2], [0, 1, 2], [-1, 1, 2],
                                   [float("nan"), 1, 2], [float("inf"), 1, 2]])
def test_invalid_mixture_widths_are_rejected(value):
    with pytest.raises(ValueError, match=FIELD):
        _config(**{FIELD: value})


def test_custom_widths_serialize_and_restore_without_changing_default_schema():
    default = _config()
    assert default.graph_u_pool_mixed_std_fractions == GRAPH_U_POOL_MIXED_STD_FRACTIONS
    assert FIELD not in serialize_prior_config(default)
    custom = _config(**{FIELD: list(CUSTOM)})
    assert custom.graph_u_pool_mixed_std_fractions == CUSTOM
    raw = json.loads(json.dumps(serialize_prior_config(custom)))
    assert raw[FIELD] == list(CUSTOM)
    assert PriorConfig(**raw) == custom


def test_both_cli_entrypoints_forward_custom_mixture_widths(monkeypatch, tmp_path):
    parser = argparse.ArgumentParser()
    PriorConfig.add_args_to_parser(parser)
    args = parser.parse_args([f"--{FIELD}", "0.2", "0.1", "0.05"])
    assert PriorConfig.from_args(args).graph_u_pool_mixed_std_fractions == CUSTOM
    delattr(args, FIELD)
    assert PriorConfig.from_args(args).graph_u_pool_mixed_std_fractions == GRAPH_U_POOL_MIXED_STD_FRACTIONS
    calls = []
    monkeypatch.setattr(cli, "generate_dump", lambda *args, **kwargs: calls.append(kwargs))
    cli.main(["generate", "--dump", str(tmp_path / "unused.h5"), "--intervention-mode", "support_pool",
              "--pool-sampling", "mixed", "--pool-mixed-std-fractions", "0.2", "0.1", "0.05"])
    assert calls[0]["prior_config"].graph_u_pool_mixed_std_fractions == CUSTOM


@pytest.mark.parametrize("component", range(4))
def test_custom_mixed_task_uses_exactly_one_of_four_equal_probability_profiles(monkeypatch, component):
    support = torch.tensor([[2., 3.], [-1., 4.], [8., 7.], [0., 1.], [9., -3.]])
    probabilities, choices = [], []
    actual = torch.multinomial

    def choose(high, size, **kwargs):
        choices.append((high, size))
        return torch.tensor(component, **kwargs)

    def capture(weights, count, replacement):
        probabilities.append(weights.clone())
        return actual(weights, count, replacement)

    monkeypatch.setattr(torch, "randint", choose)
    monkeypatch.setattr(torch, "multinomial", capture)
    values, metadata = _pool.resample_graph_u_pool(support, 37, _config(**{FIELD: CUSTOM}))
    assert choices == [(4, ())] and len(probabilities) == 1
    width = None if component == 0 else CUSTOM[component - 1]
    expected = np.full(5, 0.2) if width is None else np.exp(-0.5 * ((np.arange(5) - 3) / (5 * width)) ** 2)
    expected /= expected.sum()
    np.testing.assert_allclose(probabilities[0].numpy(), expected, rtol=1e-12)
    assert torch.equal(values[:5], support)
    assert (values[5:, None] == support[None]).all(-1).any(-1).all()
    assert metadata[FIELD] == list(CUSTOM)
    assert metadata["graph_u_pool_realized_std_fraction"] == width


def test_default_mixed_values_metadata_and_rng_match_committed_original():
    root = Path(__file__).resolve().parents[1]
    try:
        source = subprocess.check_output(
            ["git", "show", "ae2bff3:src/tabicl/prior/graph_lib/_pool.py"], cwd=root)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("Committed reference requires Git history")
    namespace = {"__name__": "tabicl.prior.graph_lib._legacy_mixed"}
    # Execute only a pinned local commit as an independent regression reference.
    exec(compile(source, "legacy_mixed.py", "exec"), namespace)  # noqa: S102
    support, config = torch.arange(24, dtype=torch.float32).reshape(8, 3), _config()
    torch.manual_seed(139)
    old = [namespace["resample_graph_u_pool"](support, 11, config) for _ in range(12)]
    old_state = torch.get_rng_state()
    torch.manual_seed(139)
    new = [_pool.resample_graph_u_pool(support, 11, config) for _ in range(12)]
    for (old_values, old_metadata), (new_values, new_metadata) in zip(old, new):
        assert torch.equal(old_values, new_values)
        assert old_metadata == new_metadata
        assert FIELD not in new_metadata
    assert torch.equal(old_state, torch.get_rng_state())


def test_checkpoint_and_matched_evaluation_keep_custom_widths(tmp_path):
    config = _config(**{FIELD: CUSTOM})
    payload = checkpoint_training_metadata({"prior_type": "graph_scm"}, asdict(config))
    original = deepcopy(payload)
    reference = CheckpointDescriptor(
        path=tmp_path / "model.ckpt", label="model", task_type="classification",
        model_config={"max_classes": 2}, training_config=payload["training_config"],
        prior_config=payload["prior_config"], curr_step=2500, size_bytes=1, sha256="a" * 64,
    )
    matched = get_matched_graph_u_config(payload)
    assert matched[FIELD] == list(CUSTOM)
    for name in ("matched", "identity"):
        condition = resolve_conditions([parse_condition(name)], reference)[0]
        restored = build_prior_config(reference, condition)
        assert restored.graph_u_pool_mixed_std_fractions == CUSTOM
        assert condition.as_dict()[FIELD] == list(CUSTOM)
    assert prior_reconstruction_details(reference)["complete"] is True
    assert payload == original


def test_legacy_nano_bank_defaults_do_not_hide_custom_widths():
    metadata = _metadata(experiment_prior_config("shift", "confounding"), steps=2500,
                         batch_size=32, seed=1001, rows=150, features=5,
                         min_train_size=0.3, max_train_size=0.9, n_jobs=1)
    assert FIELD not in metadata["prior_config"]
    original = deepcopy(metadata)
    assert _validate_metadata(metadata, "shift", "train", 1) == 2500
    assert metadata == original
    metadata["prior_config"][FIELD] = list(CUSTOM)
    with pytest.raises(ValueError, match="prior_config"):
        _validate_metadata(metadata, "shift", "train", 1)
