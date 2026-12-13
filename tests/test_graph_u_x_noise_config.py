"""Optional X noise has explicit metadata and preserves historical zero-noise priors."""

import argparse
from copy import deepcopy
from dataclasses import asdict

import pytest

from tabicl.evaluation._graph_u import (
    CheckpointDescriptor,
    build_prior_config,
    parse_condition,
    prior_reconstruction_details,
    resolve_conditions,
)
from tabicl.nano_graph_u._settings import experiment_prior_config
from tabicl.nano_graph_u.data import _metadata
from tabicl.nano_graph_u.tune import _validate_metadata
from tabicl.prior.graph_lib._config import PriorConfig, serialize_prior_config
from tabicl.train._checkpoint import (
    checkpoint_training_metadata,
    get_matched_graph_u_config,
)

FIELD = "graph_u_x_noise_std_fraction"


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), -float("inf"), True, False, "0.5", None])
def test_noise_level_rejects_invalid_values(value):
    with pytest.raises(ValueError, match=FIELD):
        PriorConfig(graph_u_enabled=True, **{FIELD: value})


def test_positive_noise_requires_a_selected_graph_u():
    assert PriorConfig().graph_u_x_noise_std_fraction == 0.0
    with pytest.raises(ValueError, match="requires graph_u_enabled=True"):
        PriorConfig(**{FIELD: 0.5})


@pytest.mark.parametrize("intervention", ["affine", "support_pool"])
@pytest.mark.parametrize("structure,mode", [("reject", "confounding"), ("add_root", "confounding"), ("add_root", "covariate")])
def test_noise_control_is_available_for_existing_graph_u_modes(intervention, structure, mode):
    config = PriorConfig(graph_u_enabled=True, graph_u_structure_mode=structure,
                         graph_u_mode=mode, graph_u_intervention_mode=intervention,
                         **{FIELD: 0.5})
    assert config.graph_u_x_noise_std_fraction == 0.5


def test_shared_cli_round_trips_noise_and_accepts_legacy_argument_namespace():
    parser = argparse.ArgumentParser()
    PriorConfig.add_args_to_parser(parser)
    args = parser.parse_args(["--graph_u_enabled", "True", f"--{FIELD}", "2"])
    assert PriorConfig.from_args(args).graph_u_x_noise_std_fraction == 2.0
    delattr(args, FIELD)
    assert PriorConfig.from_args(args).graph_u_x_noise_std_fraction == 0.0


def test_serialization_preserves_default_schema_and_records_enabled_noise():
    config = PriorConfig(graph_u_enabled=True)
    stored = serialize_prior_config(config)
    assert PriorConfig(**stored) == config
    assert FIELD not in stored
    assert "graph_u_pool_mixed_std_fractions" not in stored
    assert serialize_prior_config(PriorConfig(graph_u_enabled=True, **{FIELD: 0.5}))[FIELD] == 0.5
    assert asdict(config)[FIELD] == 0.0


def _reference(tmp_path, intervention, mode="confounding", noise=0.5):
    config = PriorConfig(graph_u_enabled=True, graph_u_structure_mode="add_root",
                         graph_u_mode=mode, graph_u_intervention_mode=intervention,
                         **{FIELD: noise})
    payload = checkpoint_training_metadata({"prior_type": "graph_scm"}, asdict(config))
    descriptor = CheckpointDescriptor(
        path=tmp_path / "model.ckpt", label="model", task_type="classification",
        model_config={"max_classes": 2}, training_config=payload["training_config"],
        prior_config=payload["prior_config"], curr_step=2500, size_bytes=100,
        sha256="0" * 64,
    )
    return config, payload, descriptor


@pytest.mark.parametrize("intervention", ["affine", "support_pool"])
@pytest.mark.parametrize("mode", ["confounding", "covariate"])
def test_matched_and_identity_reconstruct_noise_but_ordinary_disables_it(tmp_path, intervention, mode):
    config, payload, reference = _reference(tmp_path, intervention, mode)
    original = deepcopy(payload)
    assert get_matched_graph_u_config(payload)[FIELD] == 0.5
    specs = [parse_condition(value) for value in ("matched", "identity", "ordinary", "custom:4:2")]
    conditions = resolve_conditions(specs, reference)
    matched, identity, ordinary, custom = [build_prior_config(reference, value) for value in conditions]
    assert asdict(matched) == asdict(config)
    assert identity.graph_u_x_noise_std_fraction == custom.graph_u_x_noise_std_fraction == 0.5
    assert identity.graph_u_query_location == 0 and identity.graph_u_query_scale == 1
    assert ordinary.graph_u_enabled is False and ordinary.graph_u_x_noise_std_fraction == 0.0
    assert conditions[0].as_dict()[FIELD] == 0.5
    assert conditions[1].as_dict()[FIELD] == 0.5
    assert FIELD not in conditions[2].as_dict()
    assert payload == original


def test_legacy_checkpoint_keeps_matched_representation_and_raw_metadata(tmp_path):
    config, payload, reference = _reference(tmp_path, "support_pool", noise=0)
    del payload["prior_config"][FIELD]
    original = deepcopy(payload)
    assert FIELD not in get_matched_graph_u_config(payload)
    assert prior_reconstruction_details(reference)["complete"] is True
    condition = resolve_conditions([parse_condition("matched")], reference)[0]
    assert asdict(build_prior_config(reference, condition)) == asdict(config)
    assert payload == original


def test_old_nano_bank_is_accepted_without_rewriting_and_noisy_bank_is_distinct():
    metadata = _metadata(
        experiment_prior_config("shift", "confounding"), steps=2500,
        batch_size=32, seed=1001, rows=150, features=5,
        min_train_size=0.3, max_train_size=0.9, n_jobs=1,
    )
    metadata["prior_config"].pop(FIELD, None)
    original = deepcopy(metadata)
    assert _validate_metadata(metadata, "shift", "train", 1) == 2500
    assert metadata == original
    metadata["prior_config"][FIELD] = 0.5
    with pytest.raises(ValueError, match="prior_config"):
        _validate_metadata(metadata, "shift", "train", 1)
