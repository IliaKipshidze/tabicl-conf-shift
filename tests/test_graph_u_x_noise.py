"""X-proxy noise preserves the hidden pool and the original disabled generator."""

import random
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from tabicl.prior._graph_scm import GraphSCM
from tabicl.prior.graph_lib import _dataset as dataset_module
from tabicl.prior.graph_lib import _graph_function as graph_module
from tabicl.prior.graph_lib._base import Context, FeatureSpec
from tabicl.prior.graph_lib._config import PriorConfig
from tabicl.prior.graph_lib._node_function import RandomNodeFunction
from tabicl.prior.graph_lib._x_noise import (
    GraphUXNoiseNodeFunction,
    graph_u_x_noise_seed,
)


def _config(**overrides):
    return PriorConfig(**{
        "graph_u_enabled": True,
        "graph_u_structure_mode": "add_root",
        "graph_u_intervention_mode": "support_pool",
        **overrides,
    })


def _seed(seed=37):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _rng_state():
    return torch.get_rng_state().clone(), np.random.get_state(), random.getstate()


def _assert_same_rng(first, second):
    assert torch.equal(first[0], second[0])
    assert first[1][0] == second[1][0]
    np.testing.assert_array_equal(first[1][1], second[1][1])
    assert first[1][2:] == second[1][2:]
    assert first[2] == second[2]


class _Converter:
    def __init__(self, width=1, categorical=False):
        self.width, self.categorical = width, categorical

    def get_n_features(self):
        return self.width

    def __call__(self, values):
        exported = (values[:, :1] > 0).long() if self.categorical else values
        return values, exported


def _noise_node(n_support, n_rows, fraction=0.5, seed=101):
    context = Context(config=_config(graph_u_x_noise_std_fraction=fraction),
                      fit_n_samples=n_support, total_n_samples=n_rows)
    specs = {"y": FeatureSpec(group="y"), "x": FeatureSpec(group="x")}
    node = GraphUXNoiseNodeFunction(context, specs, noise_seed=seed)
    node.converters_ = {"y": _Converter(), "x": _Converter(width=2)}
    return node


def test_noise_uses_clean_support_scale_and_only_observed_x_coordinates():
    support = torch.tensor([[10., -2., -4., 7.], [20., 2., 4., 9.]], dtype=torch.float64)
    clean = torch.cat([support, torch.tensor([[30., 1e8, -1e8, 11.]], dtype=torch.float64)])
    before = clean.clone()
    node = _noise_node(2, 3, fraction=0.5)
    _seed()
    state = _rng_state()
    actual = node._before_feature_conversion(clean)
    _assert_same_rng(state, _rng_state())
    torch.testing.assert_close(clean, before, rtol=0, atol=0)
    torch.testing.assert_close(actual[:, [0, 3]], clean[:, [0, 3]], rtol=0, atol=0)
    expected_sd = support[:, 1:3].std(dim=0, correction=0) * 0.5
    generator = torch.Generator().manual_seed(101)
    expected = clean[:, 1:3] + expected_sd * torch.randn(3, 2, generator=generator, dtype=clean.dtype)
    torch.testing.assert_close(actual[:, 1:3], expected, rtol=0, atol=0)


def test_query_values_do_not_change_support_noise_or_its_scale():
    support = torch.tensor([[0., -1., -2.], [0., 1., 2.]], dtype=torch.float64)
    first = torch.cat([support, torch.zeros(8, 3, dtype=torch.float64)])
    second = first.clone()
    second[2:, 1:] = 1e12
    first_node, second_node = _noise_node(2, 10), _noise_node(2, 10)
    first_result = first_node._before_feature_conversion(first)
    second_result = second_node._before_feature_conversion(second)
    torch.testing.assert_close(first_result[:2], second_result[:2], rtol=0, atol=0)
    torch.testing.assert_close(first_node.graph_u_x_noise_std_, second_node.graph_u_x_noise_std_, rtol=0, atol=0)
    # Repeated query parent values receive independent noise, not one offset per task.
    assert torch.unique(first_result[2:, 1]).numel() == 8


def test_noise_residuals_follow_zero_mean_gaussian_with_requested_scale():
    n = 40000
    clean = torch.tensor([[0., -1., -2.], [0., 1., 2.]], dtype=torch.float64).repeat(n // 2, 1)
    node = _noise_node(n // 2, n, fraction=0.75)
    residual = node._before_feature_conversion(clean)[:, 1:3] - clean[:, 1:3]
    standardized = residual / torch.tensor([0.75, 1.5], dtype=clean.dtype)
    torch.testing.assert_close(standardized.mean(0), torch.zeros(2, dtype=clean.dtype), rtol=0, atol=0.02)
    torch.testing.assert_close(standardized.std(0, correction=0), torch.ones(2, dtype=clean.dtype), rtol=0, atol=0.02)
    assert ((standardized > -1) & (standardized < 1)).double().mean().item() == pytest.approx(0.6827, abs=0.01)


def test_constant_support_coordinates_receive_no_artificial_signal():
    clean = torch.tensor([[0., 5., -2.], [1., 5., -2.], [2., 100., -50.]])
    node = _noise_node(2, 3)
    actual = node._before_feature_conversion(clean)
    torch.testing.assert_close(actual, clean, rtol=0, atol=0)


def test_noise_seed_is_reproducible_distinct_and_does_not_consume_global_rng():
    _seed()
    context = Context(config=_config(graph_u_x_noise_std_fraction=0.5), seed=11)
    state = _rng_state()
    first = graph_u_x_noise_seed(context, 1)
    assert graph_u_x_noise_seed(context, 1) == first
    assert graph_u_x_noise_seed(context, 2) != first
    assert graph_u_x_noise_seed(Context(config=context.config, seed=12), 1) != first
    _assert_same_rng(state, _rng_state())
    torch.rand(1)
    assert graph_u_x_noise_seed(context, 1) != first


def _toy_graph(monkeypatch, fraction, *, categorical=False, extra_x=False):
    class Source:
        def sample(self, n_samples, n_features, **kwargs):
            return torch.linspace(-2, 2, n_samples)[:, None].expand(-1, n_features).clone()

    def fit(self, parents, n_samples):
        self.n_features_ = max(1, len(self.feature_specs))
        self.converters_ = {
            name: _Converter(categorical=categorical and spec.group == "x")
            for name, spec in self.feature_specs.items()
        }
        self.random_points_ = Source()
        self.random_func_ = lambda values: torch.cat(
            [sum(value[:, :1] for value in values) + column + 1
             for column in range(self.n_features_)], dim=1)

    monkeypatch.setattr(RandomNodeFunction, "_fit", fit)
    config = _config(graph_u_x_noise_std_fraction=fraction,
                     use_node_feature_importance=False, use_node_l2_norm=False,
                     use_node_importance=False)
    _seed()
    graph = graph_module.RandomGraphFunction(
        Context(config=config, seed=4),
        dag=[[], [0], [0], [1], [1]],
        node_feature_specs=[{}, {"x": FeatureSpec(group="x"), "same_node_y": FeatureSpec(group="y")},
                            {"y": FeatureSpec(group="y"),
                             **({"another_x": FeatureSpec(group="x")} if extra_x else {})},
                            {"descendant": FeatureSpec(group="x")},
                            {"downstream_y": FeatureSpec(group="y")}],
        graph_u_node_idx=0, n_train=4,
    )
    return graph, graph(16), _rng_state()


def test_graph_noise_preserves_u_and_sibling_y_but_propagates_through_x(monkeypatch):
    captured = []
    actual = graph_module.resample_graph_u_pool

    def capture(*args, **kwargs):
        result = actual(*args, **kwargs)
        captured.append(result[0].clone())
        return result

    monkeypatch.setattr(graph_module, "resample_graph_u_pool", capture)
    _, clean, clean_rng = _toy_graph(monkeypatch, 0)
    noisy_graph, noisy, noisy_rng = _toy_graph(monkeypatch, 0.75)
    torch.testing.assert_close(captured[0], captured[1], rtol=0, atol=0)
    matches = (captured[1][4:, None] == captured[1][None, :4]).all(-1)
    assert matches.any(1).all()
    assert not torch.equal(clean["x"], noisy["x"])
    for name in ("y", "same_node_y"):
        torch.testing.assert_close(clean[name], noisy[name], rtol=0, atol=0)
    torch.testing.assert_close(noisy["descendant"], noisy["x"] + 1, rtol=0, atol=0)
    torch.testing.assert_close(noisy["downstream_y"], noisy["x"] + 1, rtol=0, atol=0)
    assert isinstance(noisy_graph.nodes_[1], GraphUXNoiseNodeFunction)
    assert not isinstance(noisy_graph.nodes_[2], GraphUXNoiseNodeFunction)
    assert not isinstance(noisy_graph.nodes_[3], GraphUXNoiseNodeFunction)
    _assert_same_rng(clean_rng, noisy_rng)


def test_all_direct_u_x_children_are_noised_even_on_a_y_producing_node(monkeypatch):
    _, clean, _ = _toy_graph(monkeypatch, 0, extra_x=True)
    graph, noisy, _ = _toy_graph(monkeypatch, 0.75, extra_x=True)
    assert isinstance(graph.nodes_[1], GraphUXNoiseNodeFunction)
    assert isinstance(graph.nodes_[2], GraphUXNoiseNodeFunction)
    for name in ("x", "another_x"):
        assert not torch.equal(clean[name], noisy[name])
    for name in ("y", "same_node_y"):
        torch.testing.assert_close(clean[name], noisy[name], rtol=0, atol=0)


def test_noise_happens_before_categorical_conversion(monkeypatch):
    graph, features, _ = _toy_graph(monkeypatch, 3, categorical=True)
    assert isinstance(graph.nodes_[1], GraphUXNoiseNodeFunction)
    assert features["x"].dtype == torch.long
    assert set(features["x"].flatten().tolist()) == {0, 1}
    torch.testing.assert_close(features["descendant"], (features["downstream_y"] > 0).long())


@pytest.fixture(scope="module")
def original_graph_class():
    """Use the committed pre-noise implementation as an independent regression reference."""
    root = Path(__file__).resolve().parents[1]
    namespace = {"__name__": "tabicl.prior.graph_lib._pre_x_noise_node"}
    try:
        node_source = subprocess.check_output(
            ["git", "show", "13beb66:src/tabicl/prior/graph_lib/_node_function.py"], cwd=root)
        graph_source = subprocess.check_output(
            ["git", "show", "13beb66:src/tabicl/prior/graph_lib/_graph_function.py"], cwd=root)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("Pre-noise Git reference unavailable in this source distribution")
    exec(compile(node_source, "pre_x_noise_node_function.py", "exec"), namespace)  # noqa: S102 -- pinned repository source
    old_node = namespace["RandomNodeFunction"]
    namespace = {"__name__": "tabicl.prior.graph_lib._pre_x_noise_graph"}
    exec(compile(graph_source, "pre_x_noise_graph_function.py", "exec"), namespace)  # noqa: S102 -- pinned repository source
    namespace["RandomNodeFunction"] = old_node
    return namespace["RandomGraphFunction"]


def _generate(config, seed=37, regression=True):
    _seed(seed)
    scm = GraphSCM(regression=regression, seq_len=32, train_size=20,
                   num_features=4, max_features=4, config=config)
    x, y = scm()
    return x, y, scm.metadata_, _rng_state()


@pytest.mark.parametrize("mode", ["confounding", "covariate"])
@pytest.mark.parametrize("intervention", ["affine", "support_pool"])
@pytest.mark.parametrize("family", ["lin", "mlp", "tree", "prod", "default"])
def test_disabled_generation_matches_committed_original_exactly(
    monkeypatch, original_graph_class, mode, intervention, family
):
    config = _config(graph_u_mode=mode, graph_u_intervention_mode=intervention,
                     graph_u_query_location=2, graph_u_query_scale=1.5,
                     min_n_nodes=3, max_n_nodes=5, fct_types=family)
    with monkeypatch.context() as legacy:
        legacy.setattr(dataset_module, "RandomGraphFunction", original_graph_class)
        original = _generate(config, regression=family != "default")
    current = _generate(config, regression=family != "default")
    torch.testing.assert_close(original[0], current[0], rtol=0, atol=0)
    torch.testing.assert_close(original[1], current[1], rtol=0, atol=0)
    assert original[2] == current[2]
    _assert_same_rng(original[3], current[3])


@pytest.mark.parametrize("mode", ["confounding", "covariate"])
def test_real_noisy_scm_preserves_support_between_uniform_and_shifted_pool(mode):
    common = {"graph_u_mode": mode, "graph_u_x_noise_std_fraction": 0.75,
              "min_n_nodes": 3, "max_n_nodes": 5, "fct_types": "lin"}
    uniform = _generate(_config(**common, graph_u_pool_sampling="uniform"))
    shifted = _generate(_config(**common, graph_u_pool_sampling="gaussian"))
    torch.testing.assert_close(uniform[0][:20], shifted[0][:20], rtol=0, atol=0)
    torch.testing.assert_close(uniform[1][:20], shifted[1][:20], rtol=0, atol=0)
    assert uniform[2]["graph"] == shifted[2]["graph"]


def test_real_noisy_scm_repeats_and_changes_across_task_seeds():
    config = _config(graph_u_x_noise_std_fraction=0.75,
                     min_n_nodes=3, max_n_nodes=5, fct_types="lin")
    first, repeated, different = _generate(config), _generate(config), _generate(config, seed=38)
    torch.testing.assert_close(first[0], repeated[0], rtol=0, atol=0)
    torch.testing.assert_close(first[1], repeated[1], rtol=0, atol=0)
    assert not torch.equal(first[0], different[0])
    _assert_same_rng(first[3], repeated[3])
