"""Independent per-task tree fits and support/query metric separation."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from tabicl.nano_graph_u import _boosting as boosting


def _task():
    x = np.arange(36, dtype=np.float32).reshape(12, 3)
    y = np.array([0, 1] * 6, dtype=np.int64)
    return x, y


@pytest.mark.parametrize("algorithm", boosting.ALGORITHMS)
def test_candidate_configs_are_distinct_reproducible_and_bounded(algorithm):
    np.random.seed(51)
    before = np.random.get_state()
    configs = boosting.candidate_configs(algorithm)
    after = np.random.get_state()
    assert len(configs) == len({json.dumps(c, sort_keys=True) for c in configs}) == 20
    assert configs == boosting.candidate_configs(algorithm)
    assert configs != boosting.candidate_configs(algorithm, seed=1)
    assert np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    for config in configs:
        assert set(config) == set(boosting._GRIDS[algorithm])
        assert all(
            value in boosting._GRIDS[algorithm][name] for name, value in config.items()
        )


@pytest.mark.parametrize("count", [0, -1, True, 1.5, 1000])
def test_invalid_candidate_counts_rejected(count):
    with pytest.raises(ValueError, match="count"):
        boosting.candidate_configs("catboost", count=count)


@pytest.mark.parametrize("seed", [-1, 2**32, True, "42"])
def test_invalid_seeds_rejected(seed):
    with pytest.raises(ValueError, match="seed"):
        boosting.candidate_configs("catboost", seed=seed)


def test_unknown_algorithm_rejected_before_importing_optional_packages():
    with pytest.raises(ValueError, match="algorithm"):
        boosting.candidate_configs("unknown")
    with pytest.raises(ValueError, match="algorithm"):
        boosting.make_model("unknown", {}, 0)


@pytest.mark.parametrize("algorithm", boosting.ALGORITHMS)
def test_models_are_cpu_single_threaded_and_cannot_override_protocol(
    monkeypatch, algorithm
):
    captured = []

    def constructor(**options):
        captured.append(options)
        return options

    module = SimpleNamespace(
        **{
            "CatBoostClassifier"
            if algorithm == "catboost"
            else "XGBClassifier": constructor
        }
    )
    monkeypatch.setitem(sys.modules, algorithm, module)
    params = boosting.candidate_configs(algorithm)[0]
    boosting.make_model(algorithm, params, 42)
    options = captured[0]
    if algorithm == "catboost":
        assert options["task_type"] == "CPU" and options["thread_count"] == 1
        assert options["allow_writing_files"] is False and options["verbose"] is False
        assert options["random_seed"] == 42 and options["loss_function"] == "Logloss"
    else:
        assert options["device"] == "cpu" and options["n_jobs"] == 1
        assert (
            options["tree_method"] == "hist"
            and options["objective"] == "binary:logistic"
        )
        assert options["random_state"] == 42
    assert "early_stopping_rounds" not in options and "eval_set" not in options
    with pytest.raises(ValueError, match="parameters"):
        boosting.make_model(algorithm, {**params, "n_jobs": 8}, 42)


def test_each_fit_uses_only_support_labels_and_a_fresh_model(monkeypatch):
    x, y = _task()
    original_x, original_y = x.copy(), y.copy()
    fitted, predicted, created = [], [], []
    positive = np.array([0.1, 0.9] * 4 + [0.8, 0.2] * 2)

    class Model:
        # Reverse column order to verify that positive-class scores are located by classes_.
        classes_ = np.array([1, 0])

        def fit(self, features, labels):
            fitted.append((features.copy(), labels.copy()))

        def predict_proba(self, features, **options):
            assert options == {"thread_count": 1}
            predicted.append(features.copy())
            return np.column_stack((positive, 1 - positive))

    def factory(*_args):
        model = Model()
        created.append(model)
        return model

    monkeypatch.setattr(boosting, "make_model", factory)
    first = boosting.fit_task("catboost", {}, x, y, 8, 42)
    second = boosting.fit_task("catboost", {}, x, y, 8, 42)
    assert created[0] is not created[1]
    assert first == second
    assert np.array_equal(fitted[0][0], x[:8]) and np.array_equal(fitted[0][1], y[:8])
    assert np.array_equal(predicted[0], x)
    assert first["support_roc_auc"] == 1 and first["query_roc_auc"] == 0
    assert first["support_accuracy"] == 1 and first["query_accuracy"] == 0
    assert (first["support_rows"], first["query_rows"]) == (8, 4)
    assert set(first) == {"support_rows", "query_rows"} | {
        f"{part}_{metric}"
        for part in ("support", "query")
        for metric in boosting.METRIC_NAMES
    }
    assert np.array_equal(x, original_x) and np.array_equal(y, original_y)


@pytest.mark.parametrize(
    "corruption",
    [
        "nan_x",
        "complex_x",
        "shape_x",
        "shape_y",
        "binary_y",
        "support_class",
        "query_class",
        "boundary",
    ],
)
def test_bad_tasks_fail_before_constructing_a_model(monkeypatch, corruption):
    x, y = _task()
    split = 8
    if corruption == "nan_x":
        x[0, 0] = np.nan
    elif corruption == "complex_x":
        x = x.astype(complex)
    elif corruption == "shape_x":
        x = x[:, 0]
    elif corruption == "shape_y":
        y = y[:, None]
    elif corruption == "binary_y":
        y[0] = 2
    elif corruption == "support_class":
        y[:split] = 0
    elif corruption == "query_class":
        y[split:] = 0
    else:
        split = True

    def forbidden(*_args):
        pytest.fail("Invalid task must fail before model construction")

    monkeypatch.setattr(boosting, "make_model", forbidden)
    with pytest.raises(ValueError):
        boosting.fit_task("catboost", {}, x, y, split, 42)


@pytest.mark.parametrize("corruption", ["shape", "nan", "range", "sum", "classes"])
def test_invalid_probabilities_are_rejected(monkeypatch, corruption):
    x, y = _task()
    probabilities = np.tile([0.4, 0.6], (12, 1))
    classes = [0, 1]
    if corruption == "shape":
        probabilities = probabilities[:, :1]
    elif corruption == "nan":
        probabilities[0, 0] = np.nan
    elif corruption == "range":
        probabilities[0] = [-0.1, 1.1]
    elif corruption == "sum":
        probabilities[0] = [0.4, 0.4]
    else:
        classes = [0, 2]
    model = SimpleNamespace(
        classes_=np.asarray(classes),
        fit=lambda *_args: None,
        predict_proba=lambda _features: probabilities,
    )
    monkeypatch.setattr(boosting, "make_model", lambda *_args: model)
    with pytest.raises(ValueError):
        boosting.fit_task("xgboost", {}, x, y, 8, 42)


@pytest.mark.parametrize("algorithm", boosting.ALGORITHMS)
def test_real_cpu_baseline_is_reproducible_and_scores_both_partitions(algorithm):
    pytest.importorskip(algorithm)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 5)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int64)
    params = boosting.candidate_configs(algorithm)[0]
    params["iterations" if algorithm == "catboost" else "n_estimators"] = 12
    first = boosting.fit_task(algorithm, params, x, y, 50, 42)
    second = boosting.fit_task(algorithm, params, x, y, 50, 42)
    assert first == second
    assert first["support_roc_auc"] > 0.8 and first["query_roc_auc"] > 0.8
    assert all(np.isfinite(value) for value in first.values())
    prediction_options = {"thread_count": 1} if algorithm == "catboost" else {}
    predicted = (
        boosting.make_model(algorithm, params, 42)
        .fit(x[:50], y[:50])
        .predict_proba(x[50:], **prediction_options)[:, 1]
    )
    assert first["query_roc_auc"] == pytest.approx(roc_auc_score(y[50:], predicted))


def test_package_versions_records_all_dependencies_and_explains_missing(monkeypatch):
    monkeypatch.setattr(boosting, "version", lambda package: "1.2.3")
    assert boosting.package_versions() == dict.fromkeys(
        ("catboost", "xgboost", "scikit-learn", "numpy", "h5py"), "1.2.3"
    )

    def missing(package):
        if package == "catboost":
            raise boosting.PackageNotFoundError(package)
        return "1.2.3"

    monkeypatch.setattr(boosting, "version", missing)
    with pytest.raises(ImportError, match="catboost.*baselines"):
        boosting.package_versions()
