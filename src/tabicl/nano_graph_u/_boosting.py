"""CPU tree baselines fitted independently on each task's support rows."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from itertools import product
from numbers import Integral

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

ALGORITHMS = ("catboost", "xgboost")
METRIC_NAMES = ("roc_auc", "accuracy", "balanced_accuracy", "macro_f1", "nll", "brier")
_GRIDS = {
    "catboost": {
        "depth": (2, 4, 6),
        "learning_rate": (0.01, 0.03, 0.1, 0.3),
        "iterations": (100, 300, 1000),
        "l2_leaf_reg": (0.1, 1, 3, 10),
    },
    "xgboost": {
        "max_depth": (2, 4, 6),
        "learning_rate": (0.01, 0.03, 0.1, 0.3),
        "n_estimators": (100, 300, 1000),
        "reg_lambda": (0.1, 1, 3, 10),
        "min_child_weight": (0.1, 1, 3),
    },
}
_INSTALL_MESSAGE = "Install the tree baseline dependencies with: python -m pip install -e '.[baselines]'"


def _algorithm(algorithm: str) -> None:
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}")


def _seed(seed: int) -> int:
    if (
        isinstance(seed, bool)
        or not isinstance(seed, Integral)
        or not 0 <= seed < 2**32
    ):
        raise ValueError("seed must be an integer from 0 to 2**32 - 1")
    return int(seed)


def candidate_configs(algorithm: str, count: int = 20, seed: int = 0) -> list[dict]:
    """Draw distinct configurations without consuming global random state."""
    _algorithm(algorithm)
    grid = _GRIDS[algorithm]
    candidates = [dict(zip(grid, values)) for values in product(*grid.values())]
    if (
        isinstance(count, bool)
        or not isinstance(count, Integral)
        or not 1 <= count <= len(candidates)
    ):
        raise ValueError(f"count must be an integer from 1 to {len(candidates)}")
    indices = np.random.default_rng(_seed(seed)).choice(
        len(candidates), size=int(count), replace=False
    )
    return [candidates[int(index)] for index in indices]


def package_versions() -> dict[str, str]:
    """Pin the installed numerical libraries in the experiment manifest."""
    versions, missing = {}, []
    for package in ("catboost", "xgboost", "scikit-learn", "numpy", "h5py"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            missing.append(package)
    if missing:
        raise ImportError(
            f"Missing tree baseline dependencies: {', '.join(missing)}. {_INSTALL_MESSAGE}"
        )
    return versions


def make_model(algorithm: str, parameters: dict, seed: int):
    """Construct a fresh binary classifier with one CPU thread and fixed seed."""
    _algorithm(algorithm)
    seed = _seed(seed)
    if not isinstance(parameters, dict) or set(parameters) != set(_GRIDS[algorithm]):
        raise ValueError(f"parameters must contain exactly {tuple(_GRIDS[algorithm])}")
    try:
        if algorithm == "catboost":
            from catboost import CatBoostClassifier

            return CatBoostClassifier(
                **parameters,
                task_type="CPU",
                thread_count=1,
                random_seed=seed,
                loss_function="Logloss",
                verbose=False,
                allow_writing_files=False,
            )
        from xgboost import XGBClassifier

        return XGBClassifier(
            **parameters,
            device="cpu",
            tree_method="hist",
            n_jobs=1,
            random_state=seed,
            objective="binary:logistic",
            eval_metric="logloss",
            verbosity=0,
        )
    except ImportError as exc:
        raise ImportError(f"Cannot import {algorithm}. {_INSTALL_MESSAGE}") from exc


def _metrics(target: np.ndarray, positive: np.ndarray) -> dict[str, float]:
    prediction = (positive > 0.5).astype(np.int64)
    clipped = np.clip(positive, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)
    return {
        "roc_auc": float(roc_auc_score(target, positive)),
        "accuracy": float(np.mean(prediction == target)),
        "balanced_accuracy": float(balanced_accuracy_score(target, prediction)),
        "macro_f1": float(
            f1_score(target, prediction, average="macro", zero_division=0)
        ),
        "nll": float(
            -np.mean(target * np.log(clipped) + (1 - target) * np.log1p(-clipped))
        ),
        "brier": float(np.mean((positive - target) ** 2)),
    }


def fit_task(algorithm: str, parameters: dict, x, y, n_support: int, seed: int) -> dict:
    """Fit only support labels, then score support and query rows separately.

    Feature values are used as stored in the bank. Query labels are used only
    after prediction, for metrics; they never enter fitting or early stopping.
    """
    _algorithm(algorithm)
    x, y = np.asarray(x), np.asarray(y)
    if (
        x.ndim != 2
        or x.shape[1] < 1
        or not np.issubdtype(x.dtype, np.number)
        or np.iscomplexobj(x)
        or not np.isfinite(x).all()
    ):
        raise ValueError("x must be a finite numeric matrix with at least one feature")
    if y.ndim != 1 or len(y) != len(x) or not np.isin(y, (0, 1)).all():
        raise ValueError("y must contain one binary 0/1 label for each row")
    if (
        isinstance(n_support, bool)
        or not isinstance(n_support, Integral)
        or not 0 < n_support < len(x)
    ):
        raise ValueError(
            "n_support must be an integer strictly between zero and the row count"
        )
    n_support = int(n_support)
    y = y.astype(np.int64, copy=False)
    if any(np.unique(part).size != 2 for part in (y[:n_support], y[n_support:])):
        raise ValueError(
            "Both support and query partitions must contain both classes for AUROC"
        )
    model = make_model(algorithm, parameters, seed)
    model.fit(x[:n_support], y[:n_support])
    classes = np.asarray(model.classes_)
    prediction_options = {"thread_count": 1} if algorithm == "catboost" else {}
    probabilities = np.asarray(
        model.predict_proba(x, **prediction_options), dtype=np.float64
    )
    if classes.shape != (2,) or set(classes.tolist()) != {0, 1}:
        raise ValueError("The fitted classifier must expose exactly classes 0 and 1")
    if (
        probabilities.shape != (len(x), 2)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("The classifier returned invalid binary class probabilities")
    positive = probabilities[:, int(np.flatnonzero(classes == 1)[0])]
    result = {"support_rows": n_support, "query_rows": len(x) - n_support}
    for prefix, rows in (
        ("support", slice(0, n_support)),
        ("query", slice(n_support, None)),
    ):
        result.update(
            {
                f"{prefix}_{name}": value
                for name, value in _metrics(y[rows], positive[rows]).items()
            }
        )
    return result
