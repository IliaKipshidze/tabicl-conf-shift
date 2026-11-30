"""Tune and evaluate CPU tree baselines on the existing common-support banks."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import platform
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from threadpoolctl import threadpool_limits

from . import _boosting
from ._baseline_compat import pin_manifest
from ._boosting import (
    ALGORITHMS,
    METRIC_NAMES,
    candidate_configs,
    fit_task,
    package_versions,
)
from .data import NanoPriorDumpLoader, _metadata, _require_h5py
from .epoch_experiments import _json
from .pool_experiment import (
    BATCH_SIZE,
    CONDITIONS,
    EVAL_STEPS,
    FEATURES,
    MODES,
    ROWS,
    _bank,
    prior_config,
)
from .sampled import _lock

CHUNK_TASKS = 128
AUROC_TOLERANCE = 1e-12
SEARCH_SEED, FIT_SEED = 0, 42
SCORE_KEYS = tuple(
    f"{split}_{metric}" for split in ("support", "query") for metric in METRIC_NAMES
)
TASK_FIELDS = ("task_index", "fit_seed", "support_rows", "query_rows", *SCORE_KEYS)
CASE_KEYS = ("algorithm", "test_graph_u_mode", "test_condition")
_FORMAT = "nano_graph_u_pool_baselines_v1"


def profile(run_mode):
    if run_mode not in ("full", "smoke"):
        raise ValueError("run_mode must be 'full' or 'smoke'")
    return {
        "configurations": 20 if run_mode == "full" else 2,
        "validation_tasks": 3200 if run_mode == "full" else 4,
        "test_tasks": 3200 if run_mode == "full" else 4,
        "repetitions": list(range(1, 6)) if run_mode == "full" else [1],
    }


def _digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _paths(data_root, output_root, run_mode):
    source, output = [Path(p).expanduser().resolve() for p in (data_root, output_root)]
    repo = Path(__file__).resolve().parents[3]
    if any(
        output == p or output in p.parents or p in output.parents
        for p in (source, repo)
    ):
        raise ValueError(
            "Baseline output must be separate from the source banks and repository"
        )
    return source, output / run_mode


def _bank_id(spec):
    suffix = "shared" if spec["repetition"] is None else f"rep_{spec['repetition']}"
    return f"{spec['split']}/{spec['mode']}/{spec['condition']}/{suffix}"


def _input_banks(data_root, settings):
    """Read only validation/test files; pin their actual bytes and recorded prior."""
    banks = {}
    for split, repetitions in (
        ("validation", [None]),
        ("test", settings["repetitions"]),
    ):
        for mode in MODES:
            for condition in CONDITIONS:
                for repetition in repetitions:
                    spec = _bank(data_root, mode, condition, split, repetition)
                    path = Path(spec["dump"])
                    loader = NanoPriorDumpLoader(path, batch_size=BATCH_SIZE)
                    expected = _metadata(
                        prior_config(condition, mode),
                        steps=EVAL_STEPS,
                        batch_size=BATCH_SIZE,
                        seed=spec["seed"],
                        rows=ROWS,
                        features=FEATURES,
                        min_train_size=0.3,
                        max_train_size=0.9,
                        n_jobs=1,
                    )
                    # We evaluate frozen banks, so accept their recorded code version;
                    # their complete contents are hashed below. Scientific settings
                    # must still match exactly. No generator code is called here.
                    fingerprint = loader.metadata.get("generator_source_sha256", "")
                    if (
                        not isinstance(fingerprint, str)
                        or len(fingerprint) != 64
                        or any(c not in "0123456789abcdef" for c in fingerprint)
                        or dict(
                            loader.metadata,
                            generator_source_sha256=expected["generator_source_sha256"],
                        )
                        != expected
                        or loader.committed_steps != EVAL_STEPS
                    ):
                        raise ValueError(
                            f"Incomplete or incompatible {split} bank: {path}"
                        )
                    stat = path.stat()
                    banks[_bank_id(spec)] = {
                        **spec,
                        "sha256": _digest(path),
                        "metadata": loader.metadata,
                        "stat": [stat.st_size, stat.st_mtime_ns],
                    }
    return banks


def _check_stat(bank):
    stat = Path(bank["dump"]).stat()
    if [stat.st_size, stat.st_mtime_ns] != bank["stat"]:
        raise ValueError(f"Input bank changed during evaluation: {bank['dump']}")


def _task_seed(binding, index):
    sequence = np.random.SeedSequence(
        [
            FIT_SEED,
            binding["seed"],
            MODES.index(binding["mode"]),
            CONDITIONS.index(binding["condition"]),
            binding["repetition"] or 0,
            index,
        ]
    )
    return int(sequence.generate_state(1, dtype=np.uint32)[0] % (2**31 - 1))


def _unit(root, algorithm, config_id, parameters, bank, start, stop):
    binding = {
        "algorithm": algorithm,
        "config_id": config_id,
        "parameters": parameters,
        "bank_id": _bank_id(bank),
        "dump": bank["dump"],
        "dump_sha256": bank["sha256"],
        "mode": bank["mode"],
        "condition": bank["condition"],
        "repetition": bank["repetition"],
        "seed": bank["seed"],
        "stat": bank["stat"],
        "start": start,
        "stop": stop,
    }
    repetition = (
        "validation" if bank["repetition"] is None else f"rep_{bank['repetition']}"
    )
    path = (
        root
        / "chunks"
        / bank["split"]
        / algorithm
        / bank["mode"]
        / bank["condition"]
        / repetition
        / f"config_{config_id:02d}"
        / f"tasks_{start:06d}_{stop:06d}.json"
    )
    return {"path": str(path), "binding": binding}


def _fit_chunk(unit):
    binding = unit["binding"]
    _check_stat(binding)
    h5py = _require_h5py()
    start, stop = binding["start"], binding["stop"]
    with h5py.File(binding["dump"], "r") as stream:
        x, y = stream["x"][start:stop], stream["y"][start:stop]
        boundaries = stream["train_sizes"][start:stop]
    tasks = []
    with threadpool_limits(limits=1):
        for offset, boundary in enumerate(boundaries):
            index = start + offset
            seed = _task_seed(binding, index)
            try:
                scores = fit_task(
                    binding["algorithm"],
                    binding["parameters"],
                    x[offset],
                    y[offset],
                    int(boundary),
                    seed,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Baseline fit failed: algorithm={binding['algorithm']} "
                    f"config={binding['config_id']} bank={binding['bank_id']} task={index}"
                ) from exc
            tasks.append({"task_index": index, "fit_seed": seed, **scores})
    return {
        "format": "nano_graph_u_boosting_chunk_v1",
        "binding": binding,
        "tasks": tasks,
    }


def _validate_chunk(unit, result):
    binding = unit["binding"]
    if (
        result.get("format") != "nano_graph_u_boosting_chunk_v1"
        or result.get("binding") != binding
    ):
        raise ValueError(
            f"Cached task scores belong to another experiment: {unit['path']}"
        )
    tasks = result.get("tasks", [])
    if [row.get("task_index") for row in tasks] != list(
        range(binding["start"], binding["stop"])
    ):
        raise ValueError(f"Incomplete or reordered cached task scores: {unit['path']}")
    for row in tasks:
        support, query = row.get("support_rows"), row.get("query_rows")
        if (
            row.get("fit_seed") != _task_seed(binding, row["task_index"])
            or type(support) is not int
            or type(query) is not int
            or support + query != ROWS
            or support < 2
            or query < 2
        ):
            raise ValueError(f"Invalid cached task boundary/seed: {unit['path']}")
        for key in SCORE_KEYS:
            value = row.get(key)
            invalid_number = (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            )
            if (
                not invalid_number
                and key.endswith("_roc_auc")
                and -AUROC_TOLERANCE <= value <= 1 + AUROC_TOLERANCE
            ):
                # Trapezoidal integration can overshoot an endpoint by an ULP.
                row[key] = min(1.0, max(0.0, value))
                continue
            if invalid_number or value < 0 or (not key.endswith("_nll") and value > 1):
                raise ValueError(
                    f"Invalid {key}={value!r} for task={row['task_index']}: {unit['path']}"
                )
    return tasks


def _read_chunk(unit):
    result = json.loads(Path(unit["path"]).read_text(encoding="utf-8"))
    return _validate_chunk(unit, result)


def _score(root, algorithm, config_id, parameters, bank, count, executor):
    _check_stat(bank)
    units = [
        _unit(
            root,
            algorithm,
            config_id,
            parameters,
            bank,
            start,
            min(start + CHUNK_TASKS, count),
        )
        for start in range(0, count, CHUNK_TASKS)
    ]
    pending = []
    for unit in units:
        if Path(unit["path"]).exists():
            _read_chunk(unit)
        else:
            pending.append(unit)
    if executor is None:
        for unit in pending:
            result = _fit_chunk(unit)
            _validate_chunk(unit, result)
            _json(unit["path"], result)
    else:
        futures = {executor.submit(_fit_chunk, unit): unit for unit in pending}
        try:
            for future in as_completed(futures):
                unit, result = futures[future], future.result()
                _validate_chunk(unit, result)
                _json(unit["path"], result)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    tasks = [row for unit in units for row in _read_chunk(unit)]
    if len(tasks) != count:
        raise ValueError("The bank must be scored in full")
    return {key: mean(row[key] for row in tasks) for key in SCORE_KEYS}, tasks, units


def _csv(path, fields, rows):
    """Atomically write deterministic plain/compressed CSVs, preserving prior results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            compressed = (
                gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0)
                if path.suffix == ".gz"
                else None
            )
            text = io.TextIOWrapper(compressed or stream, encoding="utf-8", newline="")
            try:
                writer = csv.DictWriter(text, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
                text.flush()
            finally:
                text.detach()
                if compressed:
                    compressed.close()
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            if _digest(path) != _digest(temporary):
                raise FileExistsError(
                    f"Refusing to replace different baseline results: {path}"
                )
        else:
            os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _task_rows(records):
    for record in records:
        common = {
            key: record[key]
            for key in (*CASE_KEYS, "repetition", "config_id", "parameters_json")
        }
        for unit in record["units"]:
            for task in _read_chunk(unit):
                yield {**common, **task}


def _summaries(per_repetition, settings):
    grouped = {}
    metric_keys = (*METRIC_NAMES, "support_roc_auc")
    for row in per_repetition:
        grouped.setdefault(tuple(row[key] for key in CASE_KEYS), []).append(row)
    result = []
    for case, rows in sorted(grouped.items()):
        if sorted(row["repetition"] for row in rows) != settings["repetitions"]:
            raise ValueError("Every baseline setting must include all test repetitions")
        result.append(
            {
                **dict(zip(CASE_KEYS, case)),
                "repetition_count": len(rows),
                **{
                    f"{key}_{stat}": mean(row[key] for row in rows)
                    if stat == "mean"
                    else (stdev(row[key] for row in rows) if len(rows) > 1 else None)
                    for key in metric_keys
                    for stat in ("mean", "std")
                },
            }
        )
    if len(result) != len(ALGORITHMS) * len(MODES) * len(CONDITIONS):
        raise ValueError(
            "The baseline summary requires all twelve algorithm/test settings"
        )
    return result


def _run(root, banks, configurations, settings, executor):
    validation, chosen, validation_records, test_records, per_rep = [], [], [], [], []
    started = time.monotonic()
    for algorithm in ALGORITHMS:
        for mode in MODES:
            for condition in CONDITIONS:
                bank = next(
                    bank
                    for bank in banks.values()
                    if bank["split"] == "validation"
                    and bank["mode"] == mode
                    and bank["condition"] == condition
                )
                candidates = []
                for config_id, parameters in enumerate(configurations[algorithm], 1):
                    scores, _, units = _score(
                        root,
                        algorithm,
                        config_id,
                        parameters,
                        bank,
                        settings["validation_tasks"],
                        executor,
                    )
                    row = {
                        "algorithm": algorithm,
                        "test_graph_u_mode": mode,
                        "test_condition": condition,
                        "repetition": None,
                        "config_id": config_id,
                        "parameters_json": json.dumps(parameters, sort_keys=True),
                        "task_count": settings["validation_tasks"],
                        **scores,
                    }
                    validation.append(row)
                    candidates.append(row)
                    validation_records.append({**row, "units": units})
                    print(
                        f"BASELINE_VALIDATION algorithm={algorithm} mode={mode} condition={condition} "
                        f"config={config_id}/{len(configurations[algorithm])} "
                        f"tasks={settings['validation_tasks']} query_auc={scores['query_roc_auc']:.6f} "
                        f"elapsed_s={time.monotonic() - started:.1f}",
                        flush=True,
                    )
                best = max(
                    candidates,
                    key=lambda row: (row["query_roc_auc"], -row["config_id"]),
                )
                chosen.append(
                    {
                        key: best[key]
                        for key in (*CASE_KEYS, "config_id", "parameters_json")
                    }
                    | {
                        "parameters": json.loads(best["parameters_json"]),
                        "validation_roc_auc": best["query_roc_auc"],
                        "validation_task_count": settings["validation_tasks"],
                    }
                )
    _json(
        root / "selected_params.json",
        {
            "selection_metric": "matching_validation_mean_query_roc_auc",
            "tie_break": "lower_config_id",
            "selected": chosen,
        },
    )
    print(f"BASELINE_SELECTION_COMPLETE configurations={len(chosen)}", flush=True)
    # No test-task data are scored before every validation search has finished.
    for selected in chosen:
        algorithm, mode, condition = [selected[key] for key in CASE_KEYS]
        for repetition in settings["repetitions"]:
            bank = next(
                bank
                for bank in banks.values()
                if bank["split"] == "test"
                and (bank["mode"], bank["condition"], bank["repetition"])
                == (mode, condition, repetition)
            )
            scores, tasks, units = _score(
                root,
                algorithm,
                selected["config_id"],
                selected["parameters"],
                bank,
                settings["test_tasks"],
                executor,
            )
            row = {
                **{
                    key: selected[key]
                    for key in (
                        *CASE_KEYS,
                        "config_id",
                        "parameters_json",
                        "validation_roc_auc",
                    )
                },
                "repetition": repetition,
                "task_count": len(tasks),
                "support_row_count": sum(task["support_rows"] for task in tasks),
                "query_row_count": sum(task["query_rows"] for task in tasks),
                "support_roc_auc": scores["support_roc_auc"],
                **{key: scores[f"query_{key}"] for key in METRIC_NAMES},
            }
            per_rep.append(row)
            test_records.append({**row, "units": units})
            print(
                f"BASELINE_TEST_COMPLETE algorithm={algorithm} mode={mode} condition={condition} "
                f"rep={repetition} tasks={len(tasks)} support_auc={row['support_roc_auc']:.6f} "
                f"query_auc={row['roc_auc']:.6f}",
                flush=True,
            )
    for bank in banks.values():
        _check_stat(bank)
    summary = _summaries(per_rep, settings)
    results = root / "results"
    files = {
        "summary.csv": summary,
        "per_repetition.csv": per_rep,
        "validation_scores.csv": validation,
        "selected_params.csv": [
            {key: value for key, value in row.items() if key != "parameters"}
            for row in chosen
        ],
    }
    for name, rows in files.items():
        _csv(results / name, list(rows[0]), rows)
    task_fields = (
        *CASE_KEYS,
        "repetition",
        "config_id",
        "parameters_json",
        *TASK_FIELDS,
    )
    _csv(results / "per_task.csv.gz", task_fields, _task_rows(test_records))
    _csv(
        results / "validation_per_task.csv.gz",
        task_fields,
        _task_rows(validation_records),
    )
    report = {
        "format": _FORMAT,
        "profile": settings,
        "selected": chosen,
        "cells": summary,
        "per_repetition": per_rep,
        "validation_fit_count": len(validation) * settings["validation_tasks"],
        "test_fit_count": len(per_rep) * settings["test_tasks"],
        "aggregation": "Equal weight per task; sample SD of test-bank means across repetitions",
        "support_auroc": "Resubstitution AUROC on the rows used to fit each task model",
        "query_auroc": "Held-out query AUROC; validation queries select hyperparameters",
    }
    _json(results / "summary.json", report)
    names = [*files, "per_task.csv.gz", "validation_per_task.csv.gz", "summary.json"]
    _json(
        results / "complete.json",
        {
            "format": _FORMAT,
            "outputs": {name: _digest(results / name) for name in names},
        },
    )
    return report


def run_experiment(data_root, output_root, *, workers=8, run_mode="full"):
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    settings = profile(run_mode)
    source, root = _paths(data_root, output_root, run_mode)
    versions = package_versions()
    configurations = {
        algorithm: candidate_configs(algorithm, count=20, seed=SEARCH_SEED)[
            : settings["configurations"]
        ]
        for algorithm in ALGORITHMS
    }
    banks = _input_banks(source, settings)
    manifest = {
        "format": _FORMAT,
        "run_mode": run_mode,
        "profile": settings,
        "data_root": str(source),
        "output_root": str(root),
        "versions": {"python": platform.python_version(), **versions},
        "configurations": configurations,
        "search_seed": SEARCH_SEED,
        "fit_seed": FIT_SEED,
        "chunk_tasks": CHUNK_TASKS,
        "models_per_task": "Fresh support-only fit; query labels never passed to fit",
        "source_sha256": {
            "workflow": _digest(Path(__file__)),
            "backend": _digest(Path(_boosting.__file__)),
        },
        "banks": banks,
    }
    with _lock(root / ".workflow.lock"):
        if not (root / "experiment.json").exists() and any(
            path.name != ".workflow.lock" for path in root.iterdir()
        ):
            raise ValueError(
                "Baseline output directory already belongs to another experiment"
            )
        pin_manifest(root, manifest)
        print(
            f"BASELINES_START mode={run_mode} workers={workers} output={root}",
            flush=True,
        )
        complete = root / "results/complete.json"
        if complete.exists():
            marker = json.loads(complete.read_text(encoding="utf-8"))
            names = {
                "summary.csv",
                "per_repetition.csv",
                "validation_scores.csv",
                "selected_params.csv",
                "per_task.csv.gz",
                "validation_per_task.csv.gz",
                "summary.json",
            }
            if (
                marker.get("format") != _FORMAT
                or set(marker.get("outputs", {})) != names
                or any(
                    _digest(root / "results" / name) != digest
                    for name, digest in marker["outputs"].items()
                )
            ):
                raise ValueError("Completed baseline outputs changed or are incomplete")
            report = json.loads(
                (root / "results/summary.json").read_text(encoding="utf-8")
            )
        elif workers == 1:
            report = _run(root, banks, configurations, settings, None)
        else:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=mp.get_context("spawn")
            ) as executor:
                report = _run(root, banks, configurations, settings, executor)
    print(
        f"BASELINES_COMPLETE validation_fits={report['validation_fit_count']} "
        f"test_fits={report['test_fit_count']} results={root / 'results'}",
        flush=True,
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run-mode", choices=("full", "smoke"), default="full")
    args = parser.parse_args(argv)
    run_experiment(
        args.data_root, args.output_root, workers=args.workers, run_mode=args.run_mode
    )


if __name__ == "__main__":
    main()
