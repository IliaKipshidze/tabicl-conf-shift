"""Tune CPU tree baselines on X-noise validation banks and score the existing tests."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev

from . import _boosting
from . import pool_baselines as core
from . import x_noise_banks as banks
from . import x_noise_peak25 as peak25
from . import x_noise_tuning as tuning
from ._boosting import ALGORITHMS, METRIC_NAMES, candidate_configs, package_versions
from .data import NanoPriorDumpLoader, _metadata
from .epoch_experiments import _json
from .sampled import _lock
from .tune import _is_digest

CASE_KEYS = ("algorithm", "noise", "test_graph_u_mode", "test_condition", "test_peak_percentile")
SELECT_KEYS = ("algorithm", "noise", "validation_graph_u_mode", "validation_condition")
_FORMAT = "nano_graph_u_x_noise_baselines_v1"
_OUTPUT_NAMES = {"summary.csv", "per_repetition.csv", "validation_scores.csv", "selected_params.csv",
                 "per_task.csv.gz", "validation_per_task.csv.gz", "summary.json"}


def _family(profile):
    return profile if profile in banks.TRAIN_PROFILES else "mixed" if profile == "mixed_stronger" else "shift"


def _paths(data_root, peak25_root, output_root, run_mode):
    source, extra = peak25._paths(data_root, peak25_root)
    _, root = core._paths(source, output_root, run_mode)
    root = root.resolve()
    if root == extra or root in extra.parents or extra in root.parents:
        raise ValueError("Baseline output must be separate from the peak-25 banks")
    return source, extra, root


def input_banks(data_root, peak25_root, settings):
    """Use validation/test tables only, without Nano weights or evaluation reports."""
    source, extra = peak25._paths(data_root, peak25_root)
    original = tuning.read_manifest(source)
    additional = json.loads((extra / "experiment.json").read_text(encoding="utf-8"))
    fingerprint = original["generator_source_sha256"]
    winner_hash = additional.get("source_winners_sha256")
    # This digest records generation provenance; baseline fitting does not use Nano models.
    if (not _is_digest(winner_hash)
            or additional != peak25._recipe(source, extra, peak25.bank_specs(source, extra), fingerprint, winner_hash)):
        raise ValueError("Peak-25 generation manifest differs from the expected test-bank plan")
    selected = [(spec, 75.0) for spec in banks.bank_specs(source)
                if spec["split"] == "validation"
                or (spec["split"] == "test" and spec["repetition"] in settings["repetitions"])]
    selected += [(spec, 25.0) for spec in peak25.bank_specs(source, extra)
                 if spec["repetition"] in settings["repetitions"]]
    result = []
    for spec, peak in selected:
        config = (peak25.prior_config if peak == 25 else banks.prior_config)(
            spec["profile"], spec["mode"], spec["noise"])
        expected = _metadata(config, steps=banks.EVAL_STEPS, batch_size=banks.BATCH_SIZE,
                             seed=spec["seed"], rows=banks.ROWS, features=banks.FEATURES,
                             min_train_size=0.3, max_train_size=0.9, n_jobs=1)
        expected["generator_source_sha256"] = fingerprint
        loader = NanoPriorDumpLoader(spec["dump"], batch_size=banks.BATCH_SIZE)
        if loader.metadata != expected or loader.committed_steps != banks.EVAL_STEPS:
            raise ValueError(f"Incomplete or incompatible {spec['split']} bank: {spec['dump']}")
        path = Path(spec["dump"])
        stat = path.stat()
        result.append({**spec, "condition": _family(spec["profile"]), "peak": peak,
                       "sha256": core._digest(path), "metadata": loader.metadata,
                       "stat": [stat.st_size, stat.st_mtime_ns]})
    return result


def _cache_root(root, bank):
    return (root / "scores" / f"noise_{bank['noise']:g}".replace(".", "p")
            / f"peak_{bank['peak']:g}" / bank["profile"])


def _score(root, algorithm, config_id, parameters, bank, count, executor):
    return core._score(_cache_root(root, bank), algorithm, config_id, parameters, bank, count, executor)


def _task_rows(records, fields):
    for record in records:
        common = {key: record[key] for key in fields}
        for unit in record["units"]:
            for task in core._read_chunk(unit):
                yield {**common, **task}


def _summaries(rows, settings):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in CASE_KEYS), []).append(row)
    cells = []
    for case, values in sorted(groups.items()):
        if sorted(row["repetition"] for row in values) != settings["repetitions"]:
            raise ValueError("Every baseline test setting must contain all requested repetitions")
        cells.append({**dict(zip(CASE_KEYS, case)), "repetition_count": len(values),
                      **{f"{metric}_{stat}": function(row[metric] for row in values)
                         for metric in (*METRIC_NAMES, "support_roc_auc")
                         for stat, function in (("mean", mean),
                                                ("std", stdev if len(values) > 1 else lambda _: None))}})
    if len(cells) != 120:
        raise ValueError("The complete baseline design requires 120 algorithm/noise/test-profile cells")
    return cells


def _run(root, inputs, configurations, settings, executor):
    validation, selected, validation_records, test_records, per_rep = [], [], [], [], []
    # Select every configuration before scoring any test task.
    for algorithm in ALGORITHMS:
        for bank in (bank for bank in inputs if bank["split"] == "validation"):
            common = {"algorithm": algorithm, "noise": bank["noise"],
                      "validation_graph_u_mode": bank["mode"], "validation_condition": bank["condition"]}
            candidates = []
            for config_id, parameters in enumerate(configurations[algorithm], 1):
                scores, _, units = _score(root, algorithm, config_id, parameters, bank,
                                          settings["validation_tasks"], executor)
                row = {**common, "repetition": None, "config_id": config_id,
                       "parameters_json": json.dumps(parameters, sort_keys=True),
                       "task_count": settings["validation_tasks"], **scores}
                candidates.append(row)
                validation.append(row)
                validation_records.append({**row, "units": units})
                print(f"X_NOISE_BASELINE_VALIDATION algorithm={algorithm} noise={bank['noise']:g} "
                      f"mode={bank['mode']} condition={bank['condition']} config={config_id}/"
                      f"{len(configurations[algorithm])} query_auc={scores['query_roc_auc']:.6f}", flush=True)
            best = max(candidates, key=lambda row: (row["query_roc_auc"], -row["config_id"]))
            selected.append({**common, "config_id": best["config_id"],
                             "parameters_json": best["parameters_json"],
                             "parameters": json.loads(best["parameters_json"]),
                             "validation_roc_auc": best["query_roc_auc"],
                             "validation_task_count": settings["validation_tasks"]})
    if len(selected) != 36:
        raise ValueError("The baseline search requires 36 matching-validation selections")
    _json(root / "selected_params.json", {"selection_metric": "matching_75pct_validation_mean_query_roc_auc",
                                         "tie_break": "lower_config_id", "selected": selected})
    print("X_NOISE_BASELINE_SELECTION_COMPLETE configurations=36", flush=True)
    for choice in selected:
        matching = [bank for bank in inputs if bank["split"] == "test"
                    and (bank["noise"], bank["mode"], bank["condition"])
                    == (choice["noise"], choice["validation_graph_u_mode"], choice["validation_condition"])]
        for bank in matching:
            scores, tasks, units = _score(root, choice["algorithm"], choice["config_id"], choice["parameters"],
                                          bank, settings["test_tasks"], executor)
            row = {**{key: choice[key] for key in (*SELECT_KEYS, "config_id", "parameters_json", "validation_roc_auc")},
                   "test_graph_u_mode": bank["mode"], "test_condition": bank["profile"],
                   "test_peak_percentile": bank["peak"], "repetition": bank["repetition"],
                   "task_count": len(tasks), "support_row_count": sum(task["support_rows"] for task in tasks),
                   "query_row_count": sum(task["query_rows"] for task in tasks),
                   "support_roc_auc": scores["support_roc_auc"],
                   **{metric: scores[f"query_{metric}"] for metric in METRIC_NAMES}}
            per_rep.append(row)
            test_records.append({**row, "units": units})
            print(f"X_NOISE_BASELINE_TEST algorithm={choice['algorithm']} noise={bank['noise']:g} "
                  f"mode={bank['mode']} profile={bank['profile']} peak={bank['peak']:g} "
                  f"rep={bank['repetition']} query_auc={row['roc_auc']:.6f}", flush=True)
    for bank in inputs:
        core._check_stat(bank)
    cells = _summaries(per_rep, settings)
    output = root / "results"
    files = {"summary.csv": cells, "per_repetition.csv": per_rep, "validation_scores.csv": validation,
             "selected_params.csv": [{key: value for key, value in choice.items() if key != "parameters"}
                                     for choice in selected]}
    for name, rows in files.items():
        core._csv(output / name, list(rows[0]), rows)
    validation_fields = (*SELECT_KEYS, "repetition", "config_id", "parameters_json")
    test_fields = (*CASE_KEYS, "validation_condition", "repetition", "config_id", "parameters_json")
    core._csv(output / "validation_per_task.csv.gz", (*validation_fields, *core.TASK_FIELDS),
              _task_rows(validation_records, validation_fields))
    core._csv(output / "per_task.csv.gz", (*test_fields, *core.TASK_FIELDS), _task_rows(test_records, test_fields))
    report = {"format": _FORMAT, "profile": settings, "selected": selected, "cells": cells,
              "per_repetition": per_rep, "validation_fit_count": len(validation) * settings["validation_tasks"],
              "test_fit_count": len(per_rep) * settings["test_tasks"],
              "aggregation": "Equal weight per task; sample SD of bank means across repetitions",
              "selection": "Original 75%-peak matching validation only; extra Gaussian tests use OOD parameters",
              "support_auroc": "Resubstitution AUROC on each task's own fitting rows",
              "query_auroc": "Held-out query AUROC; query labels are never passed to fit"}
    _json(output / "summary.json", report)
    _json(output / "complete.json", {"format": _FORMAT,
                                     "outputs": {name: core._digest(output / name) for name in sorted(_OUTPUT_NAMES)}})
    return report


def run_experiment(data_root, peak25_root, output_root, *, workers=25, run_mode="full"):
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    settings = core.profile(run_mode)
    source, extra, root = _paths(data_root, peak25_root, output_root, run_mode)
    configurations = {algorithm: candidate_configs(algorithm, count=20, seed=core.SEARCH_SEED)
                       [:settings["configurations"]] for algorithm in ALGORITHMS}
    versions = package_versions()
    print(f"X_NOISE_BASELINES_INPUTS mode={run_mode} validating existing validation/test banks", flush=True)
    inputs = input_banks(source, extra, settings)
    manifest = {"format": _FORMAT, "run_mode": run_mode, "profile": settings,
                "data_root": str(source), "peak25_root": str(extra), "output_root": str(root),
                "versions": {"python": platform.python_version(), **versions},
                "configurations": configurations, "search_seed": core.SEARCH_SEED, "fit_seed": core.FIT_SEED,
                "chunk_tasks": core.CHUNK_TASKS,
                "fit_seed_policy": "Original per-task fit seeds shared across noise, width and peak variants",
                "models_per_task": "Fresh support-only fit; no pretraining banks or Nano models",
                "source_sha256": {"workflow": core._digest(Path(__file__)),
                                  "worker": core._digest(Path(core.__file__)),
                                  "backend": core._digest(Path(_boosting.__file__))},
                "input_manifests_sha256": {"original": core._digest(source / "experiment.json"),
                                           "peak25": core._digest(extra / "experiment.json")},
                "banks": inputs}
    with _lock(root / ".workflow.lock"):
        if not (root / "experiment.json").exists() and any(path.name != ".workflow.lock" for path in root.iterdir()):
            raise ValueError("Baseline output directory already contains unrelated files")
        _json(root / "experiment.json", manifest)
        marker = root / "results/complete.json"
        if marker.exists():
            complete = json.loads(marker.read_text(encoding="utf-8"))
            if (complete.get("format") != _FORMAT or set(complete.get("outputs", {})) != _OUTPUT_NAMES
                    or any(core._digest(root / "results" / name) != digest
                           for name, digest in complete["outputs"].items())):
                raise ValueError("Completed baseline outputs changed or are incomplete")
            report = json.loads((root / "results/summary.json").read_text(encoding="utf-8"))
        elif workers == 1:
            report = _run(root, inputs, configurations, settings, None)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as executor:
                report = _run(root, inputs, configurations, settings, executor)
    print(f"X_NOISE_BASELINES_COMPLETE validation_fits={report['validation_fit_count']} "
          f"test_fits={report['test_fit_count']} results={root / 'results'}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--peak25-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--workers", type=int, default=25)
    parser.add_argument("--run-mode", choices=("full", "smoke"), default="full")
    args = parser.parse_args(argv)
    run_experiment(args.data_root, args.peak25_root, args.output_root, workers=args.workers, run_mode=args.run_mode)


if __name__ == "__main__":
    main()
