"""Score the fixed X-noise winners on existing test banks and their own training banks."""

from __future__ import annotations

import argparse
import json
import math
import shlex
from pathlib import Path

from . import x_noise_banks as banks
from . import x_noise_tuning as tuning
from .epoch_experiments import _check_report, _json
from .evaluate import evaluate_checkpoint
from .pool_experiment import _aggregate
from .sampled import _lock
from .select import _atomic_write, _check_existing
from .summarize_tests import _csv_bytes
from .test_winners import _digest
from .tune import LEARNING_RATES, _is_digest

WINNER_COUNT = tuning.WINNER_COUNT
TEST_BANKS_PER_WINNER = len(banks.MODES) * len(banks.TEST_PROFILES)
_MODEL_KEYS = ("noise", "training_graph_u_mode", "training_condition")
_TEST_KEYS = (*_MODEL_KEYS, "test_graph_u_mode", "test_condition")


def evaluation_spec(root, task_id):
    spec = tuning.winner_spec(root, task_id)
    directory = Path(spec["root"]) / "results" / tuning._suffix(spec)
    return {**spec, "results_directory": str(directory), "result_path": str(directory / "complete.json")}


def test_banks(spec):
    """Use both graph modes and all seven profiles, keeping noise and repetition fixed."""
    selected = [bank for bank in banks.bank_specs(spec["root"])
                if bank["noise"] == spec["noise"] and bank["repetition"] == spec["repetition"]
                and bank["split"] == "test"]
    if len(selected) != TEST_BANKS_PER_WINNER:
        raise ValueError("Every winner must have exactly 14 matching-noise test banks")
    return selected


def load_winners(root):
    generation = tuning.read_manifest(root)
    root = banks._paths(root)
    manifest = json.loads((root / "winners/winners.json").read_text(encoding="utf-8"))
    records = manifest.get("winners", [])
    if (manifest.get("format") != "nano_graph_u_x_noise_winners_v1"
            or manifest.get("recipe") != tuning._training_recipe(generation)
            or manifest.get("trial_count") != tuning.TRIAL_COUNT
            or manifest.get("winner_count") != WINNER_COUNT or len(records) != WINNER_COUNT
            or [winner.get("task_id") for winner in records] != list(range(1, WINNER_COUNT + 1))):
        raise ValueError("Invalid or incomplete fixed X-noise winner manifest")
    return manifest


def _winner(spec, manifest, cache):
    winner = manifest["winners"][spec["task_id"] - 1]
    expected = tuning.winner_spec(spec["root"], spec["task_id"])
    score = winner.get("validation_roc_auc")
    if (any(winner.get(key) != value for key, value in expected.items())
            or winner.get("learning_rate") not in LEARNING_RATES
            or isinstance(score, bool) or not isinstance(score, (int, float))
            or not math.isfinite(score) or not 0 <= score <= 1
            or any(not _is_digest(winner.get(key)) for key in
                   ("checkpoint_sha256", "train_dump_sha256", "validation_dump_sha256"))
            or json.loads((Path(spec["directory"]) / "winner.json").read_text(encoding="utf-8")) != winner):
        raise ValueError("Fixed winner does not match its noise, mode, repetition and training profile")
    training = tuning._validate_bank(spec, "train", manifest["recipe"]["generator_source_sha256"])
    tuning._checkpoint(winner["checkpoint"], winner, training, cache)
    if (_digest(Path(winner["checkpoint"]), cache) != winner["checkpoint_sha256"]
            or _digest(Path(winner["train_dump"]), cache) != winner["train_dump_sha256"]):
        raise ValueError("Fixed winner or its training bank changed after selection")
    return winner


def _validate_bank(bank, fingerprint):
    loader = banks._validate_bank(bank, fingerprint=fingerprint)
    if loader.committed_steps != bank["steps"]:
        raise ValueError(f"Incomplete {bank['split']} bank: {loader.committed_steps}/{bank['steps']}: {bank['dump']}")
    return {**bank, "metadata": loader.metadata}


def _score(path, winner, bank, cache, device=None):
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("winner") != winner:
            raise ValueError("Cached evaluation belongs to a different fixed winner")
        report = saved["evaluation_report"]
    else:
        if device is None:
            raise FileNotFoundError(f"Missing completed evaluation: {path}")
        report = evaluate_checkpoint(winner["checkpoint"], bank["dump"],
                                     batch_size=banks.BATCH_SIZE, device=device,
                                     allow_training_dump=bank["split"] == "train")
    _check_report(report, Path(winner["checkpoint"]), bank, banks.TRAIN_STEPS, cache,
                  task_count=bank["steps"] * banks.BATCH_SIZE)
    if not path.exists():
        _json(path, {"winner": winner, "evaluation_report": report})
    return report


def _rows(spec, winner, cache, fingerprint, device=None):
    # Check every required bank before starting inference on this winner.
    tests = [_validate_bank(bank, fingerprint) for bank in test_banks(spec)]
    training = tuning._validate_bank(spec, "train", fingerprint)
    common = {"noise": spec["noise"], "training_graph_u_mode": spec["mode"],
              "training_condition": spec["condition"], "repetition": spec["repetition"],
              "model_seed": spec["model_seed"], "epochs": 1, "training_steps": banks.TRAIN_STEPS,
              "learning_rate": winner["learning_rate"], "validation_roc_auc": winner["validation_roc_auc"],
              "rows": banks.ROWS, "features": banks.FEATURES, "shuffle_batches": True,
              "batch_order_scheme": tuning.BATCH_ORDER_SCHEME, "checkpoint": winner["checkpoint"],
              "checkpoint_sha256": winner["checkpoint_sha256"]}
    directory = Path(spec["results_directory"])
    test_rows = []
    for bank in tests:
        report = _score(directory / f"test_{bank['mode']}_{bank['profile']}.json",
                        winner, bank, cache, device)
        test_rows.append({**common, "test_graph_u_mode": bank["mode"], "test_condition": bank["profile"],
                          "task_count": report["task_count"], "query_row_count": report["query_row_count"],
                          **report["metrics"], "test_dump": report["dump"],
                          "test_dump_sha256": report["dump_sha256"]})
    report = _score(directory / "training.json", winner, training, cache, device)
    own = {**common, "evaluation_split": "training", "scored_rows": "query",
           "task_count": report["task_count"], "query_row_count": report["query_row_count"],
           **report["metrics"], "training_dump": report["dump"], "training_dump_sha256": report["dump_sha256"]}
    if _digest(Path(winner["checkpoint"]), cache) != winner["checkpoint_sha256"]:
        raise ValueError("Fixed winner changed during evaluation")
    return test_rows, own


def _result(spec, winner, tests, own):
    return {"format": "nano_graph_u_x_noise_test_v1", "spec": spec, "winner": winner,
            "test_rows": tests, "training_row": own}


def evaluate_winner(root, task_id, *, device="cuda"):
    spec = evaluation_spec(root, task_id)
    manifest = load_winners(root)
    with _lock(Path(spec["results_directory"]) / ".test.lock"):
        cache = {}
        winner = _winner(spec, manifest, cache)
        tests, own = _rows(spec, winner, cache, manifest["recipe"]["generator_source_sha256"], device)
        result = _result(spec, winner, tests, own)
        _json(spec["result_path"], result)
    print(f"X_NOISE_TEST_COMPLETE task={task_id} test_banks={TEST_BANKS_PER_WINNER} "
          f"training_banks=1 result={spec['result_path']}", flush=True)
    return result


def summarize_results(root):
    root = banks._paths(root)
    manifest = load_winners(root)
    specs = [evaluation_spec(root, task) for task in range(1, WINNER_COUNT + 1)]
    missing = [spec for spec in specs if not Path(spec["result_path"]).is_file()]
    if missing:
        ids = ",".join(str(spec["task_id"]) for spec in missing[:20])
        raise FileNotFoundError(f"Cannot summarize: {len(missing)} of {WINNER_COUNT} winner evaluations missing; "
                                f"array task IDs: {ids}; first: {missing[0]['result_path']}")
    with _lock(root / ".summary.lock"):
        cache, tests, training, winners = {}, [], [], []
        for spec in specs:
            winner = _winner(spec, manifest, cache)
            rows, own = _rows(spec, winner, cache, manifest["recipe"]["generator_source_sha256"])
            if json.loads(Path(spec["result_path"]).read_text(encoding="utf-8")) != _result(spec, winner, rows, own):
                raise ValueError("Completed winner result differs from its fixed evaluations")
            tests.extend(rows)
            training.append(own)
            winners.append(winner)
        tests.sort(key=lambda row: tuple(row[key] for key in (*_TEST_KEYS, "repetition")))
        training.sort(key=lambda row: tuple(row[key] for key in (*_MODEL_KEYS, "repetition")))
        cells, own_cells = _aggregate(tests, _TEST_KEYS), _aggregate(training, _MODEL_KEYS)
        if (len(tests), len(training), len(cells), len(own_cells)) != (1260, 90, 252, 18):
            raise ValueError("The complete design requires 1260 test rows, 90 training rows and 252/18 summary cells")
        summary = {"format": "nano_graph_u_x_noise_summary_v1", "recipe": manifest["recipe"],
                   "test_profiles": list(banks.TEST_PROFILES), "cells": cells, "per_repetition": tests,
                   "training_cells": own_cells, "training_rows": training, "winners": winners}
        output = root / "results"
        files = [(output / name, _csv_bytes(values, list(values[0]))) for name, values in
                 (("summary.csv", cells), ("per_repetition.csv", tests), ("training_summary.csv", own_cells),
                  ("training_per_repetition.csv", training), ("winners.csv", winners))]
        encoded = (json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        for path, contents in [*files, (output / "summary.json", encoded)]:
            _check_existing(path, contents)
        output.mkdir(parents=True, exist_ok=True)
        for path, contents in files:
            _atomic_write(path, contents)
        _json(output / "summary.json", summary)
    print(f"X_NOISE_SUMMARY_COMPLETE test_rows=1260 training_rows=90 test_cells=252 results={output}", flush=True)
    return summary


def print_plan(root, task_id=None):
    """Preview the fixed bank paths without reading models or writing files."""
    selected = range(1, WINNER_COUNT + 1) if task_id is None else [task_id]
    for task in selected:
        spec = evaluation_spec(root, task)
        print(f"test={task} noise={spec['noise']:g} training_mode={spec['mode']} "
              f"repetition={spec['repetition']} training={spec['condition']} test_banks=14 "
              f"test_tables_per_bank=3200 own_training_tables=80000")
        print(f"Winner={spec['checkpoint']}\nTrain={spec['train_dump']}\nResults={spec['results_directory']}")
        for bank in test_banks(spec):
            print(f"Test={bank['dump']}")
        print("Command: " + shlex.join(["python", "-u", "-m", "tabicl.nano_graph_u.x_noise_testing", "test",
                                       "--root", spec["root"], "--task-id", str(task), "--device", "cuda"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "test", "summarize"))
    parser.add_argument("--root", required=True)
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.stage == "test":
        if args.task_id is None:
            parser.error("test requires --task-id")
        evaluate_winner(args.root, args.task_id, device=args.device)
    elif args.stage == "summarize":
        if args.task_id is not None:
            parser.error("summarize does not take --task-id")
        summarize_results(args.root)
    else:
        print_plan(args.root, args.task_id)


if __name__ == "__main__":
    main()
