"""Evaluate fixed X-noise models on additional Gaussian pool profiles peaking at 25%."""

from __future__ import annotations

import argparse
import json
import shlex
from dataclasses import replace
from pathlib import Path

from . import x_noise_banks as banks
from . import x_noise_testing as testing
from . import x_noise_tuning as tuning
from .data import NanoPriorDumpLoader, _generator_source_sha256, _metadata, generate_dump
from .epoch_experiments import _json
from .pool_experiment import _aggregate
from .sampled import _lock
from .select import _atomic_write, _check_existing
from .summarize_tests import _csv_bytes
from .test_winners import _digest
from .tune import _is_digest

PEAK_PERCENTILE = 25.0
PROFILES = tuple(banks.EXTRA_WIDTHS)
BANK_COUNT = WINNER_COUNT = 90
_FORMAT = "nano_graph_u_x_noise_peak25_v1"
_TEST_KEYS = (*testing._TEST_KEYS, "test_peak_percentile")


def _paths(source_root, root):
    source, root = banks._paths(source_root), banks._paths(root)
    if source == root or source in root.parents or root in source.parents:
        raise ValueError("Peak-25 output must be separate from the source experiment")
    return source, root


def prior_config(profile, mode, noise):
    if profile not in PROFILES:
        raise ValueError("Peak-25 tests require one of the three additional OOD widths")
    return replace(banks.prior_config(profile, mode, noise), graph_u_pool_peak_percentile=PEAK_PERCENTILE)


def bank_specs(source_root, root):
    source, root = _paths(source_root, root)
    selected = []
    for bank in banks.bank_specs(source):
        if bank["split"] != "test" or bank["profile"] not in PROFILES:
            continue
        directory = root / "data" / f"noise_{bank['noise']:g}".replace(".", "p") / bank["mode"]
        directory /= f"rep_{bank['repetition']}"
        selected.append({**bank, "task_id": len(selected) + 1, "bank_id": len(selected) + 1,
                         "root": str(root), "source_root": str(source),
                         "dump": str(directory / Path(bank["dump"]).name)})
    assert len(selected) == BANK_COUNT
    return selected


def _source(source):
    manifest = testing.load_winners(source)
    return manifest, _digest(Path(source) / "winners/winners.json", None)


def _recipe(source, root, specs, fingerprint, winners_hash):
    return {"format": _FORMAT, "source_root": str(source), "root": str(root),
            "source_winners_sha256": winners_hash, "generator_source_sha256": fingerprint,
            "test_peak_percentile": PEAK_PERCENTILE, "profiles": list(PROFILES),
            "width_fractions": [banks.EXTRA_WIDTHS[profile] for profile in PROFILES],
            "noise_levels": list(banks.NOISE_LEVELS), "modes": list(banks.MODES),
            "repetitions": list(banks.REPETITIONS), "test_seed_rule": "2000 + repetition",
            "steps": banks.EVAL_STEPS, "batch_size": banks.BATCH_SIZE,
            "rows": banks.ROWS, "features": banks.FEATURES, "banks": specs}


def _initialize(source_root, root):
    source, root = _paths(source_root, root)
    winners, winners_hash = _source(source)
    fingerprint = _generator_source_sha256()
    if fingerprint != winners["recipe"]["generator_source_sha256"]:
        raise ValueError("Generate peak-25 banks with the same generator version as the original experiment")
    specs = bank_specs(source, root)
    recipe = _recipe(source, root, specs, fingerprint, winners_hash)
    with _lock(root / ".experiment.lock", blocking=True):
        if not (root / "experiment.json").exists() and any(
                path.name != ".experiment.lock" for path in root.iterdir()):
            raise ValueError("Peak-25 output already contains unrelated files")
        _json(root / "experiment.json", recipe)
    return root, specs


def _read(source_root, root):
    source, root = _paths(source_root, root)
    manifest = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    fingerprint = manifest.get("generator_source_sha256")
    if not _is_digest(fingerprint):
        raise ValueError("Peak-25 experiment has no valid recorded generator version")
    winners, winners_hash = _source(source)
    if (fingerprint != winners["recipe"]["generator_source_sha256"]
            or manifest != _recipe(source, root, bank_specs(source, root), fingerprint, winners_hash)):
        raise ValueError("Peak-25 experiment or original fixed winner selection has changed")
    return manifest


def _validate_bank(spec, fingerprint, *, complete=True):
    loader = NanoPriorDumpLoader(spec["dump"], batch_size=banks.BATCH_SIZE)
    expected = _metadata(prior_config(spec["profile"], spec["mode"], spec["noise"]),
                         steps=spec["steps"], batch_size=banks.BATCH_SIZE, seed=spec["seed"],
                         rows=banks.ROWS, features=banks.FEATURES,
                         min_train_size=0.3, max_train_size=0.9, n_jobs=1)
    expected["generator_source_sha256"] = fingerprint
    if loader.metadata != expected:
        raise ValueError(f"Bank differs from the peak-25 test profile: {spec['dump']}")
    if not 0 <= loader.committed_steps <= spec["steps"] or (complete and loader.committed_steps != spec["steps"]):
        raise ValueError(f"Incomplete peak-25 bank: {loader.committed_steps}/{spec['steps']}: {spec['dump']}")
    return {**spec, "metadata": loader.metadata, "committed_steps": loader.committed_steps}


def generate_bank(source_root, root, task_id, *, workers=8):
    index = tuning._index(task_id, BANK_COUNT)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    root, specs = _initialize(source_root, root)
    spec, fingerprint = specs[index], _generator_source_sha256()
    with _lock(root / "locks" / f"bank_{task_id}.lock"):
        exists = Path(spec["dump"]).exists()
        current = _validate_bank(spec, fingerprint, complete=False) if exists else None
        if current is None or current["committed_steps"] < spec["steps"]:
            generate_dump(spec["dump"], steps=spec["steps"], batch_size=banks.BATCH_SIZE,
                          seed=spec["seed"], prior_config=prior_config(spec["profile"], spec["mode"], spec["noise"]),
                          rows=banks.ROWS, features=banks.FEATURES, min_train_size=0.3,
                          max_train_size=0.9, n_jobs=1, workers=workers, resume=exists)
        _validate_bank(spec, fingerprint)
    print(f"X_NOISE_PEAK25_BANK_COMPLETE task={task_id} dump={spec['dump']}", flush=True)
    return spec


def check_banks(source_root, root):
    manifest = _read(source_root, root)
    failures = []
    for spec in manifest["banks"]:
        try:
            _validate_bank(spec, manifest["generator_source_sha256"])
        except (OSError, ValueError, KeyError) as error:
            failures.append(f"task={spec['task_id']} {error}")
    if failures:
        raise ValueError(f"{len(failures)} peak-25 banks are missing, incomplete or incompatible:\n"
                         + "\n".join(failures[:10]))
    print(f"X_NOISE_PEAK25_BANKS_READY total={BANK_COUNT}", flush=True)
    return manifest


def evaluation_spec(source_root, root, task_id):
    source, root = _paths(source_root, root)
    spec = tuning.winner_spec(source, task_id)
    directory = root / "results" / tuning._suffix(spec)
    return {**spec, "root": str(root), "source_root": str(source),
            "results_directory": str(directory), "result_path": str(directory / "complete.json")}


def test_banks(spec):
    selected = [bank for bank in bank_specs(spec["source_root"], spec["root"])
                if bank["noise"] == spec["noise"] and bank["repetition"] == spec["repetition"]]
    if len(selected) != 6:
        raise ValueError("Every fixed winner requires six peak-25 test banks")
    return selected


def _rows(spec, winners, cache, fingerprint, device=None):
    source_spec = testing.evaluation_spec(spec["source_root"], spec["task_id"])
    winner = testing._winner(source_spec, winners, cache)
    new_banks = [_validate_bank(bank, fingerprint) for bank in test_banks(spec)]
    # Reuse completed 75%-peak and own-training evaluations; never rerun them here.
    reference, own = testing._rows(source_spec, winner, cache,
                                   winners["recipe"]["generator_source_sha256"])
    rows = [{**row, "test_peak_percentile": 75.0} for row in reference]
    for bank in new_banks:
        report = testing._score(Path(spec["results_directory"]) / f"test_{bank['mode']}_{bank['profile']}.json",
                                winner, bank, cache, device)
        baseline = next(row for row in reference if (row["test_graph_u_mode"], row["test_condition"])
                        == (bank["mode"], bank["profile"]))
        rows.append({**baseline, "test_peak_percentile": PEAK_PERCENTILE,
                     "task_count": report["task_count"], "query_row_count": report["query_row_count"],
                     **report["metrics"], "test_dump": report["dump"], "test_dump_sha256": report["dump_sha256"]})
    if _digest(Path(winner["checkpoint"]), cache) != winner["checkpoint_sha256"]:
        raise ValueError("Fixed winner changed during peak-25 evaluation")
    return winner, rows, own


def _result(spec, winner, rows, own):
    return {"format": "nano_graph_u_x_noise_peak25_test_v1", "spec": spec, "winner": winner,
            "test_rows": rows, "training_row": own}


def evaluate_winner(source_root, root, task_id, *, device="cuda"):
    spec = evaluation_spec(source_root, root, task_id)
    manifest = _read(source_root, root)
    winners = testing.load_winners(spec["source_root"])
    with _lock(Path(spec["results_directory"]) / ".test.lock"):
        winner, rows, own = _rows(spec, winners, {}, manifest["generator_source_sha256"], device)
        result = _result(spec, winner, rows, own)
        _json(spec["result_path"], result)
    print(f"X_NOISE_PEAK25_TEST_COMPLETE task={task_id} new_test_banks=6 reused_test_banks=14 "
          f"result={spec['result_path']}", flush=True)
    return result


def summarize_results(source_root, root):
    source, root = _paths(source_root, root)
    manifest = _read(source, root)
    winners = testing.load_winners(source)
    specs = [evaluation_spec(source, root, task) for task in range(1, WINNER_COUNT + 1)]
    missing = [spec for spec in specs if not Path(spec["result_path"]).is_file()]
    if missing:
        ids = ",".join(str(spec["task_id"]) for spec in missing[:20])
        raise FileNotFoundError(f"Cannot summarize: {len(missing)} of 90 peak-25 evaluations missing; task IDs: {ids}")
    with _lock(root / ".summary.lock"):
        cache, rows, training, selected = {}, [], [], []
        for spec in specs:
            winner, scored, own = _rows(spec, winners, cache, manifest["generator_source_sha256"])
            if json.loads(Path(spec["result_path"]).read_text(encoding="utf-8")) != _result(spec, winner, scored, own):
                raise ValueError("Completed peak-25 evaluation differs from its fixed reports")
            rows.extend(scored)
            training.append(own)
            selected.append(winner)
        rows.sort(key=lambda row: tuple(row[key] for key in (*_TEST_KEYS, "repetition")))
        training.sort(key=lambda row: tuple(row[key] for key in (*testing._MODEL_KEYS, "repetition")))
        cells, own_cells = _aggregate(rows, _TEST_KEYS), _aggregate(training, testing._MODEL_KEYS)
        if (len(rows), len(training), len(cells), len(own_cells)) != (1800, 90, 360, 18):
            raise ValueError("Peak-25 results require 540 new + 1260 reused test rows and 90 reused training rows")
        result = {"format": "nano_graph_u_x_noise_peak25_summary_v1", "recipe": manifest,
                  "new_test_evaluations": 540, "reused_test_evaluations": 1260,
                  "cells": cells, "per_repetition": rows, "training_cells": own_cells,
                  "training_rows": training, "winners": selected}
        output = root / "results"
        files = [(output / name, _csv_bytes(values, list(values[0]))) for name, values in
                 (("summary.csv", cells), ("per_repetition.csv", rows), ("training_summary.csv", own_cells),
                  ("training_per_repetition.csv", training), ("winners.csv", selected))]
        files.append((output / "summary.json", (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()))
        for path, contents in files:
            _check_existing(path, contents)
        output.mkdir(parents=True, exist_ok=True)
        for path, contents in files:
            _atomic_write(path, contents)
    print(f"X_NOISE_PEAK25_SUMMARY_COMPLETE new_test_rows=540 reused_test_rows=1260 results={output}", flush=True)
    return result


def print_plan(source_root, root, *, stage="generate", task_id=None, workers=8):
    source, root = _paths(source_root, root)
    if stage not in ("generate", "test"):
        raise ValueError("Preview stage must be generate or test")
    selected = range(1, 91) if task_id is None else [task_id]
    specs = bank_specs(source, root)
    for task in selected:
        index = tuning._index(task, 90)
        if stage == "generate":
            spec = specs[index]
            print(f"bank={task} noise={spec['noise']:g} mode={spec['mode']} repetition={spec['repetition']} "
                  f"profile={spec['profile']} peak=25 width={banks.EXTRA_WIDTHS[spec['profile']]}n tables=3200")
            print(f"Dump={spec['dump']}")
        else:
            spec = evaluation_spec(source, root, task)
            print(f"test={task} noise={spec['noise']:g} training_mode={spec['mode']} repetition={spec['repetition']} "
                  f"training={spec['condition']} new_test_banks=6 reused_test_banks=14 own_training_reused=true")
            print(f"Winner={spec['checkpoint']}\nResults={spec['results_directory']}")
        args = ["python", "-u", "-m", "tabicl.nano_graph_u.x_noise_peak25", stage,
                "--source-root", str(source), "--root", str(root), "--task-id", str(task)]
        args += ["--workers", str(workers)] if stage == "generate" else ["--device", "cuda"]
        print("Command: " + shlex.join(args))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "generate", "check", "test", "summarize"))
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage", choices=("generate", "test"), default="generate")
    args = parser.parse_args(argv)
    if args.command in ("generate", "test") and args.task_id is None:
        parser.error(f"{args.command} requires --task-id")
    if args.command in ("check", "summarize") and args.task_id is not None:
        parser.error(f"{args.command} does not take --task-id")
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.command == "generate":
        generate_bank(args.source_root, args.root, args.task_id, workers=args.workers)
    elif args.command == "check":
        check_banks(args.source_root, args.root)
    elif args.command == "test":
        evaluate_winner(args.source_root, args.root, args.task_id, device=args.device)
    elif args.command == "summarize":
        summarize_results(args.source_root, args.root)
    else:
        print_plan(args.source_root, args.root, stage=args.stage, task_id=args.task_id, workers=args.workers)


if __name__ == "__main__":
    main()
