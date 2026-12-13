"""Generate common-support X-noise banks and additional held-out shift profiles."""

from __future__ import annotations

import argparse
import json
import shlex
from dataclasses import replace
from pathlib import Path

from . import pool_experiment as pool
from .data import (
    NanoPriorDumpLoader,
    _generator_source_sha256,
    _matches_frozen_metadata,
    _metadata,
    generate_dump,
)
from .epoch_experiments import _json
from .sampled import _lock

NOISE_LEVELS = (0.0, 0.5, 2.0)
MODES = pool.MODES
REPETITIONS = pool.REPETITIONS
TRAIN_PROFILES = ("uniform", "shift", "mixed")
TEST_PROFILES = (*TRAIN_PROFILES, "shift_std_0p2", "shift_std_0p1", "shift_std_0p05", "mixed_stronger")
EXTRA_WIDTHS = {"shift_std_0p2": 0.2, "shift_std_0p1": 0.1, "shift_std_0p05": 0.05}
STRONGER_MIXED_WIDTHS = (0.2, 0.1, 0.05)
ROWS, FEATURES, BATCH_SIZE = pool.ROWS, pool.FEATURES, pool.BATCH_SIZE
TRAIN_STEPS, EVAL_STEPS = pool.TRAIN_STEPS, pool.EVAL_STEPS
BANK_COUNT, REUSED_BANK_COUNT, GENERATION_TASK_COUNT = 318, 66, 252
_FORMAT = "nano_graph_u_x_noise_banks_v1"


def _paths(root, source_root):
    root, source = (Path(value).expanduser().resolve() for value in (root, source_root))
    repository = Path(__file__).resolve().parents[3]
    for protected in (source, repository):
        if (root == Path(root.anchor) or protected == Path(protected.anchor)
                or root == protected or root in protected.parents or protected in root.parents):
            raise ValueError("New experiment root must be separate from the source banks and repository")
    return root, source


def prior_config(profile, mode, noise):
    if profile not in TEST_PROFILES or mode not in MODES:
        raise ValueError("Unknown common-support profile or graph mode")
    if isinstance(noise, bool) or noise not in NOISE_LEVELS:
        raise ValueError("X noise must be one of 0, 0.5, 2")
    base = profile if profile in TRAIN_PROFILES else "mixed" if profile == "mixed_stronger" else "shift"
    changes = {"graph_u_x_noise_std_fraction": float(noise)}
    if profile in EXTRA_WIDTHS:
        changes["graph_u_pool_std_fraction"] = EXTRA_WIDTHS[profile]
    if profile == "mixed_stronger":
        changes["graph_u_pool_mixed_std_fractions"] = STRONGER_MIXED_WIDTHS
    return replace(pool.prior_config(base, mode), **changes)


def bank_specs(root, source_root):
    """Describe 318 banks; only the 252 new banks receive Slurm task IDs."""
    root, source = _paths(root, source_root)
    banks, task_id = [], 0
    for noise in NOISE_LEVELS:
        for mode in MODES:
            cases = [(split, profile, repetition)
                     for repetition in REPETITIONS
                     for split, profiles in (("train", TRAIN_PROFILES), ("test", TEST_PROFILES))
                     for profile in profiles]
            cases += [("validation", profile, None) for profile in TRAIN_PROFILES]
            for split, profile, repetition in cases:
                steps = TRAIN_STEPS if split == "train" else EVAL_STEPS
                seed = 3001 if split == "validation" else (1000 if split == "train" else 2000) + repetition
                reused = noise == 0 and profile in TRAIN_PROFILES
                if reused:
                    dump = pool._bank(source, mode, profile, split, repetition)["dump"]
                    bank_task_id = None
                else:
                    task_id += 1
                    bank_task_id = task_id
                    directory = root / "data" / f"noise_{noise:g}".replace(".", "p") / mode
                    directory /= "validation" if repetition is None else f"rep_{repetition}"
                    dump = str(directory / f"{profile}_{split}_seed{seed}_{steps}steps_b32_r150_f5.h5")
                banks.append({"bank_id": len(banks) + 1, "task_id": bank_task_id,
                              "noise": noise, "mode": mode, "profile": profile, "split": split,
                              "repetition": repetition, "seed": seed, "steps": steps,
                              "dump": str(dump), "reused": reused})
    assert len(banks) == BANK_COUNT and task_id == GENERATION_TASK_COUNT
    return banks


def _task(banks, task_id):
    if isinstance(task_id, bool) or not isinstance(task_id, int) or not 1 <= task_id <= GENERATION_TASK_COUNT:
        raise ValueError(f"task_id must be an integer from 1 to {GENERATION_TASK_COUNT}")
    return next(bank for bank in banks if bank["task_id"] == task_id)


def _expected_metadata(spec):
    return _metadata(prior_config(spec["profile"], spec["mode"], spec["noise"]),
                     steps=spec["steps"], batch_size=BATCH_SIZE, seed=spec["seed"],
                     rows=ROWS, features=FEATURES, min_train_size=0.3,
                     max_train_size=0.9, n_jobs=1)


def _validate_bank(spec, *, for_generation=False, fingerprint=None):
    loader = NanoPriorDumpLoader(spec["dump"], batch_size=BATCH_SIZE)
    expected = _expected_metadata(spec)
    if fingerprint is not None:
        expected["generator_source_sha256"] = fingerprint
    matches = (loader.metadata == expected if for_generation or fingerprint is not None
               else _matches_frozen_metadata(loader.metadata, expected))
    if not matches:
        raise ValueError(f"Bank has different generation settings: {spec['dump']}")
    if not 0 <= loader.committed_steps <= spec["steps"]:
        raise ValueError(f"Invalid committed batch count: {spec['dump']}")
    return loader


def _source_records(banks):
    records = []
    for spec in banks:
        if not spec["reused"]:
            continue
        loader = _validate_bank(spec)
        if loader.committed_steps != spec["steps"]:
            raise ValueError(f"Existing zero-noise bank is incomplete: {spec['dump']}")
        stat = Path(spec["dump"]).stat()
        records.append({"bank_id": spec["bank_id"], "dump": spec["dump"],
                        "metadata": loader.metadata, "size_bytes": stat.st_size,
                        "mtime_ns": stat.st_mtime_ns})
    return records


def _recipe(root, source, banks, sources, fingerprint):
    return {"format": _FORMAT, "root": str(root), "source_root": str(source),
            "noise_levels": list(NOISE_LEVELS), "modes": list(MODES),
            "repetitions": list(REPETITIONS), "rows": ROWS, "features": FEATURES,
            "batch_size": BATCH_SIZE, "train_tasks": TRAIN_STEPS * BATCH_SIZE,
            "evaluation_tasks": EVAL_STEPS * BATCH_SIZE, "peak_percentile": 75.0,
            "train_profiles": list(TRAIN_PROFILES), "test_profiles": list(TEST_PROFILES),
            "original_mixed_widths": [0.2, 0.5, 1.0],
            "additional_ood_widths": EXTRA_WIDTHS,
            "additional_mixed_widths": list(STRONGER_MIXED_WIDTHS),
            "mixed_component_probabilities": [0.25] * 4,
            "generator_source_sha256": fingerprint,
            "banks": banks, "reused_sources": sources}


def _initialize(root, source_root):
    root, source = _paths(root, source_root)
    banks = bank_specs(root, source)
    sources = _source_records(banks)
    recipe = _recipe(root, source, banks, sources, _generator_source_sha256())
    with _lock(root / ".experiment.lock", blocking=True):
        if not (root / "experiment.json").exists() and any(
            path.name != ".experiment.lock" for path in root.iterdir()
        ):
            raise ValueError("New experiment directory already contains unrelated files")
        _json(root / "experiment.json", recipe)
    return root, source, banks


def generate_bank(root, source_root, task_id, *, workers=8):
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    banks = bank_specs(root, source_root)
    spec = _task(banks, task_id)
    root, _, _ = _initialize(root, source_root)
    path = Path(spec["dump"])
    with _lock(root / "locks" / f"bank_{task_id}.lock"):
        exists = path.exists()
        loader = _validate_bank(spec, for_generation=True) if exists else None
        if loader is None or loader.committed_steps < spec["steps"]:
            print(f"X_NOISE_BANK_START task={task_id} noise={spec['noise']:g} "
                  f"mode={spec['mode']} profile={spec['profile']} split={spec['split']} "
                  f"tables={spec['steps'] * BATCH_SIZE} dump={path}", flush=True)
            generate_dump(path, steps=spec["steps"], batch_size=BATCH_SIZE, seed=spec["seed"],
                          prior_config=prior_config(spec["profile"], spec["mode"], spec["noise"]),
                          rows=ROWS, features=FEATURES, min_train_size=0.3,
                          max_train_size=0.9, n_jobs=1, workers=workers, resume=exists)
        if _validate_bank(spec, for_generation=True).committed_steps != spec["steps"]:
            raise ValueError(f"Generation did not complete: {path}")
    print(f"X_NOISE_BANK_COMPLETE task={task_id} tables={spec['steps'] * BATCH_SIZE} dump={path}", flush=True)
    return spec


def check_banks(root, source_root):
    root, source = _paths(root, source_root)
    manifest = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    fingerprint = manifest.get("generator_source_sha256", "")
    if (not isinstance(fingerprint, str) or len(fingerprint) != 64
            or any(character not in "0123456789abcdef" for character in fingerprint)):
        raise ValueError("Experiment has no valid recorded generator version")
    banks = bank_specs(root, source)
    expected = _recipe(root, source, banks, _source_records(banks), fingerprint)
    if manifest != expected:
        raise ValueError("Experiment manifest or reused source banks have changed")
    failures = []
    for spec in banks:
        if spec["reused"]:
            continue
        try:
            loader = _validate_bank(spec, fingerprint=fingerprint)
            if loader.committed_steps != spec["steps"]:
                failures.append(f"task={spec['task_id']} partial={loader.committed_steps}/{spec['steps']}")
        except (OSError, ValueError, KeyError) as error:
            failures.append(f"task={spec['task_id']} {error}")
    if failures:
        raise ValueError(f"{len(failures)} generation tasks are missing, incomplete or incompatible:\n"
                         + "\n".join(failures[:10]))
    print(f"X_NOISE_BANKS_READY total={BANK_COUNT} reused={REUSED_BANK_COUNT} "
          f"generated={GENERATION_TASK_COUNT}", flush=True)
    return manifest


def print_plan(root, source_root, task_id=None, *, workers=8):
    root, source = _paths(root, source_root)
    banks = bank_specs(root, source)
    print(f"Experiment={root}\nExisting zero-noise banks={source}\n"
          f"Banks: total={BANK_COUNT} reused={REUSED_BANK_COUNT} new={GENERATION_TASK_COUNT}")
    selected = [_task(banks, task_id)] if task_id is not None else [bank for bank in banks if not bank["reused"]]
    for spec in selected:
        print(f"bank={spec['task_id']} noise={spec['noise']:g} graph_u_mode={spec['mode']} "
              f"repetition={spec['repetition'] or 'shared'} split={spec['split']} "
              f"profile={spec['profile']} seed={spec['seed']} batches={spec['steps']} "
              f"tables={spec['steps'] * BATCH_SIZE} workers={workers}")
        print(f"Dump={spec['dump']}")
        args = ["python", "-u", "-m", "tabicl.nano_graph_u.x_noise_banks", "generate",
                "--root", str(root), "--source-root", str(source),
                "--task-id", str(spec["task_id"]), "--workers", str(workers)]
        print("Command: " + shlex.join(args))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "generate", "check"))
    parser.add_argument("--root", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.stage == "generate":
        if args.task_id is None:
            parser.error("generate requires --task-id")
        generate_bank(args.root, args.source_root, args.task_id, workers=args.workers)
    elif args.stage == "check":
        check_banks(args.root, args.source_root)
    else:
        print_plan(args.root, args.source_root, args.task_id, workers=args.workers)


if __name__ == "__main__":
    main()
