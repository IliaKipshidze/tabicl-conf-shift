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
BANK_COUNT = GENERATION_TASK_COUNT = 318
_FORMAT = "nano_graph_u_x_noise_banks_v2"


def _paths(root):
    root = Path(root).expanduser().resolve()
    repository = Path(__file__).resolve().parents[3]
    protected_roots = (repository, repository.parent / "tabicl-conf-shift-common-support-experiment",
                       repository.parent / "tabicl-conf-shift-common-support-baselines")
    for protected in protected_roots:
        if (root == Path(root.anchor)
                or root == protected or root in protected.parents or protected in root.parents):
            raise ValueError("New experiment root must be separate from existing experiments and the repository")
    return root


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


def bank_specs(root):
    """Describe all 318 freshly generated banks, one per Slurm array task."""
    root = _paths(root)
    banks = []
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
                directory = root / "data" / f"noise_{noise:g}".replace(".", "p") / mode
                directory /= "validation" if repetition is None else f"rep_{repetition}"
                dump = str(directory / f"{profile}_{split}_seed{seed}_{steps}steps_b32_r150_f5.h5")
                banks.append({"bank_id": len(banks) + 1, "task_id": len(banks) + 1,
                              "noise": noise, "mode": mode, "profile": profile, "split": split,
                              "repetition": repetition, "seed": seed, "steps": steps,
                              "dump": dump})
    assert len(banks) == BANK_COUNT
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


def _validate_bank(spec, *, fingerprint=None):
    loader = NanoPriorDumpLoader(spec["dump"], batch_size=BATCH_SIZE)
    expected = _expected_metadata(spec)
    if fingerprint is not None:
        expected["generator_source_sha256"] = fingerprint
    if loader.metadata != expected:
        raise ValueError(f"Bank has different generation settings: {spec['dump']}")
    if not 0 <= loader.committed_steps <= spec["steps"]:
        raise ValueError(f"Invalid committed batch count: {spec['dump']}")
    return loader


def _recipe(root, banks, fingerprint):
    return {"format": _FORMAT, "root": str(root), "generation_policy": "all_banks_fresh",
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
            "banks": banks}


def _initialize(root):
    root = _paths(root)
    banks = bank_specs(root)
    recipe = _recipe(root, banks, _generator_source_sha256())
    with _lock(root / ".experiment.lock", blocking=True):
        if not (root / "experiment.json").exists() and any(
            path.name != ".experiment.lock" for path in root.iterdir()
        ):
            raise ValueError("New experiment directory already contains unrelated files")
        _json(root / "experiment.json", recipe)
    return root, banks


def generate_bank(root, task_id, *, workers=8):
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    banks = bank_specs(root)
    spec = _task(banks, task_id)
    root, _ = _initialize(root)
    path = Path(spec["dump"])
    with _lock(root / "locks" / f"bank_{task_id}.lock"):
        exists = path.exists()
        loader = _validate_bank(spec) if exists else None
        if loader is None or loader.committed_steps < spec["steps"]:
            print(f"X_NOISE_BANK_START task={task_id} noise={spec['noise']:g} "
                  f"mode={spec['mode']} profile={spec['profile']} split={spec['split']} "
                  f"tables={spec['steps'] * BATCH_SIZE} dump={path}", flush=True)
            generate_dump(path, steps=spec["steps"], batch_size=BATCH_SIZE, seed=spec["seed"],
                          prior_config=prior_config(spec["profile"], spec["mode"], spec["noise"]),
                          rows=ROWS, features=FEATURES, min_train_size=0.3,
                          max_train_size=0.9, n_jobs=1, workers=workers, resume=exists)
        if _validate_bank(spec).committed_steps != spec["steps"]:
            raise ValueError(f"Generation did not complete: {path}")
    print(f"X_NOISE_BANK_COMPLETE task={task_id} tables={spec['steps'] * BATCH_SIZE} dump={path}", flush=True)
    return spec


def check_banks(root):
    root = _paths(root)
    manifest = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    fingerprint = manifest.get("generator_source_sha256", "")
    if (not isinstance(fingerprint, str) or len(fingerprint) != 64
            or any(character not in "0123456789abcdef" for character in fingerprint)):
        raise ValueError("Experiment has no valid recorded generator version")
    banks = bank_specs(root)
    expected = _recipe(root, banks, fingerprint)
    if manifest != expected:
        raise ValueError("Experiment manifest does not match the fresh-bank plan")
    failures = []
    for spec in banks:
        try:
            loader = _validate_bank(spec, fingerprint=fingerprint)
            if loader.committed_steps != spec["steps"]:
                failures.append(f"task={spec['task_id']} partial={loader.committed_steps}/{spec['steps']}")
        except (OSError, ValueError, KeyError) as error:
            failures.append(f"task={spec['task_id']} {error}")
    if failures:
        raise ValueError(f"{len(failures)} generation tasks are missing, incomplete or incompatible:\n"
                         + "\n".join(failures[:10]))
    print(f"X_NOISE_BANKS_READY total={BANK_COUNT} generated={GENERATION_TASK_COUNT}", flush=True)
    return manifest


def print_plan(root, task_id=None, *, workers=8):
    root = _paths(root)
    banks = bank_specs(root)
    print(f"Experiment={root}\nBanks: total={BANK_COUNT} freshly_generated={GENERATION_TASK_COUNT}")
    selected = [_task(banks, task_id)] if task_id is not None else banks
    for spec in selected:
        print(f"bank={spec['task_id']} noise={spec['noise']:g} graph_u_mode={spec['mode']} "
              f"repetition={spec['repetition'] or 'shared'} split={spec['split']} "
              f"profile={spec['profile']} seed={spec['seed']} batches={spec['steps']} "
              f"tables={spec['steps'] * BATCH_SIZE} workers={workers}")
        print(f"Dump={spec['dump']}")
        args = ["python", "-u", "-m", "tabicl.nano_graph_u.x_noise_banks", "generate",
                "--root", str(root),
                "--task-id", str(spec["task_id"]), "--workers", str(workers)]
        print("Command: " + shlex.join(args))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "generate", "check"))
    parser.add_argument("--root", required=True)
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.stage == "generate":
        if args.task_id is None:
            parser.error("generate requires --task-id")
        generate_bank(args.root, args.task_id, workers=args.workers)
    elif args.stage == "check":
        check_banks(args.root)
    else:
        print_plan(args.root, args.task_id, workers=args.workers)


if __name__ == "__main__":
    main()
