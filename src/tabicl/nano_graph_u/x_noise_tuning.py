"""Train and select Nano candidates on the common-support X-noise banks."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

import torch

from . import x_noise_banks as banks
from .epoch_experiments import _check_report, _json
from .evaluate import evaluate_checkpoint
from .sampled import _lock
from .select import _atomic_write, _check_existing, _retain_checkpoint
from .summarize_tests import _csv_bytes
from .test_winners import _digest
from .train import BATCH_ORDER_SCHEME, PAPER_MODEL_CONFIG, train_model
from .tune import LEARNING_RATES

WINNER_COUNT = len(banks.NOISE_LEVELS) * len(banks.MODES) * len(banks.REPETITIONS) * len(banks.TRAIN_PROFILES)
TRIAL_COUNT = WINNER_COUNT * len(LEARNING_RATES)


def _index(task_id, count):
    if isinstance(task_id, bool) or not isinstance(task_id, int) or not 1 <= task_id <= count:
        raise ValueError(f"task_id must be an integer from 1 to {count}")
    return task_id - 1


def _bank(spec, split):
    repetition = None if split == "validation" else spec["repetition"]
    return next(bank for bank in banks.bank_specs(spec["root"])
                if (bank["noise"], bank["mode"], bank["profile"], bank["split"], bank["repetition"])
                == (spec["noise"], spec["mode"], spec["condition"], split, repetition))


def _setting(root, task_id):
    noise_index, local = divmod(_index(task_id, WINNER_COUNT), 30)
    mode_index, local = divmod(local, 15)
    repetition_index, profile_index = divmod(local, 3)
    spec = {"root": str(banks._paths(root)), "noise": banks.NOISE_LEVELS[noise_index],
            "mode": banks.MODES[mode_index], "condition": banks.TRAIN_PROFILES[profile_index],
            "repetition": repetition_index + 1, "model_seed": 42 + repetition_index,
            "epochs": 1, "total_steps": banks.TRAIN_STEPS}
    return {**spec, "train_dump": _bank(spec, "train")["dump"],
            "validation_dump": _bank(spec, "validation")["dump"]}


def _suffix(spec):
    return (Path(f"noise_{spec['noise']:g}".replace(".", "p")) / spec["mode"]
            / f"rep_{spec['repetition']}" / spec["condition"])


def trial_spec(root, task_id):
    model_index, lr_index = divmod(_index(task_id, TRIAL_COUNT), len(LEARNING_RATES))
    spec = _setting(root, model_index + 1)
    rate = LEARNING_RATES[lr_index]
    directory = Path(spec["root"]) / "checkpoints" / _suffix(spec) / f"lr_{rate:g}".replace(".", "p")
    return {**spec, "task_id": task_id, "lr_index": lr_index, "learning_rate": rate,
            "directory": str(directory), "checkpoint_dir": str(directory / "checkpoints"),
            "result_path": str(directory / "validation.json")}


def winner_spec(root, task_id):
    spec = _setting(root, task_id)
    directory = Path(spec["root"]) / "winners" / _suffix(spec)
    return {**spec, "task_id": task_id, "directory": str(directory),
            "checkpoint": str(directory / "model.pt")}


def read_manifest(root):
    """Read the generation recipe without modifying it or opening any test bank."""
    root = banks._paths(root)
    manifest = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    fingerprint = manifest.get("generator_source_sha256", "")
    if (not isinstance(fingerprint, str) or len(fingerprint) != 64
            or any(character not in "0123456789abcdef" for character in fingerprint)):
        raise ValueError("Experiment has no valid recorded generator version")
    if manifest != banks._recipe(root, banks.bank_specs(root), fingerprint):
        raise ValueError("Generation manifest does not match the fresh X-noise bank plan")
    return manifest


def _training_recipe(manifest):
    return {"format": "nano_graph_u_x_noise_tuning_v1",
            "generator_source_sha256": manifest["generator_source_sha256"],
            "noise_levels": list(banks.NOISE_LEVELS), "modes": list(banks.MODES),
            "conditions": list(banks.TRAIN_PROFILES), "repetitions": list(banks.REPETITIONS),
            "learning_rates": list(LEARNING_RATES), "model_seed_rule": "41 + repetition",
            "epochs": 1, "train_steps": banks.TRAIN_STEPS, "batch_size": banks.BATCH_SIZE,
            "rows": banks.ROWS, "features": banks.FEATURES,
            "model_config": PAPER_MODEL_CONFIG, "shuffle_batches": True,
            "batch_order_scheme": BATCH_ORDER_SCHEME,
            "selection_metric": "matching_validation_roc_auc", "tie_break": "smaller_learning_rate"}


def _pin_recipe(root, manifest):
    with _lock(Path(root) / ".tuning.lock", blocking=True):
        _json(Path(root) / "tuning.json", _training_recipe(manifest))


def _validate_bank(spec, split, fingerprint):
    bank = _bank(spec, split)
    loader = banks._validate_bank(bank, fingerprint=fingerprint)
    if loader.committed_steps != bank["steps"]:
        raise ValueError(f"Incomplete {split} bank: {loader.committed_steps}/{bank['steps']}: {bank['dump']}")
    return {**bank, "metadata": loader.metadata}


def _checkpoint(path, spec, training, cache):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"seed": spec["model_seed"], "batch_size": banks.BATCH_SIZE,
                "learning_rate": spec["learning_rate"], "optimizer": "schedulefree.AdamWScheduleFree",
                "weight_decay": 0.0, "gradient_clip_norm": 1.0, "loss": "query_cross_entropy",
                "precision": "float32", "dump_path": training["dump"],
                "dump_sha256": _digest(Path(training["dump"]), cache),
                "shuffle_batches": True, "batch_order_scheme": BATCH_ORDER_SCHEME}
    if (payload.get("format") != "nano_graph_u_v1" or payload.get("step") != banks.TRAIN_STEPS
            or payload.get("model_config") != PAPER_MODEL_CONFIG
            or payload.get("dump_metadata") != training["metadata"]
            or payload.get("prior_config") != training["metadata"]["prior_config"]
            or payload.get("train_config") != expected):
        raise ValueError("Checkpoint differs from the expected prior, bank, seed, LR or one-epoch budget")


def _trial_result(spec, training, validation, cache):
    result = json.loads(Path(spec["result_path"]).read_text(encoding="utf-8"))
    if result.get("format") != "nano_graph_u_x_noise_trial_v1" or result.get("trial") != spec:
        raise ValueError("Validation result belongs to a different X-noise candidate")
    checkpoint = Path(spec["checkpoint_dir"]) / "latest.pt"
    _checkpoint(checkpoint, spec, training, cache)
    _check_report(result["validation_report"], checkpoint, validation, banks.TRAIN_STEPS, cache,
                  task_count=banks.EVAL_STEPS * banks.BATCH_SIZE)
    return result


def run_trial(root, task_id, *, device="cuda"):
    spec = trial_spec(root, task_id)
    root = Path(spec["root"])
    manifest = read_manifest(root)
    fingerprint = manifest["generator_source_sha256"]
    training = _validate_bank(spec, "train", fingerprint)
    validation = _validate_bank(spec, "validation", fingerprint)
    _pin_recipe(root, manifest)
    with _lock(Path(spec["directory"]) / ".trial.lock"):
        cache = {}
        if not Path(spec["result_path"]).exists():
            checkpoint_dir = Path(spec["checkpoint_dir"])
            checkpoint = train_model(
                spec["train_dump"], checkpoint_dir, steps=banks.TRAIN_STEPS, epochs=1,
                shuffle_batches=True, batch_size=banks.BATCH_SIZE, seed=spec["model_seed"],
                device=device, learning_rate=spec["learning_rate"], save_every=250, log_every=25,
                resume=(checkpoint_dir / "latest.pt").is_file())
            _checkpoint(checkpoint, spec, training, cache)
            report = evaluate_checkpoint(checkpoint, spec["validation_dump"],
                                         batch_size=banks.BATCH_SIZE, device=device)
            _check_report(report, checkpoint, validation, banks.TRAIN_STEPS, cache,
                          task_count=banks.EVAL_STEPS * banks.BATCH_SIZE)
            _json(spec["result_path"], {"format": "nano_graph_u_x_noise_trial_v1",
                                        "trial": spec, "validation_report": report})
        result = _trial_result(spec, training, validation, cache)
    print(f"X_NOISE_TRIAL_COMPLETE task={task_id} noise={spec['noise']:g} "
          f"mode={spec['mode']} repetition={spec['repetition']} condition={spec['condition']} "
          f"lr={spec['learning_rate']:g} validation_auroc={result['validation_report']['metrics']['roc_auc']:.6f}",
          flush=True)
    return result


def select_winners(root):
    """Require all candidates, then select independently using matching validation."""
    root = banks._paths(root)
    manifest = read_manifest(root)
    specs = [trial_spec(root, task) for task in range(1, TRIAL_COUNT + 1)]
    missing = [spec for spec in specs if not Path(spec["result_path"]).is_file()]
    if missing:
        ids = ",".join(str(spec["task_id"]) for spec in missing[:20])
        raise FileNotFoundError(f"Cannot select: {len(missing)} of {TRIAL_COUNT} validation results missing; "
                                f"array task IDs: {ids}; first: {missing[0]['result_path']}")
    _pin_recipe(root, manifest)
    with _lock(root / ".selection.lock"):
        cache, winners = {}, []
        inputs = {}
        for task_id in range(1, WINNER_COUNT + 1):
            spec = winner_spec(root, task_id)
            inputs[task_id] = tuple(_validate_bank(spec, split, manifest["generator_source_sha256"])
                                   for split in ("train", "validation"))
        results = [_trial_result(spec, *inputs[(spec["task_id"] - 1) // len(LEARNING_RATES) + 1], cache)
                   for spec in specs]
        for task_id in range(1, WINNER_COUNT + 1):
            spec = winner_spec(root, task_id)
            candidates = results[(task_id - 1) * len(LEARNING_RATES):task_id * len(LEARNING_RATES)]
            selected = max(candidates, key=lambda result: (result["validation_report"]["metrics"]["roc_auc"],
                                                           -result["trial"]["learning_rate"]))
            trial, report = selected["trial"], selected["validation_report"]
            winners.append({**spec, "learning_rate": trial["learning_rate"],
                            "validation_roc_auc": report["metrics"]["roc_auc"],
                            "source_checkpoint": report["checkpoint"],
                            "checkpoint_sha256": report["checkpoint_sha256"],
                            "validation_dump_sha256": report["dump_sha256"],
                            "train_dump_sha256": _digest(Path(spec["train_dump"]), cache)})
        result = {"format": "nano_graph_u_x_noise_winners_v1", "recipe": _training_recipe(manifest),
                  "trial_count": TRIAL_COUNT, "winner_count": WINNER_COUNT, "winners": winners}
        directory = root / "winners"
        columns = ("task_id", "noise", "mode", "condition", "repetition", "model_seed",
                   "learning_rate", "validation_roc_auc", "checkpoint")
        summary = _csv_bytes([{key: winner[key] for key in columns} for winner in winners], columns)
        # Refuse incompatible retained outputs before publishing any selection.
        outputs = [(directory / "winners.json", result)]
        outputs += [(Path(winner["directory"]) / "winner.json", winner) for winner in winners]
        for path, value in outputs:
            _check_existing(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
        _check_existing(directory / "summary.csv", summary)
        for winner in winners:
            path = Path(winner["checkpoint"])
            if path.exists() and _digest(path, cache) != winner["checkpoint_sha256"]:
                raise FileExistsError(f"Refusing to replace a different winner: {path}")
        for winner in winners:
            _retain_checkpoint(Path(winner["source_checkpoint"]), Path(winner["checkpoint"]),
                               winner["checkpoint_sha256"])
            _json(Path(winner["directory"]) / "winner.json", winner)
            print(f"noise={winner['noise']:g} mode={winner['mode']} rep={winner['repetition']} "
                  f"condition={winner['condition']} lr={winner['learning_rate']:g} "
                  f"validation_auroc={winner['validation_roc_auc']:.6f}", flush=True)
        _json(directory / "winners.json", result)
        _atomic_write(directory / "summary.csv", summary)
    print(f"X_NOISE_SELECTION_COMPLETE winners={WINNER_COUNT} manifest={directory / 'winners.json'}", flush=True)
    return result


def print_plan(root, task_id=None):
    """Preview candidate paths without opening banks or creating any files."""
    selected = range(1, TRIAL_COUNT + 1) if task_id is None else [task_id]
    for candidate in selected:
        spec = trial_spec(root, candidate)
        print(f"trial={candidate} noise={spec['noise']:g} graph_u_mode={spec['mode']} "
              f"repetition={spec['repetition']} condition={spec['condition']} "
              f"learning_rate={spec['learning_rate']:g} model_seed={spec['model_seed']} epochs=1 updates=2500")
        print(f"Train={spec['train_dump']}\nValidation={spec['validation_dump']}\nCandidate={spec['directory']}")
        print("Command: " + shlex.join(["python", "-u", "-m", "tabicl.nano_graph_u.x_noise_tuning", "trial",
                                       "--root", spec["root"], "--task-id", str(candidate), "--device", "cuda"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "trial", "select"))
    parser.add_argument("--root", required=True)
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.stage == "trial":
        if args.task_id is None:
            parser.error("trial requires --task-id")
        run_trial(args.root, args.task_id, device=args.device)
    elif args.stage == "select":
        if args.task_id is not None:
            parser.error("select does not take --task-id")
        select_winners(args.root)
    else:
        print_plan(args.root, args.task_id)


if __name__ == "__main__":
    main()
