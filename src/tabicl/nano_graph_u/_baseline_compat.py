"""Preserve baseline progress across the approved AUROC-roundoff check fix."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path

from .epoch_experiments import _json

_LEGACY_WORKFLOW_HASHES = {
    "4af9c0d5a8a6923b06de7f483b6c6c52274f36899e75eebdf98e3c2062664a7d",
    "a66185e9a69f2334715df3d6fad558dd38ecf284f8e103f1b55a2a3ec9a7dd84",
}
_APPROVED_WORKFLOW_LF_SHA256 = (
    "96905d58f0a357f3b37e4d9398f224d160aed23cd96f1bffb67f5fa5232d5cfd"
)
_AUDIT_NAME = "auc_roundoff_compatibility.json"


def _replace_manifest(path, manifest):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(
                (
                    json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False)
                    + "\n"
                ).encode()
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def pin_manifest(root, manifest):
    """Pin an unchanged experiment, admitting only this exact validation fix.

    Call while holding the experiment's workflow lock. The former validation
    accepted only scores already inside [0, 1], so all committed chunks retain
    their meaning when the new check tolerates and clamps AUROC roundoff.
    """
    root = Path(root)
    path = root / "experiment.json"
    if not path.exists():
        _json(path, manifest)
        return
    original_json = path.read_text(encoding="utf-8")
    previous = json.loads(original_json)
    if previous == manifest:
        _json(path, manifest)
        return
    old_sources = previous.get("source_sha256", {})
    new_sources = manifest.get("source_sha256", {})
    if (
        not isinstance(old_sources, dict)
        or not isinstance(new_sources, dict)
        or old_sources.get("workflow") not in _LEGACY_WORKFLOW_HASHES
    ):
        raise FileExistsError(
            f"Refusing to resume a different baseline experiment: {path}"
        )
    compatible = copy.deepcopy(previous)
    compatible["source_sha256"]["workflow"] = new_sources.get("workflow")
    if compatible != manifest:
        raise FileExistsError(
            f"Refusing to resume with different baseline settings or inputs: {path}"
        )
    workflow = Path(__file__).with_name("pool_baselines.py").read_bytes()
    if (
        hashlib.sha256(workflow).hexdigest() != new_sources.get("workflow")
        or hashlib.sha256(workflow.replace(b"\r\n", b"\n")).hexdigest()
        != _APPROVED_WORKFLOW_LF_SHA256
    ):
        raise ValueError(
            "Automatic AUROC compatibility is limited to the approved roundoff fix"
        )
    _json(
        root / _AUDIT_NAME,
        {
            "format": "nano_graph_u_baseline_auc_roundoff_compatibility_v1",
            "original_manifest": previous,
            "original_manifest_json": original_json,
            "previous_source_sha256": old_sources,
            "new_source_sha256": new_sources,
            "auc_tolerance": 1e-12,
        },
    )
    # Persist the audit first, so an interruption leaves enough information for
    # an identical retry without rewriting any scores or input banks.
    _replace_manifest(path, manifest)
    print(
        f"BASELINE_ROUNDOFF_COMPATIBILITY previous={old_sources['workflow']} "
        f"current={new_sources['workflow']} cached_scores=retained",
        flush=True,
    )
