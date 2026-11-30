"""Resume old finite-score chunks only across the exact AUROC-check change."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from tabicl.nano_graph_u import _baseline_compat as compatibility
from tabicl.nano_graph_u.epoch_experiments import _json


def _current_manifest():
    workflow = Path(compatibility.__file__).with_name("pool_baselines.py")
    return {
        "format": "nano_graph_u_pool_baselines_v1",
        "run_mode": "full",
        "profile": {"configurations": 20, "repetitions": [1, 2, 3, 4, 5]},
        "versions": {"python": "3.11", "catboost": "1.2.10"},
        "source_sha256": {
            "workflow": hashlib.sha256(workflow.read_bytes()).hexdigest(),
            "backend": "unchanged-backend",
        },
        "banks": {"validation": {"sha256": "unchanged-bank", "stat": [100, 200]}},
        "configurations": {"catboost": [{"depth": 2}]},
        "search_seed": 0,
        "fit_seed": 42,
    }


def _previous_manifest(current, legacy=None):
    previous = copy.deepcopy(current)
    previous["source_sha256"]["workflow"] = legacy or min(
        compatibility._LEGACY_WORKFLOW_HASHES
    )
    return previous


def test_new_and_identical_manifests_use_ordinary_immutable_pinning(tmp_path):
    root = tmp_path / "new"
    current = _current_manifest()
    compatibility.pin_manifest(root, current)
    path = root / "experiment.json"
    before = path.read_bytes()
    compatibility.pin_manifest(root, current)
    assert path.read_bytes() == before
    assert not (root / compatibility._AUDIT_NAME).exists()


@pytest.mark.parametrize("legacy", sorted(compatibility._LEGACY_WORKFLOW_HASHES))
def test_exact_old_workflow_preserves_scores_and_inputs_and_records_audit(
    tmp_path, legacy
):
    root = tmp_path / "previous"
    current = _current_manifest()
    previous = _previous_manifest(current, legacy)
    _json(root / "experiment.json", previous)
    original = (root / "experiment.json").read_text()
    chunk = root / "chunks/validation/cached.json"
    chunk.parent.mkdir(parents=True)
    chunk.write_bytes(b'{"query_roc_auc":1.0}')
    bank = tmp_path / "input.h5"
    bank.write_bytes(b"original frozen bank")
    saved = {chunk: chunk.read_bytes(), bank: bank.read_bytes()}
    compatibility.pin_manifest(root, current)
    assert json.loads((root / "experiment.json").read_text()) == current
    assert all(path.read_bytes() == contents for path, contents in saved.items())
    audit = json.loads((root / compatibility._AUDIT_NAME).read_text())
    assert audit["original_manifest"] == previous
    assert audit["original_manifest_json"] == original
    assert audit["previous_source_sha256"] == previous["source_sha256"]
    assert audit["new_source_sha256"] == current["source_sha256"]
    assert audit["auc_tolerance"] == 1e-12
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    compatibility.pin_manifest(root, current)
    assert all(path.read_bytes() == data for path, data in before.items())


@pytest.mark.parametrize(
    "change", ["versions", "banks", "configurations", "fit_seed", "backend"]
)
def test_other_changes_cannot_reuse_old_scores(tmp_path, change):
    root = tmp_path / change
    current = _current_manifest()
    previous = _previous_manifest(current)
    if change == "versions":
        previous["versions"]["catboost"] = "another-version"
    elif change == "banks":
        previous["banks"]["validation"]["sha256"] = "another-bank"
    elif change == "configurations":
        previous["configurations"]["catboost"][0]["depth"] = 6
    elif change == "fit_seed":
        previous["fit_seed"] = 0
    else:
        previous["source_sha256"]["backend"] = "another-backend"
    _json(root / "experiment.json", previous)
    before = (root / "experiment.json").read_bytes()
    with pytest.raises(FileExistsError, match="different baseline settings or inputs"):
        compatibility.pin_manifest(root, current)
    assert (root / "experiment.json").read_bytes() == before
    assert not (root / compatibility._AUDIT_NAME).exists()


@pytest.mark.parametrize("legacy", ["unknown", None, 123])
def test_unknown_previous_source_is_rejected(tmp_path, legacy):
    current = _current_manifest()
    previous = _previous_manifest(current)
    previous["source_sha256"]["workflow"] = legacy
    _json(tmp_path / "experiment.json", previous)
    before = (tmp_path / "experiment.json").read_bytes()
    with pytest.raises(FileExistsError, match="different baseline experiment"):
        compatibility.pin_manifest(tmp_path, current)
    assert (tmp_path / "experiment.json").read_bytes() == before
    assert not (tmp_path / compatibility._AUDIT_NAME).exists()


def test_unrelated_future_workflow_change_is_not_automatically_approved(
    tmp_path, monkeypatch
):
    current = _current_manifest()
    workflow = Path(compatibility.__file__).with_name("pool_baselines.py")
    modified = workflow.read_bytes() + b"\n# unrelated future workflow change\n"
    previous = _previous_manifest(current)
    current["source_sha256"]["workflow"] = hashlib.sha256(modified).hexdigest()
    _json(tmp_path / "experiment.json", previous)
    actual = Path.read_bytes
    monkeypatch.setattr(
        Path, "read_bytes", lambda path: modified if path == workflow else actual(path)
    )
    with pytest.raises(ValueError, match="approved roundoff fix"):
        compatibility.pin_manifest(tmp_path, current)
    assert json.loads((tmp_path / "experiment.json").read_text()) == previous
    assert not (tmp_path / compatibility._AUDIT_NAME).exists()


def test_current_raw_source_hash_must_match_the_manifest(tmp_path):
    current = _current_manifest()
    previous = _previous_manifest(current)
    current["source_sha256"]["workflow"] = "not-the-current-file"
    _json(tmp_path / "experiment.json", previous)
    with pytest.raises(ValueError, match="approved roundoff fix"):
        compatibility.pin_manifest(tmp_path, current)
    assert json.loads((tmp_path / "experiment.json").read_text()) == previous


def test_interruption_after_audit_is_idempotently_recoverable(tmp_path, monkeypatch):
    current = _current_manifest()
    previous = _previous_manifest(current)
    _json(tmp_path / "experiment.json", previous)
    actual = compatibility._replace_manifest

    def interrupted(_path, _manifest):
        raise RuntimeError("interrupted before manifest replacement")

    monkeypatch.setattr(compatibility, "_replace_manifest", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        compatibility.pin_manifest(tmp_path, current)
    audit_path = tmp_path / compatibility._AUDIT_NAME
    audit_bytes = audit_path.read_bytes()
    assert json.loads((tmp_path / "experiment.json").read_text()) == previous
    monkeypatch.setattr(compatibility, "_replace_manifest", actual)
    compatibility.pin_manifest(tmp_path, current)
    assert json.loads((tmp_path / "experiment.json").read_text()) == current
    assert audit_path.read_bytes() == audit_bytes


def test_conflicting_existing_audit_is_never_overwritten(tmp_path):
    current = _current_manifest()
    previous = _previous_manifest(current)
    _json(tmp_path / "experiment.json", previous)
    audit = tmp_path / compatibility._AUDIT_NAME
    audit.write_bytes(b'{"different":"audit"}')
    with pytest.raises(FileExistsError):
        compatibility.pin_manifest(tmp_path, current)
    assert audit.read_bytes() == b'{"different":"audit"}'
    assert json.loads((tmp_path / "experiment.json").read_text()) == previous
