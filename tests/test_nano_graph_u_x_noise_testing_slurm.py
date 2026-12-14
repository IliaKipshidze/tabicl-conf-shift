"""Validate fixed-winner X-noise evaluation launchers without Slurm."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_nano_graph_u_slurm import shell_path

pytest_plugins = ("test_nano_graph_u_slurm",)
REPO = Path(__file__).resolve().parents[1]


def script(stage):
    return REPO / f"scripts/slurm_nano_graph_u_x_noise_{stage}.sh"


@pytest.fixture
def evaluation_env(tmp_path):
    env = dict(os.environ)
    for key in tuple(env):
        if key.startswith("NANO_") or key == "SLURM_ARRAY_TASK_ID":
            env.pop(key, None)
    env.update(
        NANO_CLUSTER_ROOT=shell_path(tmp_path), NANO_REPO_DIR=shell_path(REPO),
        NANO_CONDA_ROOT=shell_path(tmp_path / "conda"),
        NANO_ENV_PATH=shell_path(tmp_path / "env"),
        NANO_X_NOISE_ROOT=shell_path(tmp_path / "noise experiment"),
        NANO_PYTHON=shell_path(Path(sys.executable)),
        X_NOISE_EVAL_LOG=shell_path(tmp_path / "arguments.txt"),
        X_NOISE_EVAL_EXIT="0", X_NOISE_EVAL_GPU_EXIT="0",
    )
    return env


def run_stage(bash, env, stage, *arguments):
    return subprocess.run([bash, str(script(stage)), *arguments], cwd=REPO,
                          env=env, capture_output=True, text=True, timeout=90, check=False)


@pytest.fixture
def fake_conda(tmp_path):
    path = tmp_path / "conda/etc/profile.d/conda.sh"
    path.parent.mkdir(parents=True)
    path.write_text(
        'conda() { printf "activated\\n" > "${X_NOISE_EVAL_LOG}.conda"; }\n'
        'python() { if [[ "${1:-}" == "-" ]]; then return "${X_NOISE_EVAL_GPU_EXIT}"; fi; '
        'printf "%s\\n" "$@" > "${X_NOISE_EVAL_LOG}"; '
        'printf "%s\\n" "${OMP_NUM_THREADS}:${MKL_NUM_THREADS}" > "${X_NOISE_EVAL_LOG}.threads"; '
        'return "${X_NOISE_EVAL_EXIT}"; }\n', encoding="utf-8")


@pytest.mark.parametrize("stage", ["test", "summarize"])
def test_shell_syntax(bash, stage):
    result = subprocess.run([bash, "-n", str(script(stage))], capture_output=True,
                            text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_resources_request_gpu_for_evaluation_and_cpu_for_summary():
    evaluation, summary = script("test").read_text(), script("summarize").read_text()
    for value in ("#SBATCH --partition=gpu", "#SBATCH --gres=gpu:1",
                  "#SBATCH --cpus-per-task=2", "#SBATCH --time=24:00:00",
                  "#SBATCH --array=1-90%3", "%A_%a.out", "%A_%a.err"):
        assert value in evaluation
    for value in ("#SBATCH --partition=r65257773x", "#SBATCH --cpus-per-task=1",
                  "#SBATCH --time=02:00:00", "%j.out", "%j.err"):
        assert value in summary
    assert "#SBATCH --gres" not in summary and "#SBATCH --array" not in summary
    for source in (evaluation, summary):
        assert source.startswith("#!/usr/bin/env bash\n")
        assert "set -euo pipefail" in source and "#SBATCH --mem" not in source
        assert "tabicl.nano_graph_u.x_noise_testing" in source
        for setting in ("OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1",
                        "MKL_NUM_THREADS=1", "NUMEXPR_NUM_THREADS=1"):
            assert setting in source


@pytest.mark.parametrize("task_id", ["", "0", "91", "100", "01", "1+1", "../1"])
def test_invalid_tasks_stop_before_activation(bash, evaluation_env, fake_conda, tmp_path, task_id):
    evaluation_env["SLURM_ARRAY_TASK_ID"] = task_id
    result = run_stage(bash, evaluation_env, "test")
    assert result.returncode != 0 and "from 1 to 90" in result.stderr
    assert not (tmp_path / "arguments.txt.conda").exists()
    assert not (tmp_path / "arguments.txt").exists()


def test_submission_requires_array_id(bash, evaluation_env, fake_conda):
    result = run_stage(bash, evaluation_env, "test")
    assert result.returncode != 0 and "from 1 to 90" in result.stderr


@pytest.mark.parametrize("stage", ["test", "summarize"])
@pytest.mark.parametrize("exit_code", ["0", "7"])
def test_dispatch_and_backend_failure_propagation(
    bash, evaluation_env, fake_conda, tmp_path, stage, exit_code,
):
    evaluation_env.update(SLURM_ARRAY_TASK_ID="90", X_NOISE_EVAL_EXIT=exit_code)
    result = run_stage(bash, evaluation_env, stage)
    assert result.returncode == int(exit_code), result.stderr
    arguments = (tmp_path / "arguments.txt").read_text().splitlines()
    assert arguments[:4] == ["-u", "-m", "tabicl.nano_graph_u.x_noise_testing", stage]
    options = dict(zip(arguments[4::2], arguments[5::2]))
    expected = {"--root": evaluation_env["NANO_X_NOISE_ROOT"]}
    if stage == "test":
        expected.update({"--task-id": "90", "--device": "cuda"})
    assert options == expected
    assert (tmp_path / "arguments.txt.threads").read_text().strip() == "1:1"
    marker = "X_NOISE_TEST_JOB_COMPLETE" if stage == "test" else "X_NOISE_SUMMARY_JOB_COMPLETE"
    assert (marker in result.stdout) == (exit_code == "0")


def test_gpu_preflight_failure_stops_before_scoring(bash, evaluation_env, fake_conda, tmp_path):
    evaluation_env.update(SLURM_ARRAY_TASK_ID="1", X_NOISE_EVAL_GPU_EXIT="9")
    result = run_stage(bash, evaluation_env, "test")
    assert result.returncode == 9
    assert not (tmp_path / "arguments.txt").exists()


@pytest.mark.parametrize("stage", ["test", "summarize"])
@pytest.mark.parametrize("name", ["NANO_X_NOISE_ROOT", "NANO_REPO_DIR"])
def test_relative_paths_stop_before_activation(bash, evaluation_env, fake_conda, tmp_path, stage, name):
    evaluation_env.update(SLURM_ARRAY_TASK_ID="1", **{name: "relative/path"})
    result = run_stage(bash, evaluation_env, stage)
    assert result.returncode != 0 and "absolute path" in result.stderr
    assert not (tmp_path / "arguments.txt.conda").exists()


@pytest.mark.parametrize("stage", ["test", "summarize"])
def test_unknown_arguments_rejected(bash, evaluation_env, stage):
    result = run_stage(bash, evaluation_env, stage, "--unknown")
    assert result.returncode != 0 and "Usage:" in result.stderr


@pytest.mark.parametrize("task_id", [None, "90"])
def test_preview_dispatch_is_read_only(bash, evaluation_env, fake_conda, tmp_path, task_id):
    preview = tmp_path / "preview-python.sh"
    preview.write_text('#!/usr/bin/env bash\nprintf "<%s>\\n" "$@"\n', encoding="utf-8")
    preview.chmod(0o755)
    evaluation_env["NANO_PYTHON"] = shell_path(preview)
    if task_id is not None:
        evaluation_env["SLURM_ARRAY_TASK_ID"] = task_id
    before = set(tmp_path.rglob("*"))
    result = run_stage(bash, evaluation_env, "test", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "<plan>" in result.stdout and "<test>" not in result.stdout
    assert ("<--task-id>" in result.stdout) == (task_id is not None)
    assert "X_NOISE_TEST_JOB_COMPLETE" not in result.stdout
    assert set(tmp_path.rglob("*")) == before


def test_summary_preview_needs_no_python_or_data(bash, evaluation_env, fake_conda, tmp_path):
    evaluation_env["NANO_PYTHON"] = "/missing/python"
    before = set(tmp_path.rglob("*"))
    result = run_stage(bash, evaluation_env, "summarize", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "1260 test rows in 252 cells" in result.stdout
    assert "tabicl.nano_graph_u.x_noise_testing summarize --root" in result.stdout
    assert "X_NOISE_SUMMARY_JOB_COMPLETE" not in result.stdout
    assert set(tmp_path.rglob("*")) == before


def test_actual_evaluation_preview_covers_90_winners(bash, evaluation_env, tmp_path):
    pytest.importorskip("tabicl.nano_graph_u.x_noise_testing")
    before = set(tmp_path.rglob("*"))
    result = run_stage(bash, evaluation_env, "test", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert sum(line.startswith("Command:") for line in result.stdout.splitlines()) == 90
    assert set(tmp_path.rglob("*")) == before


def test_actual_single_winner_preview(bash, evaluation_env, tmp_path):
    pytest.importorskip("tabicl.nano_graph_u.x_noise_testing")
    evaluation_env["SLURM_ARRAY_TASK_ID"] = "90"
    before = set(tmp_path.rglob("*"))
    result = run_stage(bash, evaluation_env, "test", "--dry-run")
    assert result.returncode == 0, result.stderr
    commands = [line for line in result.stdout.splitlines() if line.startswith("Command:")]
    assert len(commands) == 1 and "--task-id 90" in commands[0]
    assert set(tmp_path.rglob("*")) == before
