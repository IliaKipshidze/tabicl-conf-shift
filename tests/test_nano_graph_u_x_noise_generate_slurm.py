"""CPU-only X-noise bank launcher checks without a Slurm cluster."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_nano_graph_u_slurm import shell_path

pytest_plugins = ("test_nano_graph_u_slurm",)
REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/slurm_nano_graph_u_x_noise_generate.sh"


@pytest.fixture
def noise_env(tmp_path):
    env = dict(os.environ)
    for key in tuple(env):
        if key.startswith("NANO_") or key in ("SLURM_ARRAY_TASK_ID", "WORKERS"):
            env.pop(key, None)
    env.update(
        NANO_CLUSTER_ROOT=shell_path(tmp_path), NANO_REPO_DIR=shell_path(REPO),
        NANO_CONDA_ROOT=shell_path(tmp_path / "conda"),
        NANO_ENV_PATH=shell_path(tmp_path / "env"),
        NANO_X_NOISE_ROOT=shell_path(tmp_path / "new banks"),
        SLURM_CPUS_PER_TASK="8", NANO_PYTHON=shell_path(Path(sys.executable)),
        X_NOISE_TEST_LOG=shell_path(tmp_path / "arguments.txt"), X_NOISE_TEST_EXIT="0",
    )
    return env


def run_script(bash, env, *args):
    return subprocess.run([bash, str(SCRIPT), *args], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=60, check=False)


@pytest.fixture
def fake_conda(tmp_path):
    path = tmp_path / "conda/etc/profile.d/conda.sh"
    path.parent.mkdir(parents=True)
    path.write_text(
        'conda() { printf "activated\\n" > "${X_NOISE_TEST_LOG}.conda"; }\n'
        'python() { printf "%s\\n" "$@" > "${X_NOISE_TEST_LOG}"; '
        'printf "%s\\n" "${OMP_NUM_THREADS}:${MKL_NUM_THREADS}" > "${X_NOISE_TEST_LOG}.threads"; '
        'return "${X_NOISE_TEST_EXIT}"; }\n', encoding="utf-8")


def test_resource_requests_are_cpu_only_and_array_matches_new_banks():
    source = SCRIPT.read_text()
    assert source.startswith("#!/usr/bin/env bash\n")
    for line in ("#SBATCH --partition=wdr", "#SBATCH --cpus-per-task=8",
                 "#SBATCH --time=48:00:00", "#SBATCH --array=1-318%3"):
        assert line in source
    assert "%A_%a.out" in source and "%A_%a.err" in source
    assert "#SBATCH --gres" not in source and "#SBATCH --mem" not in source
    assert "NANO_POOL_ROOT" not in source and "--source-root" not in source


def test_shell_syntax(bash):
    result = subprocess.run([bash, "-n", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("task_id", ["", "0", "319", "999", "01", "1+1", "../1"])
def test_invalid_tasks_fail_before_environment_activation(bash, noise_env, fake_conda, tmp_path, task_id):
    noise_env["SLURM_ARRAY_TASK_ID"] = task_id
    result = run_script(bash, noise_env)
    assert result.returncode != 0 and "from 1 to 318" in result.stderr
    assert not (tmp_path / "arguments.txt").exists()
    assert not (tmp_path / "arguments.txt.conda").exists()


def test_submission_requires_array_task_id(bash, noise_env, fake_conda):
    result = run_script(bash, noise_env)
    assert result.returncode != 0 and "from 1 to 318" in result.stderr


@pytest.mark.parametrize("exit_code", ["0", "7"])
def test_generation_executes_once_and_propagates_failure(
    bash, noise_env, fake_conda, tmp_path, exit_code,
):
    noise_env.update(SLURM_ARRAY_TASK_ID="318", X_NOISE_TEST_EXIT=exit_code)
    result = run_script(bash, noise_env)
    assert result.returncode == int(exit_code), result.stderr
    arguments = (tmp_path / "arguments.txt").read_text().splitlines()
    assert arguments[:4] == ["-u", "-m", "tabicl.nano_graph_u.x_noise_banks", "generate"]
    options = dict(zip(arguments[4::2], arguments[5::2]))
    assert options == {"--root": noise_env["NANO_X_NOISE_ROOT"],
                       "--task-id": "318", "--workers": "8"}
    assert (tmp_path / "arguments.txt.threads").read_text().strip() == "1:1"
    assert ("X_NOISE_GENERATE_COMPLETE" in result.stdout) == (exit_code == "0")


def test_workers_follow_cpu_allocation_and_reject_oversubscription(bash, noise_env, fake_conda, tmp_path):
    noise_env.update(SLURM_ARRAY_TASK_ID="1", SLURM_CPUS_PER_TASK="12")
    result = run_script(bash, noise_env)
    assert result.returncode == 0 and (tmp_path / "arguments.txt").read_text().splitlines()[-1] == "12"
    (tmp_path / "arguments.txt").unlink()
    noise_env["WORKERS"] = "13"
    result = run_script(bash, noise_env)
    assert result.returncode != 0 and "must not exceed" in result.stderr
    assert not (tmp_path / "arguments.txt").exists()


@pytest.mark.parametrize("name", ["NANO_X_NOISE_ROOT", "NANO_REPO_DIR"])
def test_relative_paths_rejected_before_activation(bash, noise_env, fake_conda, tmp_path, name):
    noise_env.update(SLURM_ARRAY_TASK_ID="1", **{name: "relative/path"})
    result = run_script(bash, noise_env)
    assert result.returncode != 0 and "absolute path" in result.stderr
    assert not (tmp_path / "arguments.txt").exists()


def test_unknown_arguments_rejected(bash, noise_env):
    result = run_script(bash, noise_env, "--unknown")
    assert result.returncode != 0 and "Usage:" in result.stderr


def test_previous_bank_roots_are_not_used(bash, noise_env, fake_conda, tmp_path):
    noise_env.update(SLURM_ARRAY_TASK_ID="1", NANO_POOL_ROOT="unused/previous/path")
    result = run_script(bash, noise_env)
    assert result.returncode == 0, result.stderr
    assert "--source-root" not in (tmp_path / "arguments.txt").read_text()
    assert "previous/path" not in result.stdout


def test_readiness_check_uses_preview_python_without_array_id_or_activation(
    bash, noise_env, fake_conda, tmp_path,
):
    preview = tmp_path / "preview-python.sh"
    preview.write_text('#!/usr/bin/env bash\nprintf "<%s>\\n" "$@"\n', encoding="utf-8")
    preview.chmod(0o755)
    noise_env["NANO_PYTHON"] = shell_path(preview)
    before = set(tmp_path.rglob("*"))
    result = run_script(bash, noise_env, "--check")
    assert result.returncode == 0, result.stderr
    assert "<check>" in result.stdout and "<--task-id>" not in result.stdout
    assert "X_NOISE_GENERATE_COMPLETE" not in result.stdout
    assert set(tmp_path.rglob("*")) == before


def test_actual_dry_run_is_read_only_and_does_not_activate_conda(bash, noise_env, tmp_path):
    pytest.importorskip("tabicl.nano_graph_u.x_noise_banks")
    before = set(tmp_path.rglob("*"))
    result = run_script(bash, noise_env, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert set(tmp_path.rglob("*")) == before
    assert "318 new banks" in result.stdout and "freshly generated zero-noise" in result.stdout
    assert sum(line.startswith("Command:") for line in result.stdout.splitlines()) == 318
    assert "X_NOISE_GENERATE_COMPLETE" not in result.stdout


def test_dry_run_can_preview_one_task_without_conda(bash, noise_env):
    pytest.importorskip("tabicl.nano_graph_u.x_noise_banks")
    noise_env["SLURM_ARRAY_TASK_ID"] = "318"
    result = run_script(bash, noise_env, "--dry-run")
    assert result.returncode == 0, result.stderr
    commands = [line for line in result.stdout.splitlines() if line.startswith("Command:")]
    assert len(commands) == 1 and "--task-id 318" in commands[0]
    assert "--workers 8" in commands[0]
