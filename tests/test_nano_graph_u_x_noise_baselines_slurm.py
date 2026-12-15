"""CPU-only baseline launcher checks without submitting cluster jobs."""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import pytest
from test_nano_graph_u_slurm import shell_path

pytest_plugins = ("test_nano_graph_u_slurm",)
REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/slurm_nano_graph_u_x_noise_baselines.sh"


@pytest.fixture
def baseline_env(tmp_path):
    env = dict(os.environ)
    for key in tuple(env):
        if key.startswith("NANO_") or key in ("SLURM_CPUS_PER_TASK", "WORKERS", "RUN_MODE"):
            env.pop(key, None)
    env.update(NANO_CLUSTER_ROOT=shell_path(tmp_path), NANO_REPO_DIR=shell_path(REPO),
               NANO_CONDA_ROOT=shell_path(tmp_path / "conda"), NANO_ENV_PATH=shell_path(tmp_path / "env"),
               NANO_X_NOISE_ROOT=shell_path(tmp_path / "original banks"),
               NANO_X_NOISE_PEAK25_ROOT=shell_path(tmp_path / "peak25 banks"),
               NANO_X_NOISE_BASELINE_ROOT=shell_path(tmp_path / "baseline results"),
               SLURM_CPUS_PER_TASK="25", BASELINE_TEST_LOG=shell_path(tmp_path / "arguments.txt"),
               BASELINE_TEST_EXIT="0", BASELINE_TEST_IMPORT_EXIT="0")
    return env


def run(bash, env, *args):
    return subprocess.run([bash, str(SCRIPT), *args], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=30, check=False)


def command(output):
    lines = [line for line in output.splitlines() if line.startswith("Command:")]
    assert len(lines) == 1
    return shlex.split(lines[0].removeprefix("Command:"))


@pytest.fixture
def fake_environment(tmp_path):
    path = tmp_path / "conda/etc/profile.d/conda.sh"
    path.parent.mkdir(parents=True)
    path.write_text(
        'conda() { printf "activated\\n" > "${BASELINE_TEST_LOG}.conda"; }\n'
        'python() { if [[ "${1:-}" == "-" ]]; then return "${BASELINE_TEST_IMPORT_EXIT}"; fi; '
        'printf "%s\\n" "$@" > "${BASELINE_TEST_LOG}"; '
        'printf "%s\\n" "${OMP_NUM_THREADS}:${OPENBLAS_NUM_THREADS}:${MKL_NUM_THREADS}:${NUMEXPR_NUM_THREADS}" '
        '> "${BASELINE_TEST_LOG}.threads"; return "${BASELINE_TEST_EXIT}"; }\n', encoding="utf-8")


@pytest.mark.parametrize("mode", ["full", "smoke"])
def test_preview_needs_no_python_or_activation_and_creates_nothing(bash, baseline_env, tmp_path, mode):
    baseline_env.update(RUN_MODE=mode, PATH="/no-preview-programs-required")
    before = set(tmp_path.rglob("*"))
    result = run(bash, baseline_env, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert set(tmp_path.rglob("*")) == before
    call = command(result.stdout)
    assert call[:4] == ["python", "-u", "-m", "tabicl.nano_graph_u.x_noise_baselines"]
    assert dict(zip(call[4::2], call[5::2])) == {
        "--data-root": baseline_env["NANO_X_NOISE_ROOT"],
        "--peak25-root": baseline_env["NANO_X_NOISE_PEAK25_ROOT"],
        "--output-root": baseline_env["NANO_X_NOISE_BASELINE_ROOT"],
        "--workers": "25", "--run-mode": mode}
    assert "device=cpu" in result.stdout and "tuning -> selection -> testing -> summaries" in result.stdout
    if mode == "full":
        assert "36 selected configurations" in result.stdout and "20 configurations" in result.stdout
        assert "2304000 validation fits and 1920000 test fits" in result.stdout
    else:
        assert "validation=4 tasks" in result.stdout and "288 validation fits and 480 test fits" in result.stdout


def test_defaults_ignore_other_experiment_variables(bash, baseline_env):
    for key in ("NANO_X_NOISE_ROOT", "NANO_X_NOISE_PEAK25_ROOT", "NANO_X_NOISE_BASELINE_ROOT"):
        baseline_env.pop(key)
    baseline_env.update(NANO_POOL_ROOT="/ignored-source", NANO_BASELINE_ROOT="/ignored-output")
    result = run(bash, baseline_env, "--dry-run")
    assert result.returncode == 0, result.stderr
    call = command(result.stdout)
    opts = dict(zip(call[4::2], call[5::2]))
    cluster = baseline_env["NANO_CLUSTER_ROOT"]
    assert opts["--data-root"] == cluster + "/tabicl-conf-shift-common-support-x-noise-experiment"
    assert opts["--peak25-root"] == cluster + "/tabicl-conf-shift-common-support-x-noise-peak25-tests"
    assert opts["--output-root"] == cluster + "/tabicl-conf-shift-common-support-x-noise-baselines"
    assert "ignored" not in result.stdout and opts["--run-mode"] == "full"


@pytest.mark.parametrize("name", ["NANO_CLUSTER_ROOT", "NANO_REPO_DIR", "NANO_CONDA_ROOT", "NANO_ENV_PATH",
                                  "NANO_X_NOISE_ROOT", "NANO_X_NOISE_PEAK25_ROOT", "NANO_X_NOISE_BASELINE_ROOT"])
def test_relative_paths_fail_before_activation(bash, baseline_env, fake_environment, tmp_path, name):
    baseline_env[name] = "relative/path"
    result = run(bash, baseline_env)
    assert result.returncode != 0 and "absolute path" in result.stderr
    assert not (tmp_path / "arguments.txt.conda").exists()


@pytest.mark.parametrize("target", ["source", "source-child", "peak25", "peak25-child", "parent", "repo",
                                    "root", "normalized"])
def test_overlapping_outputs_fail_without_writes(bash, baseline_env, tmp_path, target):
    roots = {"source": baseline_env["NANO_X_NOISE_ROOT"],
             "source-child": baseline_env["NANO_X_NOISE_ROOT"] + "/outputs",
             "peak25": baseline_env["NANO_X_NOISE_PEAK25_ROOT"],
             "peak25-child": baseline_env["NANO_X_NOISE_PEAK25_ROOT"] + "/outputs",
             "parent": baseline_env["NANO_CLUSTER_ROOT"], "repo": baseline_env["NANO_REPO_DIR"],
             "root": "/", "normalized": baseline_env["NANO_X_NOISE_ROOT"] + "/../original banks/results"}
    baseline_env["NANO_X_NOISE_BASELINE_ROOT"] = roots[target]
    before = set(tmp_path.rglob("*"))
    result = run(bash, baseline_env, "--dry-run")
    assert result.returncode != 0 and "must not overlap" in result.stderr
    assert set(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("value", ["0", "-1", "01", "1+1", "1.5"])
def test_invalid_worker_counts_rejected(bash, baseline_env, value):
    baseline_env["WORKERS"] = value
    result = run(bash, baseline_env, "--dry-run")
    assert result.returncode != 0 and "positive integer" in result.stderr


def test_workers_follow_cpu_allocation_and_reject_oversubscription(bash, baseline_env):
    baseline_env["SLURM_CPUS_PER_TASK"] = "12"
    result = run(bash, baseline_env, "--dry-run")
    assert result.returncode == 0 and "--workers 12" in result.stdout
    baseline_env["WORKERS"] = "13"
    result = run(bash, baseline_env, "--dry-run")
    assert result.returncode != 0 and "must not exceed" in result.stderr


@pytest.mark.parametrize("mode", ["training", "FULL", "../full"])
def test_unknown_modes_rejected(bash, baseline_env, mode):
    baseline_env["RUN_MODE"] = mode
    result = run(bash, baseline_env, "--dry-run")
    assert result.returncode != 0 and "RUN_MODE must be full or smoke" in result.stderr


def test_unknown_arguments_rejected(bash, baseline_env):
    result = run(bash, baseline_env, "--unknown")
    assert result.returncode != 0 and "Usage:" in result.stderr


@pytest.mark.parametrize("exit_code", ["0", "7"])
def test_one_workflow_call_and_failure_propagation(bash, baseline_env, fake_environment, tmp_path, exit_code):
    baseline_env["BASELINE_TEST_EXIT"] = exit_code
    result = run(bash, baseline_env)
    assert result.returncode == int(exit_code), result.stderr
    call = (tmp_path / "arguments.txt").read_text().splitlines()
    assert call[:3] == ["-u", "-m", "tabicl.nano_graph_u.x_noise_baselines"]
    assert call.count("tabicl.nano_graph_u.x_noise_baselines") == 1
    assert dict(zip(call[3::2], call[4::2])) == {
        "--data-root": baseline_env["NANO_X_NOISE_ROOT"],
        "--peak25-root": baseline_env["NANO_X_NOISE_PEAK25_ROOT"],
        "--output-root": baseline_env["NANO_X_NOISE_BASELINE_ROOT"],
        "--workers": "25", "--run-mode": "full"}
    assert (tmp_path / "arguments.txt.threads").read_text().strip() == "1:1:1:1"
    assert ("X_NOISE_BASELINES_JOB_COMPLETE" in result.stdout) == (exit_code == "0")


def test_import_failure_prevents_baseline_workflow(bash, baseline_env, fake_environment, tmp_path):
    baseline_env["BASELINE_TEST_IMPORT_EXIT"] = "9"
    result = run(bash, baseline_env)
    assert result.returncode == 9 and not (tmp_path / "arguments.txt").exists()
    assert "X_NOISE_BASELINES_JOB_COMPLETE" not in result.stdout


def test_syntax_and_cpu_only_resource_requests(bash):
    result = subprocess.run([bash, "-n", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    source = SCRIPT.read_text()
    for setting in ("--job-name=nano-gu-xnoise-baselines", "--partition=r65257773x",
                    "--cpus-per-task=25", "--time=48:00:00"):
        assert f"#SBATCH {setting}" in source
    assert "#SBATCH --array=" not in source and "#SBATCH --gres=" not in source
    assert not any(line.strip().startswith("#SBATCH --mem") for line in source.splitlines())
    assert "%j.out" in source and "%j.err" in source and "torch.cuda" not in source
    assert not any(line.lstrip().startswith(("pip install", "python -m pip install")) for line in source.splitlines())
    assert "python -m pip install -e '.[nano,baselines]'" in source
