"""Run the single CPU baseline launcher locally without submitting Slurm jobs."""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import pytest
from test_nano_graph_u_slurm import shell_path

pytest_plugins = ("test_nano_graph_u_slurm",)
REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/slurm_nano_graph_u_pool_baselines.sh"


@pytest.fixture
def baseline_env(tmp_path):
    env = dict(os.environ)
    for key in tuple(env):
        if key.startswith("NANO_") or key in (
            "SLURM_CPUS_PER_TASK",
            "WORKERS",
            "RUN_MODE",
        ):
            env.pop(key, None)
    env.update(
        NANO_CLUSTER_ROOT=shell_path(tmp_path),
        NANO_REPO_DIR=shell_path(REPO),
        NANO_CONDA_ROOT=shell_path(tmp_path / "conda"),
        NANO_ENV_PATH=shell_path(tmp_path / "env"),
        NANO_POOL_ROOT=shell_path(tmp_path / "existing banks"),
        NANO_BASELINE_ROOT=shell_path(tmp_path / "baseline outputs"),
        SLURM_CPUS_PER_TASK="8",
        BASELINE_TEST_LOG=shell_path(tmp_path / "arguments.txt"),
        BASELINE_TEST_EXIT="0",
        BASELINE_TEST_IMPORT_EXIT="0",
    )
    return env


def run(bash, env, *args):
    return subprocess.run(
        [bash, str(SCRIPT), *args],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def command(output):
    lines = [line for line in output.splitlines() if line.startswith("Command:")]
    assert len(lines) == 1
    return shlex.split(lines[0].removeprefix("Command:"))


@pytest.mark.parametrize("mode", ["full", "smoke"])
def test_preview_is_read_only_and_needs_no_python_or_environment(
    bash, baseline_env, tmp_path, mode
):
    baseline_env.update(RUN_MODE=mode, PATH="/no-preview-commands-required")
    before = set(tmp_path.rglob("*"))
    result = run(bash, baseline_env, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert set(tmp_path.rglob("*")) == before
    call = command(result.stdout)
    assert call[:4] == ["python", "-u", "-m", "tabicl.nano_graph_u.pool_baselines"]
    options = dict(zip(call[4::2], call[5::2]))
    assert options == {
        "--data-root": baseline_env["NANO_POOL_ROOT"],
        "--output-root": baseline_env["NANO_BASELINE_ROOT"],
        "--workers": "8",
        "--run-mode": mode,
    }
    assert (
        "device=cpu" in result.stdout
        and "tuning -> selection -> testing -> summaries" in result.stdout
    )
    assert f"Outputs={baseline_env['NANO_BASELINE_ROOT']}/{mode}" in result.stdout


def test_default_roots_keep_baselines_separate_from_nano_outputs(bash, baseline_env):
    baseline_env.pop("NANO_POOL_ROOT")
    baseline_env.pop("NANO_BASELINE_ROOT")
    baseline_env["NANO_EXPERIMENT_ROOT"] = "/ignored-old-experiment"
    result = run(bash, baseline_env, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert (
        "--data-root "
        + baseline_env["NANO_CLUSTER_ROOT"]
        + "/tabicl-conf-shift-common-support-experiment"
        in result.stdout
    )
    assert (
        "--output-root "
        + baseline_env["NANO_CLUSTER_ROOT"]
        + "/tabicl-conf-shift-common-support-baselines"
        in result.stdout
    )
    assert "--run-mode full" in result.stdout


@pytest.mark.parametrize(
    "target",
    [
        "relative",
        "source",
        "source-child",
        "source-parent",
        "repo",
        "repo-child",
        "root",
        "normalized",
    ],
)
def test_unsafe_destinations_fail_before_creating_files(
    bash, baseline_env, tmp_path, target
):
    roots = {
        "relative": "relative/path",
        "source": baseline_env["NANO_POOL_ROOT"],
        "source-child": baseline_env["NANO_POOL_ROOT"] + "/outputs",
        "source-parent": baseline_env["NANO_CLUSTER_ROOT"],
        "repo": baseline_env["NANO_REPO_DIR"],
        "repo-child": baseline_env["NANO_REPO_DIR"] + "/artifacts",
        "root": "/",
        "normalized": baseline_env["NANO_POOL_ROOT"] + "/../existing banks/results",
    }
    baseline_env["NANO_BASELINE_ROOT"] = roots[target]
    before = set(tmp_path.rglob("*"))
    result = run(bash, baseline_env, "--dry-run")
    assert result.returncode != 0
    assert "absolute path" in result.stderr or "must not overlap" in result.stderr
    assert set(tmp_path.rglob("*")) == before


@pytest.mark.parametrize(
    "name",
    [
        "NANO_CLUSTER_ROOT",
        "NANO_REPO_DIR",
        "NANO_CONDA_ROOT",
        "NANO_ENV_PATH",
        "NANO_POOL_ROOT",
    ],
)
def test_all_input_paths_must_be_absolute(bash, baseline_env, name):
    baseline_env[name] = "relative/path"
    result = run(bash, baseline_env, "--dry-run")
    assert (
        result.returncode != 0 and f"{name} must be an absolute path" in result.stderr
    )


@pytest.mark.parametrize("value", ["", "0", "-1", "01", "1+1", "1.5"])
def test_invalid_worker_counts_rejected(bash, baseline_env, value):
    baseline_env["WORKERS"] = value
    result = run(bash, baseline_env, "--dry-run")
    if value == "":
        assert result.returncode == 0 and "--workers 8" in result.stdout
    else:
        assert result.returncode != 0 and "positive integer" in result.stderr


def test_worker_count_follows_allocation_without_oversubscription(bash, baseline_env):
    baseline_env["SLURM_CPUS_PER_TASK"] = "4"
    result = run(bash, baseline_env, "--dry-run")
    assert result.returncode == 0 and "--workers 4" in result.stdout
    baseline_env["WORKERS"] = "5"
    result = run(bash, baseline_env, "--dry-run")
    assert result.returncode != 0 and "must not exceed" in result.stderr


@pytest.mark.parametrize("mode", ["training", "FULL", "../full"])
def test_unknown_run_modes_rejected(bash, baseline_env, mode):
    baseline_env["RUN_MODE"] = mode
    result = run(bash, baseline_env, "--dry-run")
    assert result.returncode != 0 and "RUN_MODE must be full or smoke" in result.stderr


def test_unrecognized_arguments_rejected(bash, baseline_env):
    result = run(bash, baseline_env, "--unknown")
    assert result.returncode != 0 and "Usage:" in result.stderr


@pytest.fixture
def fake_environment(tmp_path):
    path = tmp_path / "conda/etc/profile.d/conda.sh"
    path.parent.mkdir(parents=True)
    path.write_text(
        "conda() { return 0; }\n"
        'python() { if [[ "${1:-}" == "-" ]]; then return "${BASELINE_TEST_IMPORT_EXIT}"; fi; '
        'printf "%s\\n" "$@" > "${BASELINE_TEST_LOG}"; return "${BASELINE_TEST_EXIT}"; }\n',
        encoding="utf-8",
    )


@pytest.mark.parametrize("exit_code", ["0", "7"])
def test_one_workflow_invocation_and_failure_propagation(
    bash, baseline_env, tmp_path, fake_environment, exit_code
):
    baseline_env["BASELINE_TEST_EXIT"] = exit_code
    result = run(bash, baseline_env)
    assert result.returncode == int(exit_code), result.stderr
    call = (tmp_path / "arguments.txt").read_text().splitlines()
    assert call[:3] == ["-u", "-m", "tabicl.nano_graph_u.pool_baselines"]
    assert call.count("tabicl.nano_graph_u.pool_baselines") == 1
    assert ("POOL_BASELINES_JOB_COMPLETE" in result.stdout) == (exit_code == "0")


def test_dependency_failure_stops_before_any_model_runs(
    bash, baseline_env, tmp_path, fake_environment
):
    baseline_env["BASELINE_TEST_IMPORT_EXIT"] = "9"
    result = run(bash, baseline_env)
    assert result.returncode == 9
    assert not (tmp_path / "arguments.txt").exists()
    assert "POOL_BASELINES_JOB_COMPLETE" not in result.stdout


def test_syntax_and_resources_are_one_cpu_job(bash):
    result = subprocess.run(
        [bash, "-n", str(SCRIPT)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    source = SCRIPT.read_text()
    for setting in (
        "--job-name=nano-gu-pool-baselines",
        "--partition=wdr",
        "--cpus-per-task=8",
        "--time=48:00:00",
    ):
        assert f"#SBATCH {setting}" in source
    assert "#SBATCH --array=" not in source and "#SBATCH --gres=" not in source
    assert not any(
        line.strip().startswith("#SBATCH --mem") for line in source.splitlines()
    )
    assert "%j.out" in source and "%j.err" in source
    for setting in (
        "OMP_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "NUMEXPR_NUM_THREADS=1",
    ):
        assert setting in source
    assert not any(
        line.lstrip().startswith(("pip install", "python -m pip install"))
        for line in source.splitlines()
    )
    assert "python -m pip install -e '.[nano,baselines]'" in source
