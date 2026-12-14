"""Check peak-25 bank generation, frozen-model testing and summary launchers."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_nano_graph_u_slurm import shell_path

pytest_plugins = ("test_nano_graph_u_slurm",)
REPO = Path(__file__).resolve().parents[1]
STAGES = ("generate", "test", "summarize")


def script(stage):
    return REPO / f"scripts/slurm_nano_graph_u_x_noise_peak25_{stage}.sh"


@pytest.fixture
def peak_env(tmp_path):
    env = dict(os.environ)
    for key in tuple(env):
        if key.startswith("NANO_") or key in ("SLURM_ARRAY_TASK_ID", "WORKERS"):
            env.pop(key, None)
    env.update(NANO_CLUSTER_ROOT=shell_path(tmp_path), NANO_REPO_DIR=shell_path(REPO),
               NANO_CONDA_ROOT=shell_path(tmp_path / "conda"), NANO_ENV_PATH=shell_path(tmp_path / "env"),
               NANO_X_NOISE_ROOT=shell_path(tmp_path / "existing experiment"),
               NANO_X_NOISE_PEAK25_ROOT=shell_path(tmp_path / "new peak25 tests"),
               NANO_PYTHON=shell_path(Path(sys.executable)), SLURM_CPUS_PER_TASK="8",
               PEAK25_TEST_LOG=shell_path(tmp_path / "arguments.txt"),
               PEAK25_TEST_EXIT="0", PEAK25_TEST_GPU_EXIT="0")
    return env


@pytest.fixture
def fake_conda(tmp_path):
    path = tmp_path / "conda/etc/profile.d/conda.sh"
    path.parent.mkdir(parents=True)
    path.write_text(
        'conda() { printf "activated\\n" > "${PEAK25_TEST_LOG}.conda"; }\n'
        'python() { if [[ "${1:-}" == "-" ]]; then return "${PEAK25_TEST_GPU_EXIT}"; fi; '
        'printf "%s\\n" "$@" > "${PEAK25_TEST_LOG}"; '
        'printf "%s\\n" "${OMP_NUM_THREADS}:${MKL_NUM_THREADS}" > "${PEAK25_TEST_LOG}.threads"; '
        'return "${PEAK25_TEST_EXIT}"; }\n', encoding="utf-8")


def run_stage(bash, env, stage, *arguments):
    return subprocess.run([bash, str(script(stage)), *arguments], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=90, check=False)


@pytest.mark.parametrize("stage", STAGES)
def test_shell_syntax(bash, stage):
    result = subprocess.run([bash, "-n", str(script(stage))], capture_output=True,
                            text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_resources_keep_generation_and_summary_on_cpu_and_testing_on_gpu():
    for stage in STAGES:
        source = script(stage).read_text()
        assert source.startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in source
        assert "#SBATCH --mem" not in source
        assert "tabicl.nano_graph_u.x_noise_peak25" in source
        for setting in ("OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1",
                        "MKL_NUM_THREADS=1", "NUMEXPR_NUM_THREADS=1"):
            assert setting in source
    generate, evaluate, summary = [script(stage).read_text() for stage in STAGES]
    for text, values in ((generate, ("--partition=r65257773x", "--cpus-per-task=8",
                                     "--time=48:00:00", "--array=1-90%12")),
                         (evaluate, ("--partition=gpu", "--cpus-per-task=2", "--gres=gpu:1",
                                     "--time=24:00:00", "--array=1-90%3")),
                         (summary, ("--partition=r65257773x", "--cpus-per-task=1", "--time=02:00:00"))):
        assert all(f"#SBATCH {value}" in text for value in values)
    assert "#SBATCH --gres" not in generate + summary and "#SBATCH --array" not in summary


@pytest.mark.parametrize("stage", ["generate", "test"])
@pytest.mark.parametrize("task_id", [None, "", "0", "91", "100", "01", "1+1", "../1"])
def test_invalid_array_tasks_fail_before_activation(bash, peak_env, fake_conda, tmp_path, stage, task_id):
    if task_id is not None:
        peak_env["SLURM_ARRAY_TASK_ID"] = task_id
    result = run_stage(bash, peak_env, stage)
    assert result.returncode != 0 and "from 1 to 90" in result.stderr
    assert not (tmp_path / "arguments.txt.conda").exists()


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("exit_code", ["0", "7"])
def test_dispatch_and_failure_propagation(bash, peak_env, fake_conda, tmp_path, stage, exit_code):
    peak_env.update(SLURM_ARRAY_TASK_ID="90", PEAK25_TEST_EXIT=exit_code)
    result = run_stage(bash, peak_env, stage)
    assert result.returncode == int(exit_code), result.stderr
    arguments = (tmp_path / "arguments.txt").read_text().splitlines()
    assert arguments[:4] == ["-u", "-m", "tabicl.nano_graph_u.x_noise_peak25", stage]
    options = dict(zip(arguments[4::2], arguments[5::2]))
    expected = {"--source-root": peak_env["NANO_X_NOISE_ROOT"],
                "--root": peak_env["NANO_X_NOISE_PEAK25_ROOT"]}
    if stage != "summarize":
        expected["--task-id"] = "90"
    if stage == "generate":
        expected["--workers"] = "8"
    elif stage == "test":
        expected["--device"] = "cuda"
    assert options == expected
    assert (tmp_path / "arguments.txt.threads").read_text().strip() == "1:1"
    marker = {"generate": "X_NOISE_PEAK25_GENERATE_JOB_COMPLETE",
              "test": "X_NOISE_PEAK25_TEST_JOB_COMPLETE", "summarize": "X_NOISE_PEAK25_SUMMARY_JOB_COMPLETE"}[stage]
    assert (marker in result.stdout) == (exit_code == "0")


def test_workers_follow_cpu_allocation_and_reject_oversubscription(bash, peak_env, fake_conda, tmp_path):
    peak_env.update(SLURM_ARRAY_TASK_ID="1", SLURM_CPUS_PER_TASK="12")
    result = run_stage(bash, peak_env, "generate")
    assert result.returncode == 0 and (tmp_path / "arguments.txt").read_text().splitlines()[-1] == "12"
    (tmp_path / "arguments.txt").unlink()
    peak_env["WORKERS"] = "13"
    result = run_stage(bash, peak_env, "generate")
    assert result.returncode != 0 and "must not exceed" in result.stderr
    assert not (tmp_path / "arguments.txt").exists()


def test_cuda_preflight_failure_stops_testing(bash, peak_env, fake_conda, tmp_path):
    peak_env.update(SLURM_ARRAY_TASK_ID="1", PEAK25_TEST_GPU_EXIT="9")
    result = run_stage(bash, peak_env, "test")
    assert result.returncode == 9 and not (tmp_path / "arguments.txt").exists()


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("name", ["NANO_X_NOISE_ROOT", "NANO_X_NOISE_PEAK25_ROOT"])
def test_relative_roots_fail_before_activation(bash, peak_env, fake_conda, tmp_path, stage, name):
    peak_env.update(SLURM_ARRAY_TASK_ID="1", **{name: "relative/path"})
    result = run_stage(bash, peak_env, stage)
    assert result.returncode != 0 and "absolute path" in result.stderr
    assert not (tmp_path / "arguments.txt.conda").exists()


@pytest.mark.parametrize("stage", STAGES)
def test_unknown_arguments_rejected(bash, peak_env, stage):
    result = run_stage(bash, peak_env, stage, "--unknown")
    assert result.returncode != 0 and "Usage:" in result.stderr


@pytest.mark.parametrize("stage", ["generate", "test"])
def test_plan_dispatch_is_read_only(bash, peak_env, fake_conda, tmp_path, stage):
    preview = tmp_path / "preview-python.sh"
    preview.write_text('#!/usr/bin/env bash\nprintf "<%s>\\n" "$@"\n', encoding="utf-8")
    preview.chmod(0o755)
    peak_env.update(NANO_PYTHON=shell_path(preview), SLURM_ARRAY_TASK_ID="90")
    before = set(tmp_path.rglob("*"))
    result = run_stage(bash, peak_env, stage, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "<plan>" in result.stdout and f"<--stage>\n<{stage}>" in result.stdout
    assert "<--source-root>" in result.stdout and "<--task-id>\n<90>" in result.stdout
    assert set(tmp_path.rglob("*")) == before


def test_bank_check_is_read_only_and_ignores_array_id(bash, peak_env, fake_conda, tmp_path):
    preview = tmp_path / "preview-python.sh"
    preview.write_text('#!/usr/bin/env bash\nprintf "<%s>\\n" "$@"\n', encoding="utf-8")
    preview.chmod(0o755)
    peak_env.update(NANO_PYTHON=shell_path(preview), SLURM_ARRAY_TASK_ID="999", WORKERS="999")
    before = set(tmp_path.rglob("*"))
    result = run_stage(bash, peak_env, "generate", "--check")
    assert result.returncode == 0 and "<check>" in result.stdout
    assert "<--task-id>" not in result.stdout and "<--workers>" not in result.stdout
    assert set(tmp_path.rglob("*")) == before


def test_summary_preview_needs_no_python_or_data(bash, peak_env, fake_conda, tmp_path):
    peak_env["NANO_PYTHON"] = "/missing/python"
    before = set(tmp_path.rglob("*"))
    result = run_stage(bash, peak_env, "summarize", "--dry-run")
    assert result.returncode == 0 and "1800 test rows in 360 cells" in result.stdout
    assert "tabicl.nano_graph_u.x_noise_peak25 summarize --source-root" in result.stdout
    assert set(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("stage", ["generate", "test"])
def test_actual_preview_covers_90_tasks_without_artifacts(bash, peak_env, tmp_path, stage):
    pytest.importorskip("tabicl.nano_graph_u.x_noise_peak25")
    before = set(tmp_path.rglob("*"))
    result = run_stage(bash, peak_env, stage, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert sum(line.startswith("Command:") for line in result.stdout.splitlines()) == 90
    assert set(tmp_path.rglob("*")) == before
