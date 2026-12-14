#!/usr/bin/env bash
#SBATCH --job-name=nano-gu-peak25-test
#SBATCH --output=/home/bin/CISPA-scratch/c01ilki/slurm-nano-gu-peak25-test-%A_%a.out
#SBATCH --error=/home/bin/CISPA-scratch/c01ilki/slurm-nano-gu-peak25-test-%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --array=1-90%3

# Score six new test banks per fixed winner after test-bank generation completes.
set -euo pipefail

NANO_CLUSTER_ROOT="${NANO_CLUSTER_ROOT:-/home/bin/CISPA-scratch/c01ilki}"
NANO_REPO_DIR="${NANO_REPO_DIR:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift}"
NANO_CONDA_ROOT="${NANO_CONDA_ROOT:-${NANO_CLUSTER_ROOT}/miniconda3}"
NANO_ENV_PATH="${NANO_ENV_PATH:-${NANO_CONDA_ROOT}/envs/tabicl-conf-shift}"
NANO_X_NOISE_ROOT="${NANO_X_NOISE_ROOT:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift-common-support-x-noise-experiment}"
NANO_X_NOISE_PEAK25_ROOT="${NANO_X_NOISE_PEAK25_ROOT:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift-common-support-x-noise-peak25-tests}"
NANO_STAGE=test
if [[ "$#" == 1 && "${1:-}" == --dry-run ]]; then
    NANO_STAGE=plan
elif [[ "$#" != 0 ]]; then
    echo "Usage: $0 [--dry-run]" >&2; exit 1
fi
for NANO_NAME in NANO_CLUSTER_ROOT NANO_REPO_DIR NANO_CONDA_ROOT NANO_ENV_PATH NANO_X_NOISE_ROOT NANO_X_NOISE_PEAK25_ROOT; do
    if [[ "${!NANO_NAME}" != /* ]]; then
        echo "${NANO_NAME} must be an absolute path" >&2; exit 1
    fi
done
NANO_TASK_ARGS=()
if [[ "${SLURM_ARRAY_TASK_ID+x}" == x ]]; then
    if ! [[ "${SLURM_ARRAY_TASK_ID}" =~ ^[1-9][0-9]?$ ]] || (( SLURM_ARRAY_TASK_ID > 90 )); then
        echo "SLURM_ARRAY_TASK_ID must be an integer from 1 to 90" >&2; exit 1
    fi
    NANO_TASK_ARGS=(--task-id "${SLURM_ARRAY_TASK_ID}")
elif [[ "${NANO_STAGE}" == test ]]; then
    echo "SLURM_ARRAY_TASK_ID must be an integer from 1 to 90" >&2; exit 1
fi
NANO_ROOT_ARGS=(--source-root "${NANO_X_NOISE_ROOT}" --root "${NANO_X_NOISE_PEAK25_ROOT}")

echo "Source=${NANO_X_NOISE_ROOT}"
echo "Peak-25 test experiment=${NANO_X_NOISE_PEAK25_ROOT}"
echo "90 fixed winners: six new peak-25 test banks each; same noise and repetition."
echo "Reuse the previous 14 test-bank and own-training reports; no training or selection."
if [[ "${NANO_STAGE}" == plan ]]; then
    if [[ -z "${NANO_PYTHON:-}" ]]; then
        if [[ -x "${NANO_ENV_PATH}/bin/python" ]]; then NANO_PYTHON="${NANO_ENV_PATH}/bin/python"
        else NANO_PYTHON=python; fi
    fi
    if ! command -v "${NANO_PYTHON}" >/dev/null 2>&1; then
        echo "Preview requires Python from the Nano environment; activate it or set NANO_PYTHON." >&2
        exit 1
    fi
    export PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="${NANO_REPO_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
    "${NANO_PYTHON}" -u -m tabicl.nano_graph_u.x_noise_peak25 plan \
        "${NANO_ROOT_ARGS[@]}" --stage test "${NANO_TASK_ARGS[@]}"
    exit 0
fi

# shellcheck disable=SC1091
source "${NANO_CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${NANO_ENV_PATH}"
cd "${NANO_REPO_DIR}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python - <<'PY'
import torch
print(f"PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot see the allocated GPU")
print(f"GPU: {torch.cuda.get_device_name(0)}")
PY
python -u -m tabicl.nano_graph_u.x_noise_peak25 test "${NANO_ROOT_ARGS[@]}" \
    "${NANO_TASK_ARGS[@]}" --device cuda
echo "X_NOISE_PEAK25_TEST_JOB_COMPLETE task=${SLURM_ARRAY_TASK_ID} root=${NANO_X_NOISE_PEAK25_ROOT}"
