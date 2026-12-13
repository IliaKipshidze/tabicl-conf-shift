#!/usr/bin/env bash
#SBATCH --job-name=nano-gu-xnoise-data
#SBATCH --output=/home/bin/CISPA-scratch/c01ilki/slurm-nano-gu-xnoise-data-%A_%a.out
#SBATCH --error=/home/bin/CISPA-scratch/c01ilki/slurm-nano-gu-xnoise-data-%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --partition=wdr
#SBATCH --cpus-per-task=8
#SBATCH --array=1-252%3

# Generate one bank per array task; training and evaluation are separate stages.
# Preview requires Python from the Nano environment, but creates no files:
# bash scripts/slurm_nano_graph_u_x_noise_generate.sh --dry-run
# Verify all generated/reused banks: bash scripts/slurm_nano_graph_u_x_noise_generate.sh --check
# Override concurrent tasks at submission, e.g. --array=1-252%4.
set -euo pipefail

NANO_CLUSTER_ROOT="${NANO_CLUSTER_ROOT:-/home/bin/CISPA-scratch/c01ilki}"
NANO_REPO_DIR="${NANO_REPO_DIR:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift}"
NANO_CONDA_ROOT="${NANO_CONDA_ROOT:-${NANO_CLUSTER_ROOT}/miniconda3}"
NANO_ENV_PATH="${NANO_ENV_PATH:-${NANO_CONDA_ROOT}/envs/tabicl-conf-shift}"
NANO_POOL_ROOT="${NANO_POOL_ROOT:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift-common-support-experiment}"
NANO_X_NOISE_ROOT="${NANO_X_NOISE_ROOT:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift-common-support-x-noise-experiment}"
NANO_CPUS="${SLURM_CPUS_PER_TASK:-8}"
NANO_WORKERS="${WORKERS:-${NANO_CPUS}}"
NANO_STAGE=generate

if [[ "$#" == 1 && "${1:-}" == --dry-run ]]; then
    NANO_STAGE=plan
elif [[ "$#" == 1 && "${1:-}" == --check ]]; then
    NANO_STAGE=check
elif [[ "$#" != 0 ]]; then
    echo "Usage: $0 [--dry-run|--check]" >&2; exit 1
fi
for NANO_NAME in NANO_CLUSTER_ROOT NANO_REPO_DIR NANO_CONDA_ROOT NANO_ENV_PATH NANO_POOL_ROOT NANO_X_NOISE_ROOT; do
    if [[ "${!NANO_NAME}" != /* ]]; then
        echo "${NANO_NAME} must be an absolute path" >&2; exit 1
    fi
done
for NANO_SETTING in "CPUS=${NANO_CPUS}" "WORKERS=${NANO_WORKERS}"; do
    if ! [[ "${NANO_SETTING#*=}" =~ ^[1-9][0-9]{0,5}$ ]]; then
        echo "${NANO_SETTING%%=*} must be a positive integer" >&2; exit 1
    fi
done
if (( NANO_WORKERS > NANO_CPUS )); then
    echo "WORKERS must not exceed allocated SLURM_CPUS_PER_TASK=${NANO_CPUS}" >&2; exit 1
fi
NANO_TASK_ARGS=()
if [[ "${SLURM_ARRAY_TASK_ID+x}" == x && "${NANO_STAGE}" != check ]]; then
    if ! [[ "${SLURM_ARRAY_TASK_ID}" =~ ^[1-9][0-9]{0,2}$ ]] || (( SLURM_ARRAY_TASK_ID > 252 )); then
        echo "SLURM_ARRAY_TASK_ID must be an integer from 1 to 252" >&2; exit 1
    fi
    NANO_TASK_ARGS=(--task-id "${SLURM_ARRAY_TASK_ID}")
elif [[ "${NANO_STAGE}" == generate ]]; then
    echo "SLURM_ARRAY_TASK_ID must be an integer from 1 to 252" >&2; exit 1
fi

NANO_ROOT_ARGS=(--root "${NANO_X_NOISE_ROOT}" --source-root "${NANO_POOL_ROOT}")
echo "Experiment=${NANO_X_NOISE_ROOT}"
echo "Existing zero-noise banks=${NANO_POOL_ROOT} (referenced in place)"
echo "Generation only: 252 new banks; 66 existing banks reused; 318 banks in the complete plan."
echo "Noise levels=0,0.5,2; confounding/covariate; five repetitions; rows=150 features=5 batch=32."
echo "Training=80000 tasks; validation/test=3200 tasks per bank; workers=${NANO_WORKERS}."
echo "Test-only extra OOD widths=0.2n,0.1n,0.05n; extra Mixed=uniform,0.2n,0.1n,0.05n equally likely."

if [[ "${NANO_STAGE}" != generate ]]; then
    if [[ -z "${NANO_PYTHON:-}" ]]; then
        if [[ -x "${NANO_ENV_PATH}/bin/python" ]]; then
            NANO_PYTHON="${NANO_ENV_PATH}/bin/python"
        else
            NANO_PYTHON=python
        fi
    fi
    if ! command -v "${NANO_PYTHON}" >/dev/null 2>&1; then
        echo "Preview/check requires Python from the Nano environment; activate it or set NANO_PYTHON." >&2
        exit 1
    fi
    export PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="${NANO_REPO_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
    NANO_PREVIEW_ARGS=("${NANO_ROOT_ARGS[@]}" "${NANO_TASK_ARGS[@]}")
    if [[ "${NANO_STAGE}" == plan ]]; then
        NANO_PREVIEW_ARGS+=(--workers "${NANO_WORKERS}")
    fi
    "${NANO_PYTHON}" -u -m tabicl.nano_graph_u.x_noise_banks "${NANO_STAGE}" "${NANO_PREVIEW_ARGS[@]}"
    exit 0
fi

# shellcheck disable=SC1091
source "${NANO_CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${NANO_ENV_PATH}"
cd "${NANO_REPO_DIR}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -u -m tabicl.nano_graph_u.x_noise_banks generate "${NANO_ROOT_ARGS[@]}" \
    "${NANO_TASK_ARGS[@]}" --workers "${NANO_WORKERS}"
echo "X_NOISE_GENERATE_COMPLETE task=${SLURM_ARRAY_TASK_ID} root=${NANO_X_NOISE_ROOT}"
