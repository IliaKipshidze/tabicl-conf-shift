#!/usr/bin/env bash
#SBATCH --job-name=nano-gu-peak25-data
#SBATCH --output=/home/bin/CISPA-scratch/c01ilki/slurm-nano-gu-peak25-data-%A_%a.out
#SBATCH --error=/home/bin/CISPA-scratch/c01ilki/slurm-nano-gu-peak25-data-%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --partition=r65257773x
#SBATCH --cpus-per-task=8
#SBATCH --array=1-90%12

# Generate test banks only; --dry-run previews and --check verifies all banks.
set -euo pipefail

NANO_CLUSTER_ROOT="${NANO_CLUSTER_ROOT:-/home/bin/CISPA-scratch/c01ilki}"
NANO_REPO_DIR="${NANO_REPO_DIR:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift}"
NANO_CONDA_ROOT="${NANO_CONDA_ROOT:-${NANO_CLUSTER_ROOT}/miniconda3}"
NANO_ENV_PATH="${NANO_ENV_PATH:-${NANO_CONDA_ROOT}/envs/tabicl-conf-shift}"
NANO_X_NOISE_ROOT="${NANO_X_NOISE_ROOT:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift-common-support-x-noise-experiment}"
NANO_X_NOISE_PEAK25_ROOT="${NANO_X_NOISE_PEAK25_ROOT:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift-common-support-x-noise-peak25-tests}"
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
for NANO_NAME in NANO_CLUSTER_ROOT NANO_REPO_DIR NANO_CONDA_ROOT NANO_ENV_PATH NANO_X_NOISE_ROOT NANO_X_NOISE_PEAK25_ROOT; do
    if [[ "${!NANO_NAME}" != /* ]]; then
        echo "${NANO_NAME} must be an absolute path" >&2; exit 1
    fi
done
if [[ "${NANO_STAGE}" != check ]]; then
    for NANO_SETTING in "CPUS=${NANO_CPUS}" "WORKERS=${NANO_WORKERS}"; do
        if ! [[ "${NANO_SETTING#*=}" =~ ^[1-9][0-9]{0,5}$ ]]; then
            echo "${NANO_SETTING%%=*} must be a positive integer" >&2; exit 1
        fi
    done
    if (( NANO_WORKERS > NANO_CPUS )); then
        echo "WORKERS must not exceed allocated SLURM_CPUS_PER_TASK=${NANO_CPUS}" >&2; exit 1
    fi
fi
NANO_TASK_ARGS=()
if [[ "${SLURM_ARRAY_TASK_ID+x}" == x && "${NANO_STAGE}" != check ]]; then
    if ! [[ "${SLURM_ARRAY_TASK_ID}" =~ ^[1-9][0-9]?$ ]] || (( SLURM_ARRAY_TASK_ID > 90 )); then
        echo "SLURM_ARRAY_TASK_ID must be an integer from 1 to 90" >&2; exit 1
    fi
    NANO_TASK_ARGS=(--task-id "${SLURM_ARRAY_TASK_ID}")
elif [[ "${NANO_STAGE}" == generate ]]; then
    echo "SLURM_ARRAY_TASK_ID must be an integer from 1 to 90" >&2; exit 1
fi
NANO_ROOT_ARGS=(--source-root "${NANO_X_NOISE_ROOT}" --root "${NANO_X_NOISE_PEAK25_ROOT}")

echo "Source=${NANO_X_NOISE_ROOT}"
echo "Peak-25 test experiment=${NANO_X_NOISE_PEAK25_ROOT}"
echo "90 new test banks: noise=0,0.5,2 x confounding/covariate x five repetitions x widths=0.2n,0.1n,0.05n."
echo "Peak=25%; each bank has 3200 tasks, 150 rows, 5 features, batch=32; workers=${NANO_WORKERS}."

if [[ "${NANO_STAGE}" != generate ]]; then
    if [[ -z "${NANO_PYTHON:-}" ]]; then
        if [[ -x "${NANO_ENV_PATH}/bin/python" ]]; then NANO_PYTHON="${NANO_ENV_PATH}/bin/python"
        else NANO_PYTHON=python; fi
    fi
    if ! command -v "${NANO_PYTHON}" >/dev/null 2>&1; then
        echo "Preview/check requires Python from the Nano environment; activate it or set NANO_PYTHON." >&2
        exit 1
    fi
    export PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="${NANO_REPO_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
    NANO_PREVIEW_ARGS=("${NANO_ROOT_ARGS[@]}" "${NANO_TASK_ARGS[@]}")
    if [[ "${NANO_STAGE}" == plan ]]; then
        NANO_PREVIEW_ARGS+=(--stage generate --workers "${NANO_WORKERS}")
    fi
    "${NANO_PYTHON}" -u -m tabicl.nano_graph_u.x_noise_peak25 "${NANO_STAGE}" "${NANO_PREVIEW_ARGS[@]}"
    exit 0
fi

# shellcheck disable=SC1091
source "${NANO_CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${NANO_ENV_PATH}"
cd "${NANO_REPO_DIR}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -u -m tabicl.nano_graph_u.x_noise_peak25 generate "${NANO_ROOT_ARGS[@]}" \
    "${NANO_TASK_ARGS[@]}" --workers "${NANO_WORKERS}"
echo "X_NOISE_PEAK25_GENERATE_JOB_COMPLETE task=${SLURM_ARRAY_TASK_ID} root=${NANO_X_NOISE_PEAK25_ROOT}"
