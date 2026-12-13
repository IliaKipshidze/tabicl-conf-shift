#!/usr/bin/env bash
#SBATCH --job-name=nano-gu-xnoise-tune
#SBATCH --output=/home/bin/CISPA-scratch/c01ilki/slurm-nano-gu-xnoise-tune-%A_%a.out
#SBATCH --error=/home/bin/CISPA-scratch/c01ilki/slurm-nano-gu-xnoise-tune-%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --array=1-900%3

# One learning-rate candidate and its matching validation bank per array task.
# Submit after generation is complete; preview with --dry-run.
set -euo pipefail

NANO_CLUSTER_ROOT="${NANO_CLUSTER_ROOT:-/home/bin/CISPA-scratch/c01ilki}"
NANO_REPO_DIR="${NANO_REPO_DIR:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift}"
NANO_CONDA_ROOT="${NANO_CONDA_ROOT:-${NANO_CLUSTER_ROOT}/miniconda3}"
NANO_ENV_PATH="${NANO_ENV_PATH:-${NANO_CONDA_ROOT}/envs/tabicl-conf-shift}"
NANO_X_NOISE_ROOT="${NANO_X_NOISE_ROOT:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift-common-support-x-noise-experiment}"
NANO_STAGE=trial
if [[ "$#" == 1 && "${1:-}" == --dry-run ]]; then
    NANO_STAGE=plan
elif [[ "$#" != 0 ]]; then
    echo "Usage: $0 [--dry-run]" >&2; exit 1
fi
for NANO_NAME in NANO_CLUSTER_ROOT NANO_REPO_DIR NANO_CONDA_ROOT NANO_ENV_PATH NANO_X_NOISE_ROOT; do
    if [[ "${!NANO_NAME}" != /* ]]; then
        echo "${NANO_NAME} must be an absolute path" >&2; exit 1
    fi
done
NANO_TASK_ARGS=()
if [[ "${SLURM_ARRAY_TASK_ID+x}" == x ]]; then
    if ! [[ "${SLURM_ARRAY_TASK_ID}" =~ ^[1-9][0-9]{0,2}$ ]] || (( SLURM_ARRAY_TASK_ID > 900 )); then
        echo "SLURM_ARRAY_TASK_ID must be an integer from 1 to 900" >&2; exit 1
    fi
    NANO_TASK_ARGS=(--task-id "${SLURM_ARRAY_TASK_ID}")
elif [[ "${NANO_STAGE}" == trial ]]; then
    echo "SLURM_ARRAY_TASK_ID must be an integer from 1 to 900" >&2; exit 1
fi

echo "Experiment=${NANO_X_NOISE_ROOT}"
echo "900 candidates: noise=0,0.5,2 x confounding/covariate x five repetitions x IID/OOD/Mixed x ten learning rates."
echo "One epoch; train=80000 validation=3200 tasks; batch=32 rows=150 features=5; matching-validation AUROC."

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
    "${NANO_PYTHON}" -u -m tabicl.nano_graph_u.x_noise_tuning plan \
        --root "${NANO_X_NOISE_ROOT}" "${NANO_TASK_ARGS[@]}"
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
python -u -m tabicl.nano_graph_u.x_noise_tuning trial --root "${NANO_X_NOISE_ROOT}" \
    "${NANO_TASK_ARGS[@]}" --device cuda
echo "X_NOISE_TRAINING_COMPLETE task=${SLURM_ARRAY_TASK_ID} root=${NANO_X_NOISE_ROOT}"
