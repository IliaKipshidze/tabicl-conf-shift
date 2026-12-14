#!/usr/bin/env bash
#SBATCH --job-name=nano-gu-xnoise-summary
#SBATCH --output=/home/bin/CISPA-scratch/c01ilki/slurm-nano-gu-xnoise-summary-%j.out
#SBATCH --error=/home/bin/CISPA-scratch/c01ilki/slurm-nano-gu-xnoise-summary-%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=r65257773x
#SBATCH --cpus-per-task=1

# Submit after all 90 winner-evaluation tasks have completed.
set -euo pipefail

NANO_CLUSTER_ROOT="${NANO_CLUSTER_ROOT:-/home/bin/CISPA-scratch/c01ilki}"
NANO_REPO_DIR="${NANO_REPO_DIR:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift}"
NANO_CONDA_ROOT="${NANO_CONDA_ROOT:-${NANO_CLUSTER_ROOT}/miniconda3}"
NANO_ENV_PATH="${NANO_ENV_PATH:-${NANO_CONDA_ROOT}/envs/tabicl-conf-shift}"
NANO_X_NOISE_ROOT="${NANO_X_NOISE_ROOT:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift-common-support-x-noise-experiment}"
NANO_DRY_RUN=false
if [[ "$#" == 1 && "${1:-}" == --dry-run ]]; then
    NANO_DRY_RUN=true
elif [[ "$#" != 0 ]]; then
    echo "Usage: $0 [--dry-run]" >&2; exit 1
fi
for NANO_NAME in NANO_CLUSTER_ROOT NANO_REPO_DIR NANO_CONDA_ROOT NANO_ENV_PATH NANO_X_NOISE_ROOT; do
    if [[ "${!NANO_NAME}" != /* ]]; then
        echo "${NANO_NAME} must be an absolute path" >&2; exit 1
    fi
done
NANO_ARGS=(summarize --root "${NANO_X_NOISE_ROOT}")

echo "Experiment=${NANO_X_NOISE_ROOT}"
echo "Summary: 90 winners, 1260 test rows in 252 cells; 90 own-training rows in 18 cells."
echo "Report mean and sample SD across five repetitions; requires all winner evaluations."
echo "Results=${NANO_X_NOISE_ROOT}/results/{summary.csv,per_repetition.csv,training_summary.csv,training_per_repetition.csv,winners.csv,summary.json}"
if [[ "${NANO_DRY_RUN}" == true ]]; then
    printf 'Command:'; printf ' %q' python -u -m tabicl.nano_graph_u.x_noise_testing "${NANO_ARGS[@]}"; printf '\n'
    exit 0
fi

# shellcheck disable=SC1091
source "${NANO_CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${NANO_ENV_PATH}"
cd "${NANO_REPO_DIR}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -u -m tabicl.nano_graph_u.x_noise_testing "${NANO_ARGS[@]}"

echo "X_NOISE_SUMMARY_JOB_COMPLETE root=${NANO_X_NOISE_ROOT}"
