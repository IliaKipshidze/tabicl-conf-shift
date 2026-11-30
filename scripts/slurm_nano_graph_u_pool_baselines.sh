#!/usr/bin/env bash
#SBATCH --job-name=nano-gu-pool-baselines
#SBATCH --output=/home/bin/CISPA-scratch/c01ilki/slurm-nano-gu-pool-baselines-%j.out
#SBATCH --error=/home/bin/CISPA-scratch/c01ilki/slurm-nano-gu-pool-baselines-%j.err
#SBATCH --time=48:00:00
#SBATCH --partition=wdr
#SBATCH --cpus-per-task=8

# One CPU job performs validation tuning, test evaluation and CSV collection.
# Memory follows the partition default.
# Preview without activating an environment: bash "$0" --dry-run
set -euo pipefail

NANO_CLUSTER_ROOT="${NANO_CLUSTER_ROOT:-/home/bin/CISPA-scratch/c01ilki}"
NANO_REPO_DIR="${NANO_REPO_DIR:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift}"
NANO_CONDA_ROOT="${NANO_CONDA_ROOT:-${NANO_CLUSTER_ROOT}/miniconda3}"
NANO_ENV_PATH="${NANO_ENV_PATH:-${NANO_CONDA_ROOT}/envs/tabicl-conf-shift}"
NANO_POOL_ROOT="${NANO_POOL_ROOT:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift-common-support-experiment}"
NANO_BASELINE_ROOT="${NANO_BASELINE_ROOT:-${NANO_CLUSTER_ROOT}/tabicl-conf-shift-common-support-baselines}"
RUN_MODE="${RUN_MODE:-full}"
NANO_CPUS="${SLURM_CPUS_PER_TASK:-8}"
WORKERS="${WORKERS:-${NANO_CPUS}}"
NANO_DRY_RUN=false
if [[ "$#" == 1 && "${1:-}" == --dry-run ]]; then
    NANO_DRY_RUN=true
elif [[ "$#" != 0 ]]; then
    echo "Usage: $0 [--dry-run]" >&2; exit 1
fi
if [[ "${RUN_MODE}" != full && "${RUN_MODE}" != smoke ]]; then
    echo "RUN_MODE must be full or smoke" >&2; exit 1
fi
for NANO_SETTING in "CPUS=${NANO_CPUS}" "WORKERS=${WORKERS}"; do
    if ! [[ "${NANO_SETTING#*=}" =~ ^[1-9][0-9]{0,5}$ ]]; then
        echo "${NANO_SETTING%%=*} must be a positive integer" >&2; exit 1
    fi
done
if (( WORKERS > NANO_CPUS )); then
    echo "WORKERS must not exceed allocated SLURM_CPUS_PER_TASK=${NANO_CPUS}" >&2; exit 1
fi
for NANO_NAME in NANO_CLUSTER_ROOT NANO_REPO_DIR NANO_CONDA_ROOT NANO_ENV_PATH NANO_POOL_ROOT NANO_BASELINE_ROOT; do
    if [[ "${!NANO_NAME}" != /* ]]; then
        echo "${NANO_NAME} must be an absolute path" >&2; exit 1
    fi
done
normalize_path() {
    local NANO_COMPONENT
    local -a NANO_COMPONENTS NANO_NORMALIZED=()
    IFS=/ read -r -a NANO_COMPONENTS <<< "$1"
    for NANO_COMPONENT in "${NANO_COMPONENTS[@]}"; do
        case "${NANO_COMPONENT}" in
            ''|.) ;;
            ..) if (( ${#NANO_NORMALIZED[@]} )); then unset 'NANO_NORMALIZED[-1]'; fi ;;
            *) NANO_NORMALIZED+=("${NANO_COMPONENT}") ;;
        esac
    done
    local IFS=/
    printf '/%s' "${NANO_NORMALIZED[*]}"
}
NANO_OUTPUT_CHECK="$(normalize_path "${NANO_BASELINE_ROOT}")"
for NANO_SOURCE in "${NANO_REPO_DIR}" "${NANO_POOL_ROOT}"; do
    NANO_SOURCE_CHECK="$(normalize_path "${NANO_SOURCE}")"
    if [[ "${NANO_OUTPUT_CHECK}" == / || "${NANO_SOURCE_CHECK}" == / \
        || "${NANO_OUTPUT_CHECK}" == "${NANO_SOURCE_CHECK}" \
        || "${NANO_OUTPUT_CHECK}" == "${NANO_SOURCE_CHECK}/"* \
        || "${NANO_SOURCE_CHECK}" == "${NANO_OUTPUT_CHECK}/"* ]]; then
        echo "NANO_BASELINE_ROOT must not overlap repository or source banks: ${NANO_SOURCE}" >&2; exit 1
    fi
done

NANO_ARGS=(--data-root "${NANO_POOL_ROOT}" --output-root "${NANO_BASELINE_ROOT}" \
    --workers "${WORKERS}" --run-mode "${RUN_MODE}")
echo "Baseline mode=${RUN_MODE} algorithms=catboost,xgboost workers=${WORKERS} threads_per_fit=1 device=cpu"
echo "Existing banks=${NANO_POOL_ROOT}"
echo "Outputs=${NANO_BASELINE_ROOT}/${RUN_MODE}"
echo "Settings: confounding/covariate x uniform(IID)/shift(OOD)/mixed; support-only fitting, query-AUROC selection."
if [[ "${RUN_MODE}" == full ]]; then
    echo "Plan: 20 configurations per algorithm/setting; validation=3200 tasks; test=3200 tasks x 5 repetitions."
    echo "12 selected parameter configurations; 768000 validation fits and 192000 test fits."
else
    echo "Smoke plan: 2 configurations per algorithm/setting; validation=4 tasks; test=4 tasks x 1 repetition."
fi
echo "One invocation runs tuning -> selection -> testing -> summaries; completed work is reused on restart."
printf 'Command:'; printf ' %q' python -u -m tabicl.nano_graph_u.pool_baselines "${NANO_ARGS[@]}"; printf '\n'
if [[ "${NANO_DRY_RUN}" == true ]]; then exit 0; fi

# shellcheck disable=SC1091
source "${NANO_CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${NANO_ENV_PATH}"
cd "${NANO_REPO_DIR}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python - <<'PY'
from importlib import import_module
from importlib.metadata import version

for name in ("catboost", "xgboost", "h5py"):
    try:
        import_module(name)
    except ImportError as exc:
        raise SystemExit(
            f"Missing baseline dependency {name}: {exc}\n"
            "Install in this environment with: python -m pip install -e '.[nano,baselines]'"
        ) from exc
    print(f"{name}: {version(name)}", flush=True)
PY
python -u -m tabicl.nano_graph_u.pool_baselines "${NANO_ARGS[@]}"
echo "POOL_BASELINES_JOB_COMPLETE mode=${RUN_MODE} root=${NANO_BASELINE_ROOT}/${RUN_MODE}"
