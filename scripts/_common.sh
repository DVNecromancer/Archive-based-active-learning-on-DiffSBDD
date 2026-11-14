# Shared setup for the run scripts. Not meant to be executed directly.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "${HERE}")"

if [[ -f "${ROOT}/configs/paths.local.env" ]]; then
  # shellcheck disable=SC1091
  source "${ROOT}/configs/paths.local.env"
else
  # shellcheck disable=SC1091
  source "${ROOT}/configs/paths.env"
fi
# shellcheck disable=SC1091
source "${ROOT}/configs/gates_drd2_6cm4.env"

NUM_ROUNDS="${NUM_ROUNDS:-20}"

# Arguments shared by every arm, including the no-training baseline. These
# describe the target, the sampling budget, the compute layout and the gates,
# none of which differ between arms.
CORE_ARGS=(
  --tools_dir "${TOOLS_DIR}"
  --repo_dir "${REPO_DIR}"
  --pdbfile "${RECEPTOR_PDB}"
  --receptor_pdb "${RECEPTOR_PDB}"
  --ref_ligand "${REF_LIGAND}"
  --reference_pose "${REF_LIGAND}"
  --grid_zip "${GRID_ZIP}"
  --target_prefix "${TARGET_PREFIX:-6CM4}"
  --num_rounds "${NUM_ROUNDS}"
  --target_unique "${TARGET_UNIQUE}"
  --batch_n "${BATCH_N}"
  --partial_min_unique "${PARTIAL_MIN_UNIQUE}"
  "${COMPUTE[@]}"
  "${DOCKING_SETTINGS[@]}"
  "${REQUIRED_INTERACTION[@]}"
  "${CONTROLLED_INTERACTION[@]}"
  "${SELECTION[@]}"
  "${PREDOCKING_GATES[@]}"
  "${DOCKING_SCORE_GATE[@]}"
)

# The two fine-tuning arms additionally need the starting checkpoint, the
# architecture config and the fine-tuning hyperparameters. baseline_loop.py
# accepts none of these: it never trains, so it takes a single frozen
# --checkpoint instead and has no notion of a config to resolve.
TRAINING_ARM_ARGS=(
  "${CORE_ARGS[@]}"
  --initial_checkpoint "${INITIAL_CHECKPOINT}"
  --initial_config "${INITIAL_CONFIG}"
  "${FINETUNE[@]}"
)

# Kept for backward compatibility with any older local copies of the run
# scripts that referenced COMMON_ARGS directly.
COMMON_ARGS=("${TRAINING_ARM_ARGS[@]}")

# Any extra arguments given to the run script are appended verbatim, so a
# resume looks like:
#   ./scripts/run_archive.sh --resume --resume_round 12 --resume_from sampling
#
# Usage: launch <arm-name> <entrypoint.py> <arg>...
launch () {
  local arm="$1"; shift
  local entrypoint="$1"; shift
  local run_dir="${RUN_ROOT}/${arm}"
  mkdir -p "${run_dir}" "${LOG_DIR}"
  local log="${LOG_DIR}/${arm}_$(date +%Y%m%d_%H%M%S).log"

  echo "Arm:        ${arm}"
  echo "Entrypoint: ${entrypoint}"
  echo "Run dir:    ${run_dir}"
  echo "Log:        ${log}"

  python -u "${TOOLS_DIR}/${entrypoint}" \
    --run_dir "${run_dir}" \
    "$@" 2>&1 | tee "${log}"
}
