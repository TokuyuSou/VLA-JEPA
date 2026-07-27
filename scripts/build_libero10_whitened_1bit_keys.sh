#!/usr/bin/env bash
set -euo pipefail

# Build the predictor-error-whitened 1-bit retrieval keys for every LIBERO-10
# task. Each task needs its own residual calibration: the basis solves a
# generalized eigenproblem between the anchor scatter and the residual scatter,
# so both must come from the same episodes of the same task.
# Completed outputs are validated and reused; partial outputs are refused.

usage() {
  cat <<'EOF'
Usage:
  scripts/build_libero10_whitened_1bit_keys.sh
    [--task-suite NAME] [--output-dim N] [--shrinkage F] [--gpu N] [--tasks CSV]
EOF
}

TASK_SUITE=libero_10
OUTPUT_DIM=128
SHRINKAGE=0.7
GPU_ID=0
TASKS_CSV="0,1,2,3,4,5,6,7,8,9"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --task-suite) TASK_SUITE="${2:?missing value for --task-suite}"; shift 2 ;;
    --output-dim) OUTPUT_DIM="${2:?missing value for --output-dim}"; shift 2 ;;
    --shrinkage) SHRINKAGE="${2:?missing value for --shrinkage}"; shift 2 ;;
    --gpu) GPU_ID="${2:?missing value for --gpu}"; shift 2 ;;
    --tasks) TASKS_CSV="${2:?missing value for --tasks}"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
if [[ ! "$OUTPUT_DIM" =~ ^[0-9]+$ ]] || (( OUTPUT_DIM < 1 )); then
  echo "--output-dim must be a positive integer" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export VLA_JEPA_ROOT="$REPO_ROOT"
COMPOSE="${REPO_ROOT}/docker/compose.latent-predictor.yaml"
PYTHON_BIN="/persistent/envs/vla-jepa/bin/python"
RUNTIME_HOST="/home/cao/vla-jepa-runtime"
PREDICTOR="/persistent/observation_centric_predictor/${TASK_SUITE}_multitask/runs/d256_l4_cosine_only_balanced_rollout1_maxupd1.5_seed7/checkpoints/best.pt"
[[ -s "${RUNTIME_HOST}${PREDICTOR#/persistent}" ]] || {
  echo "missing predictor checkpoint: ${RUNTIME_HOST}${PREDICTOR#/persistent}" >&2
  exit 1
}

complete_calibration() {
  local host="$1"
  [[ -s "$host/metadata.json" && -s "$host/nuisance.npz" ]] || return 1
  grep -Fq '"purpose": "vla_jepa_predictor_residual_covariance"' "$host/metadata.json" || return 1
  grep -Fq '"status": "complete"' "$host/metadata.json" || return 1
}

complete_keys() {
  local host="$1"
  [[ -s "$host/metadata.json" && -s "$host/codes.npz" && -s "$host/pca.npz" ]] || return 1
  grep -Fq '"status": "complete"' "$host/metadata.json" || return 1
  grep -Fq '"quantization": "rabitq_1bit"' "$host/metadata.json" || return 1
  grep -Fq '"fit_episode_source": "residual_calibration"' "$host/metadata.json" || return 1
}

IFS=',' read -r -a TASKS <<< "$TASKS_CSV"
for task in "${TASKS[@]}"; do
  TASK_NAME="${TASK_SUITE}_task${task}"
  ORACLE="/persistent/oracles/${TASK_NAME}_stride1"
  FEATURES="/persistent/latent_predictor/${TASK_NAME}/features"
  CALIBRATION="/persistent/anchored_predictor/${TASK_NAME}/compression/residuals_seed7"
  KEYS="/persistent/anchored_predictor/${TASK_NAME}/compression/w${OUTPUT_DIM}_1bit_seed7"
  for input in "$ORACLE/metadata.json" "$FEATURES/metadata.json"; do
    [[ -s "${RUNTIME_HOST}${input#/persistent}" ]] ||
      { echo "missing required input: ${RUNTIME_HOST}${input#/persistent}" >&2; exit 1; }
  done

  if complete_calibration "${RUNTIME_HOST}${CALIBRATION#/persistent}"; then
    echo "[reuse] calibration ${TASK_NAME}"
  else
    [[ -e "${RUNTIME_HOST}${CALIBRATION#/persistent}" ]] &&
      { echo "refusing partial calibration: ${CALIBRATION}" >&2; exit 1; }
    echo "[build] calibration ${TASK_NAME}"
    docker compose -f "$COMPOSE" run --rm -T \
      -e "NVIDIA_VISIBLE_DEVICES=${GPU_ID}" latent-predictor \
      "$PYTHON_BIN" -m examples.LIBERO.prepare_residual_calibration \
      --oracle "$ORACLE" --features "$FEATURES" \
      --checkpoint "$PREDICTOR" --task-id "$task" \
      --output "$CALIBRATION" --device cuda:0 >/dev/null
  fi

  if complete_keys "${RUNTIME_HOST}${KEYS#/persistent}"; then
    echo "[reuse] keys ${TASK_NAME}"
    continue
  fi
  [[ -e "${RUNTIME_HOST}${KEYS#/persistent}" ]] &&
    { echo "refusing partial key store: ${KEYS}" >&2; exit 1; }
  echo "[build] keys ${TASK_NAME} d=${OUTPUT_DIM} shrinkage=${SHRINKAGE}"
  docker compose -f "$COMPOSE" run --rm -T \
    -e "NVIDIA_VISIBLE_DEVICES=${GPU_ID}" latent-predictor \
    "$PYTHON_BIN" -m examples.LIBERO.prepare_slot_pca \
    --oracle "$ORACLE" --features "$FEATURES" --output "$KEYS" \
    --output-dim "$OUTPUT_DIM" --max-fit-samples 32768 --batch-size 256 \
    --seed 7 --device cuda:0 \
    --nuisance "$CALIBRATION" --shrinkage "$SHRINKAGE" \
    --quantization rabitq_1bit >/dev/null
done

echo "whitened 1-bit key stores ready for ${TASK_SUITE} tasks ${TASKS_CSV}"
