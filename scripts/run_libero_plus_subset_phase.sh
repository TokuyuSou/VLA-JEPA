#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/run_libero_plus_subset_phase.sh
    --phase phase1|phase2 --subset PATH --run-tag NAME
    [--gpus CSV] [--workers N]

phase1: Exact skip 0.0 and Single-stage skip 0.6/0.8.
phase2: TMT skip 0.6/0.8, paired to phase1's shared Exact baseline.

The script is restartable: complete task outputs are reused and only incomplete
conditions are retried. Run it under setsid/nohup for SSH-independent execution.
EOF
}

PHASE=""
SUBSET=""
RUN_TAG=""
GPUS_CSV="0,1,2"
WORKERS=8
while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="${2:?missing value for --phase}"; shift 2 ;;
    --subset) SUBSET="${2:?missing value for --subset}"; shift 2 ;;
    --run-tag) RUN_TAG="${2:?missing value for --run-tag}"; shift 2 ;;
    --gpus) GPUS_CSV="${2:?missing value for --gpus}"; shift 2 ;;
    --workers) WORKERS="${2:?missing value for --workers}"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$PHASE" in
  phase1) METHOD=single; SKIPS="0.0,0.6,0.8" ;;
  phase2) METHOD=tmt_aux0; SKIPS="0.6,0.8" ;;
  *) echo "--phase must be phase1 or phase2" >&2; exit 2 ;;
esac
[[ -s "$SUBSET" ]] || { echo "missing --subset: $SUBSET" >&2; exit 2; }
[[ "$RUN_TAG" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] ||
  { echo "invalid --run-tag" >&2; exit 2; }
[[ "$WORKERS" =~ ^[0-9]+$ ]] && (( WORKERS >= 1 && WORKERS <= 8 )) ||
  { echo "--workers must be in [1, 8]" >&2; exit 2; }

IFS=',' read -r -a GPUS <<< "$GPUS_CSV"
(( ${#GPUS[@]} >= 1 )) || { echo "--gpus is empty" >&2; exit 2; }
declare -A SEEN_GPUS=()
for gpu in "${GPUS[@]}"; do
  [[ "$gpu" =~ ^[0-9]+$ ]] || { echo "invalid GPU: $gpu" >&2; exit 2; }
  [[ -z "${SEEN_GPUS[$gpu]:-}" ]] || { echo "duplicate GPU: $gpu" >&2; exit 2; }
  SEEN_GPUS[$gpu]=1
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULT_HOST="/home/cao/vla-jepa-libero-runtime"
PLUS_ROOT="${RESULT_HOST}/libero_plus/source"
PLUS_CONFIG="${RESULT_HOST}/libero_plus/config"
PLUS_IMAGE="cao/vla-jepa-libero-plus-eval:py310-4976dc3"
MANIFEST="${PLUS_ROOT}/libero/libero/benchmark/task_classification.json"
SUBSET="$(cd "$(dirname "$SUBSET")" && pwd)/$(basename "$SUBSET")"
RUN_ROOT="${RESULT_HOST}/results/libero_plus_zero_shot/${RUN_TAG}"
LOG_ROOT="${RUN_ROOT}/logs/${PHASE}"
STATUS_ROOT="${RUN_ROOT}/status"
mkdir -p "$LOG_ROOT" "$STATUS_ROOT" "${RUN_ROOT}/aggregates"

FAILED_MARKER="${STATUS_ROOT}/${PHASE}.FAILED"
COMPLETE_MARKER="${STATUS_ROOT}/${PHASE}.COMPLETE"
rm -f "$FAILED_MARKER"
trap 'status=$?; if [[ $status -ne 0 ]]; then date --iso-8601=seconds > "$FAILED_MARKER"; fi' EXIT

TASKS=()
for task_id in $(seq 0 9); do
  for suite in libero_10 libero_goal libero_object libero_spatial; do
    TASKS+=("${suite}:${task_id}")
  done
done

run_lane() {
  local lane="$1" gpu="$2" item suite task_id log port
  for ((index=lane; index<${#TASKS[@]}; index+=${#GPUS[@]})); do
    item="${TASKS[$index]}"
    suite="${item%%:*}"
    task_id="${item##*:}"
    log="${LOG_ROOT}/${suite}_task${task_id}.log"
    port=$((12000 + 100 * (${PHASE#phase}) + gpu))
    {
      echo "start=$(date --iso-8601=seconds) phase=${PHASE} gpu=${gpu}"
      "$REPO_ROOT/scripts/run_full_skip_sweep_task_group.sh" \
        --method "$METHOD" \
        --task-suite "$suite" \
        --task-id "$task_id" \
        --gpu "$gpu" \
        --port "$port" \
        --workers "$WORKERS" \
        --skips "$SKIPS" \
        --pca-dim 128 \
        --libero-plus-root "$PLUS_ROOT" \
        --libero-plus-config "$PLUS_CONFIG" \
        --libero-plus-docker-image "$PLUS_IMAGE" \
        --libero-plus-category all \
        --libero-plus-subset "$SUBSET" \
        --libero-plus-run-tag "$RUN_TAG"
      echo "complete=$(date --iso-8601=seconds) phase=${PHASE} gpu=${gpu}"
    } >> "$log" 2>&1
  done
}

pids=()
for lane in "${!GPUS[@]}"; do
  run_lane "$lane" "${GPUS[$lane]}" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

summarize() {
  docker run --rm --network none \
    -e PYTHONPATH="$REPO_ROOT" \
    -v "${REPO_ROOT}:${REPO_ROOT}:ro" \
    -v "${RESULT_HOST}:${RESULT_HOST}" \
    -w "$REPO_ROOT" \
    "$PLUS_IMAGE" \
    python3 examples/LIBERO/summarize_libero_plus.py "$@"
}

if [[ "$PHASE" == phase1 ]]; then
  METHOD_ROOT="${RUN_ROOT}/single_stage_skip"
  summarize \
    --root "$METHOD_ROOT" --manifest "$MANIFEST" --subset "$SUBSET" \
    --skip-rate 0.0 --output "${RUN_ROOT}/aggregates/exact_skip0.0.json"
  for skip in 0.6 0.8; do
    summarize \
      --root "$METHOD_ROOT" --manifest "$MANIFEST" --subset "$SUBSET" \
      --skip-rate "$skip" --baseline-skip-rate 0.0 \
      --output "${RUN_ROOT}/aggregates/single_stage_skip${skip}.json"
  done
else
  METHOD_ROOT="${RUN_ROOT}/tmt_skip"
  BASELINE_ROOT="${RUN_ROOT}/single_stage_skip"
  [[ -s "${RUN_ROOT}/aggregates/exact_skip0.0.json" ]] ||
    { echo "phase2 requires the complete phase1 Exact baseline" >&2; exit 1; }
  for skip in 0.6 0.8; do
    summarize \
      --root "$METHOD_ROOT" --manifest "$MANIFEST" --subset "$SUBSET" \
      --skip-rate "$skip" --baseline-skip-rate 0.0 \
      --baseline-root "$BASELINE_ROOT" \
      --output "${RUN_ROOT}/aggregates/tmt_skip${skip}.json"
  done
fi

date --iso-8601=seconds > "$COMPLETE_MARKER"
rm -f "$FAILED_MARKER"
trap - EXIT
echo "${PHASE} complete: ${RUN_ROOT}"
