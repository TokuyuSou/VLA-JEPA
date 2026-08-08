#!/usr/bin/env bash
# Three-GPU queue for one ASIC numerical contract.
#
# Runs every (method, task) group for LIBERO-10 at the requested skip rates
# under a single frozen scale table, so the whole sweep shares one numerical
# contract and lands in one result directory named by --asic-tag.  Completed
# outputs are reused, so the sweep is resumable.
#
# Usage:
#   scripts/run_asic_contract_sweep_3gpu.sh \
#     --asic-scales /persistent/asic_precision/<run>/scales.json \
#     --asic-tag <name> [--skips 0.6,0.8] [--methods single,tmt_aux0]
#     [--tasks 0-9] [--gpus 0,1,2] [--workers 8] [--output-chunk 512]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GROUP_RUNNER="${HERE}/run_full_skip_sweep_task_group.sh"
SCALES=""
TAG=""
SKIPS="0.6,0.8"
METHODS="tmt_aux0,single"
TASKS="0 1 2 3 4 5 6 7 8 9"
GPUS="0 1 2"
WORKERS=8
CHUNK=512
SUITE="libero_10"
PCA_DIM=32
PRECISION="asic_bf8_bf16"
LOG_ROOT="/home/cao/vla-jepa-libero-runtime/results/asic_contract_sweeps"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --asic-scales) SCALES="${2:?}"; shift 2 ;;
    --asic-tag) TAG="${2:?}"; shift 2 ;;
    --skips) SKIPS="${2:?}"; shift 2 ;;
    --methods) METHODS="${2:?}"; shift 2 ;;
    --tasks) TASKS="$(tr ',' ' ' <<< "${2:?}")"; shift 2 ;;
    --gpus) GPUS="$(tr ',' ' ' <<< "${2:?}")"; shift 2 ;;
    --workers) WORKERS="${2:?}"; shift 2 ;;
    --output-chunk) CHUNK="${2:?}"; shift 2 ;;
    --task-suite) SUITE="${2:?}"; shift 2 ;;
    --pca-dim) PCA_DIM="${2:?}"; shift 2 ;;
    --local-precision) PRECISION="${2:?}"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$TAG" ]] || { echo "--asic-tag is required (it names the log directory)" >&2; exit 2; }
case "$PRECISION" in
  reference) ;;
  asic_bf8_bf16)
    [[ -n "$SCALES" ]] || { echo "--asic-scales is required for asic_bf8_bf16" >&2; exit 2; } ;;
  *) echo "--local-precision must be reference or asic_bf8_bf16" >&2; exit 2 ;;
esac

LOG_DIR="${LOG_ROOT}/${TAG}"
mkdir -p "$LOG_DIR"

# Build the queue: one line per (method, task) group.
QUEUE_FILE="${LOG_DIR}/queue.txt"
: > "$QUEUE_FILE"
for method in $(tr ',' ' ' <<< "$METHODS"); do
  for task in $TASKS; do
    echo "${method} ${task}" >> "$QUEUE_FILE"
  done
done
TOTAL="$(wc -l < "$QUEUE_FILE")"
echo "queued ${TOTAL} groups (suite=${SUITE} precision=${PRECISION} methods=${METHODS} tasks=${TASKS// /,} skips=${SKIPS} pca=${PCA_DIM}) tag=${TAG}"

# Static round-robin over the GPUs; each lane walks its own slice serially.
lane() {
  local gpu="$1" index=0
  while read -r method task <&3; do
    if (( index % $(wc -w <<< "$GPUS") == $2 )); then
      echo "[lane ${gpu}] start ${method} task${task} $(date +%H:%M:%S)"
      # --pca-dim is rejected by the group runner for non-single methods, and
      # the --asic-* arguments are rejected outright at reference precision.
      extra=()
      [[ "$method" == "single" ]] && extra=(--pca-dim "$PCA_DIM")
      if [[ "$PRECISION" == "asic_bf8_bf16" ]]; then
        extra+=(--asic-scales "$SCALES" --asic-tag "$TAG" --asic-output-chunk "$CHUNK")
      fi
      "$GROUP_RUNNER" --method "$method" --task-suite "$SUITE" --task-id "$task" \
        --gpu "$gpu" --workers "$WORKERS" --skips "$SKIPS" \
        --local-precision "$PRECISION" "${extra[@]}" \
        < /dev/null >> "${LOG_DIR}/lane_gpu${gpu}.log" 2>&1 \
        || echo "[lane ${gpu}] FAILED ${method} task${task}" | tee -a "${LOG_DIR}/lane_gpu${gpu}.log"
      echo "[lane ${gpu}] done  ${method} task${task} $(date +%H:%M:%S)"
    fi
    index=$((index + 1))
  done 3< "$QUEUE_FILE"
}

pids=()
slot=0
for gpu in $GPUS; do
  lane "$gpu" "$slot" >> "${LOG_DIR}/driver.log" 2>&1 &
  pids+=("$!")
  slot=$((slot + 1))
done
echo "driver logs: ${LOG_DIR}"
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
echo "sweep finished with status ${status}"
exit "$status"
