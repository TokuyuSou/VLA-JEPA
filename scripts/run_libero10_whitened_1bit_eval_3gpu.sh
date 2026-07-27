#!/usr/bin/env bash
set -euo pipefail

# Dynamic three-GPU queue for the predictor-error-whitened 1-bit retrieval keys.
# Everything except the key store matches the validated single-stage run, so the
# result is directly comparable to the pca64 and pca128 sweeps at the same skips.
# Each task loads the policy server once and evaluates all requested skip rates.

usage() {
  cat <<'EOF'
Usage:
  scripts/run_libero10_whitened_1bit_eval_3gpu.sh
    [--output-dim N] [--skips CSV] [--workers N] [--gpus CSV] [--dry-run]
EOF
}

OUTPUT_DIM=128
SKIPS="0.6,0.8"
WORKERS=8
GPUS_CSV="0,1,2"
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dim) OUTPUT_DIM="${2:?missing value for --output-dim}"; shift 2 ;;
    --skips) SKIPS="${2:?missing value for --skips}"; shift 2 ;;
    --workers) WORKERS="${2:?missing value for --workers}"; shift 2 ;;
    --gpus) GPUS_CSV="${2:?missing value for --gpus}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
if [[ ! "$OUTPUT_DIM" =~ ^[0-9]+$ ]] || (( OUTPUT_DIM < 1 || OUTPUT_DIM > 2048 )); then
  echo "--output-dim must be an integer in [1, 2048]" >&2
  exit 2
fi
if [[ ! "$WORKERS" =~ ^[0-9]+$ ]] || (( WORKERS < 1 || WORKERS > 8 )); then
  echo "--workers must be in [1, 8]" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GROUP_RUNNER="$REPO_ROOT/scripts/run_full_skip_sweep_task_group.sh"
# The tag follows the requested skips so a later run at other rates keeps its own
# logs and state instead of overwriting the record of an earlier sweep.
SKIP_TAG="skip$(printf '%s' "$SKIPS" | tr -d '.' | tr ',' '_')"
TAG="libero10_w${OUTPUT_DIM}1bit_${SKIP_TAG}"
LOG_ROOT="/home/cao/vla-jepa-runtime/evaluation_logs/${TAG}"
STATE_ROOT="/home/cao/vla-jepa-runtime/evaluation_state/${TAG}"
QUEUE="$STATE_ROOT/tasks.tsv"
INDEX="$STATE_ROOT/next_index"
QUEUE_LOCK="$STATE_ROOT/queue.lock"
mkdir -p "$LOG_ROOT" "$STATE_ROOT"

exec 9>"$STATE_ROOT/fleet.lock"
flock -n 9 || {
  echo "another whitened-1bit supervisor holds $STATE_ROOT/fleet.lock" >&2
  exit 1
}

rm -f "$STATE_ROOT/ALL_COMPLETE" "$STATE_ROOT/FLEET_FAILED"
find "$STATE_ROOT" -maxdepth 1 -type f \
  \( -name '*.running' -o -name '*.complete' -o -name '*.failed' \) -delete

free_kib=$(df --output=avail /home | tail -1 | tr -d ' ')
(( free_kib >= 20 * 1024 * 1024 )) || {
  echo "less than 20 GiB free on /home; refusing evaluation" >&2
  exit 1
}
docker image inspect vla-jepa:ngc25.03 >/dev/null
docker image inspect cao/vla-jepa-libero-eval:py310-libero-8f1084e >/dev/null

# Every task needs its own calibration, so a missing one has to stop the queue
# before any server starts rather than halfway through the sweep.
for task in $(seq 0 9); do
  keys="/home/cao/vla-jepa-runtime/anchored_predictor/libero_10_task${task}/compression/w${OUTPUT_DIM}_1bit_seed7"
  for file in metadata.json pca.npz codes.npz; do
    [[ -s "$keys/$file" ]] || {
      echo "missing $keys/$file; run scripts/build_libero10_whitened_1bit_keys.sh first" >&2
      exit 1
    }
  done
  grep -Fq '"quantization": "rabitq_1bit"' "$keys/metadata.json" || {
    echo "$keys is not a 1-bit key store" >&2
    exit 1
  }
  grep -Fq '"fit_episode_source": "residual_calibration"' "$keys/metadata.json" || {
    echo "$keys was not fitted on its residual calibration episodes" >&2
    exit 1
  }
done

IFS=',' read -r -a GPUS <<< "$GPUS_CSV"
PORT_BASE=10840
for gpu in "${GPUS[@]}"; do
  used_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu" | tr -d ' ')
  total_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$gpu" | tr -d ' ')
  if (( total_mib - used_mib < 24 * 1024 )); then
    echo "GPU ${gpu} has less than 24 GiB free (${used_mib}/${total_mib} MiB)" >&2
    exit 1
  fi
  port=$((PORT_BASE + gpu))
  if timeout 1 bash -c "</dev/tcp/127.0.0.1/${port}" 2>/dev/null; then
    echo "port ${port} is occupied" >&2
    exit 1
  fi
done

: > "$QUEUE"
for task in $(seq 0 9); do
  printf '%s\n' "$task" >> "$QUEUE"
done
printf '1\n' > "$INDEX"

for task in $(seq 0 9); do
  "$GROUP_RUNNER" --method single --task-suite libero_10 --task-id "$task" \
    --gpu "${GPUS[0]}" --port "$PORT_BASE" --workers "$WORKERS" --skips "$SKIPS" \
    --pca-dim "$OUTPUT_DIM" --keys whitened1bit --dry-run \
    >> "$LOG_ROOT/preflight.log" 2>&1
done
if [[ "$DRY_RUN" -eq 1 ]]; then
  cat "$LOG_ROOT/preflight.log"
  echo "preflight only; nothing was evaluated"
  exit 0
fi

claim_next() {
  local line="" current
  exec 8>"$QUEUE_LOCK"
  flock 8
  current="$(tr -d ' ' < "$INDEX")"
  line="$(sed -n "${current}p" "$QUEUE")"
  if [[ -n "$line" ]]; then
    printf '%s\n' "$((current + 1))" > "$INDEX"
  fi
  flock -u 8
  exec 8>&-
  printf '%s' "$line"
}

worker_loop() {
  local gpu="$1" port=$((PORT_BASE + gpu)) task job log status
  local worker_failed=0
  while true; do
    task="$(claim_next)"
    [[ -n "$task" ]] || break
    job="libero_10_task${task}"
    log="$LOG_ROOT/${job}.log"
    rm -f "$STATE_ROOT/${job}.complete" "$STATE_ROOT/${job}.failed"
    printf '%s gpu=%s pid=%s\n' "$(date --iso-8601=seconds)" "$gpu" "$$" \
      > "$STATE_ROOT/${job}.running"
    echo "[$(date --iso-8601=seconds)] start $job gpu=$gpu" | tee -a "$log"
    status=1
    for attempt in 1 2; do
      if "$GROUP_RUNNER" --method single --task-suite libero_10 --task-id "$task" \
        --gpu "$gpu" --port "$port" --workers "$WORKERS" --skips "$SKIPS" \
        --pca-dim "$OUTPUT_DIM" --keys whitened1bit >> "$log" 2>&1; then
        status=0
        break
      fi
      echo "[$(date --iso-8601=seconds)] retry=$attempt $job" | tee -a "$log"
      sleep 10
    done
    rm -f "$STATE_ROOT/${job}.running"
    if [[ "$status" -eq 0 ]]; then
      printf '%s gpu=%s\n' "$(date --iso-8601=seconds)" "$gpu" \
        > "$STATE_ROOT/${job}.complete"
      echo "[$(date --iso-8601=seconds)] complete $job gpu=$gpu" | tee -a "$log"
    else
      printf '%s gpu=%s\n' "$(date --iso-8601=seconds)" "$gpu" \
        > "$STATE_ROOT/${job}.failed"
      echo "[$(date --iso-8601=seconds)] FAILED $job gpu=$gpu" | tee -a "$log"
      worker_failed=1
    fi
  done
  return "$worker_failed"
}

pids=()
for gpu in "${GPUS[@]}"; do
  worker_loop "$gpu" > "$LOG_ROOT/worker_gpu${gpu}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
if find "$STATE_ROOT" -maxdepth 1 -type f -name '*.failed' | grep -q .; then
  status=1
fi
if [[ "$status" -eq 0 ]]; then
  date --iso-8601=seconds > "$STATE_ROOT/ALL_COMPLETE"
  echo "LIBERO-10 whitened ${OUTPUT_DIM}-dim 1-bit evaluation complete"
else
  date --iso-8601=seconds > "$STATE_ROOT/FLEET_FAILED"
  echo "whitened 1-bit evaluation finished with at least one failed task" >&2
fi
exit "$status"
