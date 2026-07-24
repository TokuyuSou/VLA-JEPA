#!/usr/bin/env bash
set -euo pipefail

# Dynamic three-GPU queue. A queue item is one method/suite/task group; every
# missing skip rate is evaluated while that group's policy server remains loaded.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GROUP_RUNNER="$REPO_ROOT/scripts/run_full_skip_sweep_task_group.sh"
LOG_ROOT="/home/cao/vla-jepa-runtime/evaluation_logs/full_skip_sweep_single_tmt_aux0"
STATE_ROOT="/home/cao/vla-jepa-runtime/evaluation_state/full_skip_sweep_single_tmt_aux0"
QUEUE="$STATE_ROOT/groups.tsv"
INDEX="$STATE_ROOT/next_index"
QUEUE_LOCK="$STATE_ROOT/queue.lock"
SKIPS="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0"
mkdir -p "$LOG_ROOT" "$STATE_ROOT"

exec 9>"$STATE_ROOT/fleet.lock"
flock -n 9 || {
  echo "another full skip-sweep supervisor holds $STATE_ROOT/fleet.lock" >&2
  exit 1
}

rm -f "$STATE_ROOT/ALL_COMPLETE" "$STATE_ROOT/FLEET_FAILED"
find "$STATE_ROOT" -maxdepth 1 -type f \
  \( -name '*.running' -o -name '*.complete' -o -name '*.failed' \) -delete

free_kib=$(df --output=avail /home | tail -1 | tr -d ' ')
(( free_kib >= 80 * 1024 * 1024 )) || {
  echo "less than 80 GiB free on /home; refusing full sweep" >&2
  exit 1
}
docker image inspect vla-jepa:ngc25.03 >/dev/null
docker image inspect cao/vla-jepa-libero-eval:py310-libero-8f1084e >/dev/null

declare -a GPUS=(0 1 2)
PORT_BASE=10720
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
sequence=0
for suite in libero_spatial libero_object libero_goal libero_10; do
  for task in $(seq 0 9); do
    for method in single tmt_aux0; do
      sequence=$((sequence + 1))
      printf '%03d\t%s\t%s\t%s\n' "$sequence" "$suite" "$method" "$task" >> "$QUEUE"
    done
  done
done
printf '1\n' > "$INDEX"

while IFS=$'\t' read -r seq suite method task; do
  "$GROUP_RUNNER" --method "$method" --task-suite "$suite" --task-id "$task" \
    --gpu 0 --port "$PORT_BASE" --workers 8 --skips "$SKIPS" --dry-run \
    >> "$LOG_ROOT/preflight.log" 2>&1
done < "$QUEUE"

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
  local gpu="$1" port=$((PORT_BASE + gpu)) line seq suite method task job log status
  local worker_failed=0
  while true; do
    line="$(claim_next)"
    [[ -n "$line" ]] || break
    IFS=$'\t' read -r seq suite method task <<< "$line"
    job="${seq}_${method}_${suite}_task${task}"
    log="$LOG_ROOT/${job}.log"
    rm -f "$STATE_ROOT/${job}.complete" "$STATE_ROOT/${job}.failed"
    printf '%s gpu=%s pid=%s\n' "$(date --iso-8601=seconds)" "$gpu" "$$" \
      > "$STATE_ROOT/${job}.running"
    echo "[$(date --iso-8601=seconds)] start $job gpu=$gpu" | tee -a "$log"
    status=1
    for attempt in 1 2; do
      if "$GROUP_RUNNER" --method "$method" --task-suite "$suite" --task-id "$task" \
        --gpu "$gpu" --port "$port" --workers 8 --skips "$SKIPS" >> "$log" 2>&1; then
        status=0
        break
      fi
      echo "[$(date --iso-8601=seconds)] group retry=$attempt $job" | tee -a "$log"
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
  echo "full single-stage and TMT aux0 skip sweep complete"
else
  date --iso-8601=seconds > "$STATE_ROOT/FLEET_FAILED"
  echo "full skip sweep finished with at least one failed group" >&2
fi
exit "$status"
