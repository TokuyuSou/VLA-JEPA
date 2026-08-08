#!/usr/bin/env bash
# Watchdog for run_asic_contract_sweep_3gpu.sh.
#
# The sweep is resumable -- completed outputs are reused -- so recovery is
# simply relaunching it.  This polls progress and relaunches when the driver has
# died or has stopped making progress, and prints one line per decision so a
# Monitor can surface stalls immediately.
#
#   --dry-run   report the decision it would take and exit, without acting.
#
# Emits, one line per poll only when something is worth knowing:
#   PROGRESS n/total   RESTART reason   STALL reason   DONE   GIVEUP reason
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRIVER="${HERE}/run_asic_contract_sweep_3gpu.sh"
RESULTS="/home/cao/vla-jepa-libero-runtime/results"
TAG=""
SCALES=""
SKIPS="0.6,0.8"
METHODS="tmt_aux0,single"
GPUS="0,1,2"
EXPECTED=40
RUN_GLOB=""
POLL=120
STALL_SECONDS=2100          # 35 min: one group is two ~8 min evaluations
MAX_RESTARTS=6
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --asic-tag) TAG="${2:?}"; shift 2 ;;
    --asic-scales) SCALES="${2:?}"; shift 2 ;;
    --skips) SKIPS="${2:?}"; shift 2 ;;
    --methods) METHODS="${2:?}"; shift 2 ;;
    --gpus) GPUS="${2:?}"; shift 2 ;;
    --expected) EXPECTED="${2:?}"; shift 2 ;;
    --run-glob) RUN_GLOB="${2:?}"; shift 2 ;;
    --extra-driver-args) EXTRA_ARGS="${2:?}"; shift 2 ;;
    --poll) POLL="${2:?}"; shift 2 ;;
    --stall-seconds) STALL_SECONDS="${2:?}"; shift 2 ;;
    --max-restarts) MAX_RESTARTS="${2:?}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$TAG" ]] || { echo "--asic-tag is required" >&2; exit 2; }
: "${EXTRA_ARGS:=}"
: "${RUN_GLOB:=*_task*/*asic_${TAG}}"

LOG_DIR="${RESULTS}/asic_contract_sweeps/${TAG}"
mkdir -p "$LOG_DIR"
WATCH_LOG="${LOG_DIR}/watchdog.log"

completed() {
  # `set -o pipefail` would otherwise propagate ls's failure when nothing has
  # completed yet, killing the watchdog exactly when it is most needed.
  { ls -d "${RESULTS}"/*/${RUN_GLOB}/skip0.*/summary.json 2>/dev/null || true; } | wc -l
}
driver_running() {
  pgrep -f "run_asic_contract_sweep_3gpu.sh.*--asic-tag ${TAG}" > /dev/null 2>&1
}
sweep_containers() {
  { docker ps --filter "name=cao-sweep" --format '{{.Names}}' 2>/dev/null || true; } | wc -l
}
note() {
  printf '%s %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$WATCH_LOG"
}
relaunch() {
  # Stale containers from a killed lane would keep a GPU and a port busy.
  docker ps --filter "name=cao-sweep" --format '{{.Names}}' 2>/dev/null \
    | xargs -r docker rm -f > /dev/null 2>&1 || true
  pkill -f "run_asic_contract_sweep_3gpu.sh.*--asic-tag ${TAG}" > /dev/null 2>&1 || true
  sleep 5
  nohup bash "$DRIVER" --asic-tag "$TAG" \
    ${SCALES:+--asic-scales "$SCALES"} \
    --skips "$SKIPS" --methods "$METHODS" --gpus "$GPUS" $EXTRA_ARGS \
    < /dev/null >> "${LOG_DIR}/relaunch.log" 2>&1 &
}

count="$(completed)"
if [[ "$DRY_RUN" -eq 1 ]]; then
  if [[ "$count" -ge "$EXPECTED" ]]; then verdict="DONE"
  elif driver_running; then verdict="healthy (driver running)"
  else verdict="would RESTART (driver absent)"; fi
  note "DRYRUN completed=${count}/${EXPECTED} containers=$(sweep_containers) -> ${verdict}"
  exit 0
fi

note "WATCH start tag=${TAG} completed=${count}/${EXPECTED} poll=${POLL}s stall=${STALL_SECONDS}s"
last_count="$count"
last_progress="$(date +%s)"
restarts=0

while true; do
  sleep "$POLL"
  count="$(completed)"
  now="$(date +%s)"

  if [[ "$count" -gt "$last_count" ]]; then
    note "PROGRESS ${count}/${EXPECTED}"
    last_count="$count"
    last_progress="$now"
    restarts=0
  fi

  if [[ "$count" -ge "$EXPECTED" ]]; then
    note "DONE ${count}/${EXPECTED}"
    exit 0
  fi

  stalled=0
  reason=""
  if ! driver_running; then
    stalled=1
    reason="driver process absent"
  elif (( now - last_progress > STALL_SECONDS )); then
    stalled=1
    reason="no new result for $(( (now - last_progress) / 60 )) min (containers=$(sweep_containers))"
  fi

  if [[ "$stalled" -eq 1 ]]; then
    if (( restarts >= MAX_RESTARTS )); then
      note "GIVEUP after ${restarts} restarts without progress: ${reason}"
      exit 1
    fi
    restarts=$(( restarts + 1 ))
    note "RESTART #${restarts} at ${count}/${EXPECTED}: ${reason}"
    relaunch
    last_progress="$(date +%s)"
  fi
done
