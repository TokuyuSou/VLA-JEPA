#!/usr/bin/env bash
set -euo pipefail

# Train the observation-centric rollout-1 multi-task predictor independently on
# LIBERO-Spatial, LIBERO-Object, and LIBERO-Goal, one suite per physical GPU.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export VLA_JEPA_ROOT="$REPO_ROOT"
COMPOSE="${REPO_ROOT}/docker/compose.latent-predictor.yaml"
PYTHON_BIN="/persistent/envs/vla-jepa/bin/python"
MAX_UPDATE_NORM="1.5"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-update-norm)
      MAX_UPDATE_NORM="${2:?missing value for --max-update-norm}"
      shift 2
      ;;
    --help|-h)
      echo "Usage: $0 [--max-update-norm FLOAT]"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done
if [[ ! "$MAX_UPDATE_NORM" =~ ^[0-9]+([.][0-9]+)?$ ]] || \
   ! awk -v value="$MAX_UPDATE_NORM" 'BEGIN { exit !(value > 0) }'; then
  echo "--max-update-norm must be positive" >&2
  exit 2
fi
RUN_NAME="d256_l4_cosine_only_balanced_rollout1_maxupd${MAX_UPDATE_NORM}_seed7"
RUNTIME_ROOT="/home/cao/vla-jepa-runtime"
LOG_ROOT="${RUNTIME_ROOT}/observation_centric_predictor/other_suite_multitask_launcher/maxupd${MAX_UPDATE_NORM}"
SUITES=(libero_spatial libero_object libero_goal)
GPUS=(0 1 2)
PIDS=()

mkdir -p "$LOG_ROOT"
printf '%s\n' "$$" > "$LOG_ROOT/launcher.pid"

for index in 0 1 2; do
  suite="${SUITES[$index]}"
  output="${RUNTIME_ROOT}/observation_centric_predictor/${suite}_multitask/runs/${RUN_NAME}"
  container="cao-obs-${suite#libero_}-rollout1-gpu${GPUS[$index]}"
  if [[ -e "$output" ]]; then
    echo "refusing existing training output: $output" >&2
    exit 1
  fi
  if docker ps -a --format '{{.Names}}' | grep -Fxq "$container"; then
    echo "refusing existing container: $container" >&2
    exit 1
  fi
done

run_suite() {
  local suite="$1" gpu="$2"
  local container="cao-obs-${suite#libero_}-rollout1-gpu${gpu}"
  local manifest="/workspace/VLA-JEPA/examples/LIBERO/observation_centric_predictor/configs/${suite}.json"
  local output="/persistent/observation_centric_predictor/${suite}_multitask/runs/${RUN_NAME}"
  local host_output="${RUNTIME_ROOT}/observation_centric_predictor/${suite}_multitask/runs/${RUN_NAME}"
  local launch_log="${LOG_ROOT}/${suite}.log"

  docker compose -f "$COMPOSE" run --rm -T \
    --name "$container" \
    -e "CUDA_VISIBLE_DEVICES=${gpu}" \
    latent-predictor \
    "$PYTHON_BIN" \
    -m examples.LIBERO.observation_centric_predictor.train_multitask \
    --manifest "$manifest" \
    --data-root /persistent \
    --output "$output" \
    --device cuda:0 \
    --seed 7 \
    --epochs 20 \
    --patience 5 \
    --batch-size 64 \
    --num-workers 4 \
    --rollout-steps 1 \
    --learning-rate 3e-4 \
    --weight-decay 0.05 \
    --warmup-steps 100 \
    --gradient-clip 1.0 \
    --scheduled-sampling 0.5 \
    --max-update-norm "$MAX_UPDATE_NORM" \
    --max-train-steps 0 \
    --max-val-batches 0 \
    --log-every 20 \
    > "$launch_log" 2>&1

  test -s "$host_output/summary.json"
  test -s "$host_output/checkpoints/best.pt"
  test -s "$host_output/checkpoints/last.pt"
  test -s "$host_output/run_config.json"
  test -s "$host_output/dataset_summary.json"
  rg -q '"status": "complete"' "$host_output/summary.json"
  rg -q '"rollout_steps": 1' "$host_output/run_config.json"
  rg -q "\"max_update_norm\": ${MAX_UPDATE_NORM}" "$host_output/run_config.json"
  echo "training complete: suite=$suite output=$host_output"
}

for index in 0 1 2; do
  run_suite "${SUITES[$index]}" "${GPUS[$index]}" &
  PIDS+=("$!")
done

failed=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done
if [[ "$failed" -ne 0 ]]; then
  echo "one or more suite training jobs failed" >&2
  exit 1
fi

echo "all three suite multi-task training jobs complete"
