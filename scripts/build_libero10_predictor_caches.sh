#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export VLA_JEPA_ROOT="$repo"
runtime=/home/cao/vla-jepa-runtime
compose="$repo/docker/compose.predictor-cache.yaml"
dataset=/datasets/libero_10_no_noops_1.0.0_lerobot
checkpoint_config=/persistent/models/VLA-JEPA-release/LIBERO/config.yaml
port=10094
gpu=2
log_root="$runtime/cache_build_libero10/logs"
status_file="$runtime/cache_build_libero10/status.tsv"
server_log="$runtime/cache_build_libero10/server_10094.log"

tasks=(
  "put both the alphabet soup and the tomato sauce in the basket"
  "put both the cream cheese box and the butter in the basket"
  "turn on the stove and put the moka pot on it"
  "put the black bowl in the bottom drawer of the cabinet and close it"
  "put the white mug on the left plate and put the yellow and white mug on the right plate"
  "pick up the book and place it in the back compartment of the caddy"
  "put the white mug on the plate and put the chocolate pudding to the right of the plate"
  "put both the alphabet soup and the cream cheese box in the basket"
  "put both moka pots on the stove"
  "put the yellow and white mug in the microwave and close it"
)

mkdir -p "$log_root"
touch "$status_file"

if ss -ltn | grep -q ":$port "; then
  echo "port $port is already in use; refusing to replace an existing server" >&2
  exit 1
fi

server_pid=$(docker exec vla-jepa bash -lc \
  "nohup /persistent/envs/vla-jepa/bin/python -m deployment.model_server.server_policy \
    --ckpt_path /persistent/models/VLA-JEPA-release/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt \
    --port $port --cuda 0 --use_bf16 > /persistent/cache_build_libero10/server_10094.log 2>&1 & echo \$!")

cleanup() {
  docker exec vla-jepa bash -lc "kill $server_pid 2>/dev/null || true" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 120); do
  if ss -ltn | grep -q ":$port "; then
    break
  fi
  if ! docker exec vla-jepa bash -lc "kill -0 $server_pid" >/dev/null 2>&1; then
    echo "token server exited before becoming ready; see $server_log" >&2
    exit 1
  fi
  sleep 1
done
if ! ss -ltn | grep -q ":$port "; then
  echo "token server did not become ready; see $server_log" >&2
  exit 1
fi

for task in $(seq 0 9); do
  oracle="$runtime/oracles/libero_10_task${task}_stride1"
  features="$runtime/latent_predictor/libero_10_task${task}/features"
  instruction=${tasks[$task]}

  if grep -q '"status": "complete"' "$oracle/metadata.json" 2>/dev/null; then
    printf '%s\t%s\t%s\n' "$(date -Is)" "task${task}" "oracle_already_complete" >> "$status_file"
  else
    overwrite=()
    if test -f "$oracle/metadata.json"; then
      overwrite=(--overwrite)
    elif test -e "$oracle"; then
      echo "unrecognized oracle output exists: $oracle" >&2
      exit 1
    fi
    printf '%s\t%s\t%s\n' "$(date -Is)" "task${task}" "oracle_started" >> "$status_file"
    if ! docker compose -f "$compose" run --rm cache-builder \
      /persistent/envs/vla-jepa/bin/python -m examples.LIBERO.build_embodied_oracle \
      --dataset "$dataset" \
      --output "/persistent/oracles/libero_10_task${task}_stride1" \
      --instruction "$instruction" \
      --host 127.0.0.1 --port "$port" --batch-size 4 \
      --image-size 224 --action-horizon 7 --anchor-stride 1 \
      --checkpoint-config "$checkpoint_config" "${overwrite[@]}" \
      > "$log_root/task${task}_oracle.log" 2>&1; then
      printf '%s\t%s\t%s\n' "$(date -Is)" "task${task}" "oracle_failed" >> "$status_file"
      exit 1
    fi
    printf '%s\t%s\t%s\n' "$(date -Is)" "task${task}" "oracle_complete" >> "$status_file"
  fi

  if grep -q '"status": "complete"' "$features/metadata.json" 2>/dev/null; then
    printf '%s\t%s\t%s\n' "$(date -Is)" "task${task}" "features_already_complete" >> "$status_file"
  else
    if test -e "$features" || test -e "${features}.building"; then
      echo "incomplete feature output exists for task${task}; refusing destructive cleanup" >&2
      exit 1
    fi
    printf '%s\t%s\t%s\n' "$(date -Is)" "task${task}" "features_started" >> "$status_file"
    if ! docker compose -f "$compose" run --rm -e NVIDIA_VISIBLE_DEVICES="$gpu" cache-builder \
      /persistent/envs/vla-jepa/bin/python -m examples.LIBERO.latent_predictor.prepare_features \
      --oracle "/persistent/oracles/libero_10_task${task}_stride1" \
      --output "/persistent/latent_predictor/libero_10_task${task}/features" \
      --device cuda:0 --batch-size 64 --grid 7 --local-files-only \
      > "$log_root/task${task}_features.log" 2>&1; then
      printf '%s\t%s\t%s\n' "$(date -Is)" "task${task}" "features_failed" >> "$status_file"
      exit 1
    fi
    printf '%s\t%s\t%s\n' "$(date -Is)" "task${task}" "features_complete" >> "$status_file"
  fi
done

printf '%s\t%s\t%s\n' "$(date -Is)" "all" "complete" >> "$status_file"
