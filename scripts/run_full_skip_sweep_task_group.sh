#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/run_full_skip_sweep_task_group.sh
    --method single|tmt_aux0 --task-suite NAME --task-id N --gpu N
    [--port N] [--workers N] [--skips CSV] [--pca-dim N]
    [--keys pca|whitened1bit]
    [--local-precision reference|asic_bf8_bf16] [--asic-scales PATH]
    [--asic-tag NAME] [--asic-output-chunk N]
    [--libero-plus-root PATH --libero-plus-python PATH]
    [--libero-plus-config PATH]
    [--libero-plus-docker-image IMAGE]
    [--libero-plus-category NAME]
    [--libero-plus-subset PATH] [--libero-plus-run-tag NAME]
    [--no-save-videos]
    [--dry-run]

Starts one policy server and evaluates every incomplete skip rate in CSV. Completed
outputs are reused. Incomplete outputs created by an earlier attempt are archived
before retrying. --pca-dim changes only the post-hoc Slot-PCA retrieval width for
the single-stage method; its default remains 128. --keys whitened1bit swaps that
artifact for the predictor-error-whitened 1-bit key store of the same width, which
changes nothing else about the run.

The default local precision is reference and preserves existing behavior.
asic_bf8_bf16 replaces only local Theia, predictor/TMT, projection, and
dictionary scoring. It defaults to the validated LIBERO-10 scale table and PCA32;
an explicit --asic-scales path may select another compatible frozen table.

--libero-plus-root activates the zero-shot protocol: the ordinary LIBERO
checkpoint, task-local model, and dictionary are unchanged, while every selected
LIBERO-Plus variant is evaluated once. The evaluator runs with the supplied
LIBERO-Plus virtual-environment Python, or inside --libero-plus-docker-image.
Its default skips are 0.0,0.6,0.8.
EOF
}

METHOD=""
TASK_SUITE=""
TASK_ID=""
GPU_ID=""
PORT=""
WORKERS=8
SKIPS_CSV="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0"
SKIPS_SET=0
PCA_DIM=128
PCA_DIM_SET=0
KEYS_VARIANT=pca
LOCAL_PRECISION=reference
ASIC_SCALES=""
ASIC_TAG="bf8_bf16"
ASIC_OUTPUT_CHUNK=32
ASIC_OUTPUT_CHUNK_SET=0
LIBERO_PLUS_ROOT=""
LIBERO_PLUS_PYTHON=""
LIBERO_PLUS_CONFIG=""
LIBERO_PLUS_DOCKER_IMAGE=""
LIBERO_PLUS_CATEGORY=""
LIBERO_PLUS_SUBSET=""
LIBERO_PLUS_RUN_TAG=""
SAVE_VIDEOS=1
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --method) METHOD="${2:?missing value for --method}"; shift 2 ;;
    --task-suite) TASK_SUITE="${2:?missing value for --task-suite}"; shift 2 ;;
    --task-id) TASK_ID="${2:?missing value for --task-id}"; shift 2 ;;
    --gpu) GPU_ID="${2:?missing value for --gpu}"; shift 2 ;;
    --port) PORT="${2:?missing value for --port}"; shift 2 ;;
    --workers) WORKERS="${2:?missing value for --workers}"; shift 2 ;;
    --skips) SKIPS_CSV="${2:?missing value for --skips}"; SKIPS_SET=1; shift 2 ;;
    --pca-dim) PCA_DIM="${2:?missing value for --pca-dim}"; PCA_DIM_SET=1; shift 2 ;;
    --keys) KEYS_VARIANT="${2:?missing value for --keys}"; shift 2 ;;
    --local-precision) LOCAL_PRECISION="${2:?missing value for --local-precision}"; shift 2 ;;
    --asic-scales) ASIC_SCALES="${2:?missing value for --asic-scales}"; shift 2 ;;
    --asic-tag) ASIC_TAG="${2:?missing value for --asic-tag}"; shift 2 ;;
    --asic-output-chunk)
      ASIC_OUTPUT_CHUNK="${2:?missing value for --asic-output-chunk}"
      ASIC_OUTPUT_CHUNK_SET=1
      shift 2
      ;;
    --libero-plus-root) LIBERO_PLUS_ROOT="${2:?missing value for --libero-plus-root}"; shift 2 ;;
    --libero-plus-python) LIBERO_PLUS_PYTHON="${2:?missing value for --libero-plus-python}"; shift 2 ;;
    --libero-plus-config) LIBERO_PLUS_CONFIG="${2:?missing value for --libero-plus-config}"; shift 2 ;;
    --libero-plus-docker-image)
      LIBERO_PLUS_DOCKER_IMAGE="${2:?missing value for --libero-plus-docker-image}"
      shift 2
      ;;
    --libero-plus-category) LIBERO_PLUS_CATEGORY="${2:?missing value for --libero-plus-category}"; shift 2 ;;
    --libero-plus-subset) LIBERO_PLUS_SUBSET="${2:?missing value for --libero-plus-subset}"; shift 2 ;;
    --libero-plus-run-tag) LIBERO_PLUS_RUN_TAG="${2:?missing value for --libero-plus-run-tag}"; shift 2 ;;
    --no-save-videos) SAVE_VIDEOS=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

PLUS_MODE=0
if [[ -n "$LIBERO_PLUS_ROOT" || -n "$LIBERO_PLUS_PYTHON" ||
      -n "$LIBERO_PLUS_CONFIG" ||
      -n "$LIBERO_PLUS_DOCKER_IMAGE" ||
      -n "$LIBERO_PLUS_CATEGORY" ||
      -n "$LIBERO_PLUS_SUBSET" ||
      -n "$LIBERO_PLUS_RUN_TAG" ]]; then
  PLUS_MODE=1
  if [[ -z "$LIBERO_PLUS_ROOT" || -z "$LIBERO_PLUS_CONFIG" ]]; then
    echo "LIBERO-Plus mode requires --libero-plus-root and --libero-plus-config" >&2
    exit 2
  fi
  if [[ -n "$LIBERO_PLUS_PYTHON" && -n "$LIBERO_PLUS_DOCKER_IMAGE" ]] ||
     [[ -z "$LIBERO_PLUS_PYTHON" && -z "$LIBERO_PLUS_DOCKER_IMAGE" ]]; then
    echo "LIBERO-Plus mode requires exactly one of --libero-plus-python or --libero-plus-docker-image" >&2
    exit 2
  fi
  if [[ "$SKIPS_SET" -eq 0 ]]; then
    SKIPS_CSV="0.0,0.6,0.8"
  fi
  if [[ -n "$LIBERO_PLUS_SUBSET" && -z "$LIBERO_PLUS_RUN_TAG" ]]; then
    echo "--libero-plus-subset requires --libero-plus-run-tag" >&2
    exit 2
  fi
fi
if [[ -n "$LIBERO_PLUS_RUN_TAG" ]] &&
   [[ ! "$LIBERO_PLUS_RUN_TAG" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
  echo "--libero-plus-run-tag contains unsupported characters" >&2
  exit 2
fi

case "$METHOD" in
  single|tmt_aux0) ;;
  *) echo "--method must be single or tmt_aux0" >&2; exit 2 ;;
esac
case "$KEYS_VARIANT" in
  pca|whitened1bit) ;;
  *) echo "--keys must be pca or whitened1bit" >&2; exit 2 ;;
esac
case "$LOCAL_PRECISION" in
  reference|asic_bf8_bf16) ;;
  *) echo "--local-precision must be reference or asic_bf8_bf16" >&2; exit 2 ;;
esac
if [[ "$PLUS_MODE" -eq 1 && "$LOCAL_PRECISION" != "reference" ]]; then
  echo "the initial LIBERO-Plus zero-shot protocol requires reference precision" >&2
  exit 2
fi
if [[ "$SAVE_VIDEOS" -eq 0 && "$METHOD" != "single" ]]; then
  echo "--no-save-videos currently requires --method single" >&2
  exit 2
fi
if [[ "$LOCAL_PRECISION" == "asic_bf8_bf16" ]]; then
  if [[ "$PCA_DIM_SET" -eq 0 && "$METHOD" == "single" ]]; then
    PCA_DIM=32
  fi
  if [[ -z "$ASIC_SCALES" ]]; then
    if [[ "$TASK_SUITE" != "libero_10" ]]; then
      echo "non-LIBERO-10 ASIC runs require an explicitly compatible --asic-scales" >&2
      exit 2
    fi
    ASIC_SCALES="/persistent/asic_precision/pca32_bf8_bf16_c32_q64_v1/scales.json"
  fi
  if [[ "$ASIC_SCALES" != /persistent/* ]]; then
    echo "--asic-scales must be a /persistent path visible in the policy container" >&2
    exit 2
  fi
  if [[ "$METHOD" == "single" && "$KEYS_VARIANT" != "pca" ]]; then
    echo "ASIC single-stage mode requires float16 PCA keys" >&2
    exit 2
  fi
  if [[ ! "$ASIC_TAG" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    echo "--asic-tag must be alphanumeric with . _ -" >&2
    exit 2
  fi
elif [[ -n "$ASIC_SCALES" ]]; then
  echo "--asic-scales is only valid with --local-precision asic_bf8_bf16" >&2
  exit 2
elif [[ "$ASIC_OUTPUT_CHUNK_SET" -eq 1 ]]; then
  echo "--asic-output-chunk is only valid with --local-precision asic_bf8_bf16" >&2
  exit 2
fi
if [[ ! "$ASIC_OUTPUT_CHUNK" =~ ^[0-9]+$ ]] ||
   (( ASIC_OUTPUT_CHUNK < 1 || ASIC_OUTPUT_CHUNK > 65536 )); then
  echo "--asic-output-chunk must be an integer in [1, 65536]" >&2
  exit 2
fi
if [[ ! "$PCA_DIM" =~ ^[0-9]+$ ]] || (( PCA_DIM < 1 || PCA_DIM > 2048 )); then
  echo "--pca-dim must be an integer in [1, 2048]" >&2
  exit 2
fi
if [[ "$METHOD" != "single" && "$PCA_DIM" -ne 128 ]]; then
  echo "--pca-dim applies only to --method single" >&2
  exit 2
fi
if [[ "$METHOD" != "single" && "$KEYS_VARIANT" != "pca" ]]; then
  echo "--keys applies only to --method single" >&2
  exit 2
fi
case "$TASK_SUITE" in
  libero_spatial) MAX_STEPS=250 ;;
  libero_object) MAX_STEPS=280 ;;
  libero_goal) MAX_STEPS=300 ;;
  libero_10) MAX_STEPS=520 ;;
  *) echo "unsupported --task-suite: $TASK_SUITE" >&2; exit 2 ;;
esac
if [[ ! "$TASK_ID" =~ ^[0-9]+$ ]] || (( TASK_ID < 0 || TASK_ID > 9 )); then
  echo "--task-id must be in [0, 9]" >&2
  exit 2
fi
if [[ ! "$GPU_ID" =~ ^[0-9]+$ ]]; then
  echo "--gpu must be a non-negative integer" >&2
  exit 2
fi
if [[ ! "$WORKERS" =~ ^[0-9]+$ ]] || (( WORKERS < 1 || WORKERS > 8 )); then
  echo "--workers must be in [1, 8]" >&2
  exit 2
fi
if [[ -z "$PORT" ]]; then
  PORT=$((10720 + GPU_ID))
fi
if [[ ! "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1024 || PORT > 65535 )); then
  echo "--port must be in [1024, 65535]" >&2
  exit 2
fi

IFS=',' read -r -a REQUESTED_SKIPS <<< "$SKIPS_CSV"
for skip in "${REQUESTED_SKIPS[@]}"; do
  if [[ ! "$skip" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]]; then
    echo "invalid skip rate in --skips: $skip" >&2
    exit 2
  fi
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export VLA_JEPA_ROOT="$REPO_ROOT"
POLICY_COMPOSE="${REPO_ROOT}/docker/compose.yaml"
EVAL_COMPOSE="${REPO_ROOT}/docker/compose.libero.yaml"
PYTHON_BIN="/persistent/envs/vla-jepa/bin/python"
RUNTIME_HOST="/home/cao/vla-jepa-runtime"
RESULT_HOST="/home/cao/vla-jepa-libero-runtime"
VLA_CHECKPOINT="/persistent/models/VLA-JEPA-release/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt"
TASK_NAME="${TASK_SUITE}_task${TASK_ID}"
SUITE_TAG="${TASK_SUITE#libero_}"
TASK_PADDED="$(printf '%02d' "$TASK_ID")"
EXPECTED_TRIALS=50
LIBERO_PLUS_MANIFEST=""
LIBERO_PLUS_CATEGORY_ARGS=()
LIBERO_PLUS_SUBSET_ARGS=()
LIBERO_PLUS_SUBSET_SHA256=""

run_libero_plus_python() {
  if [[ -n "$LIBERO_PLUS_PYTHON" ]]; then
    env \
      HOME="${RESULT_HOST}/home" \
      XDG_CACHE_HOME="${RESULT_HOST}/cache" \
      MPLCONFIGDIR="${RESULT_HOST}/cache/matplotlib" \
      TMPDIR="${RESULT_HOST}/tmp" \
      LIBERO_CONFIG_PATH="$LIBERO_PLUS_CONFIG" \
      PYTHONPATH="${LIBERO_PLUS_ROOT}:${REPO_ROOT}:${PYTHONPATH:-}" \
      PYTHONDONTWRITEBYTECODE=1 \
      PYTHONNOUSERSITE=1 \
      MUJOCO_GL=egl \
      PYOPENGL_PLATFORM=egl \
      MUJOCO_EGL_DEVICE_ID="$GPU_ID" \
      FFMPEG_THREADS=1 \
      OMP_NUM_THREADS=1 \
      "$LIBERO_PLUS_PYTHON" "$@"
    return
  fi
  docker run --rm --init --network host \
    --gpus "device=${GPU_ID}" \
    --shm-size 1gb \
    -e "HOME=${RESULT_HOST}/home" \
    -e "XDG_CACHE_HOME=${RESULT_HOST}/cache" \
    -e "MPLCONFIGDIR=${RESULT_HOST}/cache/matplotlib" \
    -e "TMPDIR=${RESULT_HOST}/tmp" \
    -e "LIBERO_CONFIG_PATH=${LIBERO_PLUS_CONFIG}" \
    -e "PYTHONPATH=${LIBERO_PLUS_ROOT}:${REPO_ROOT}" \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONNOUSERSITE=1 \
    -e MUJOCO_GL=egl \
    -e PYOPENGL_PLATFORM=egl \
    -e MUJOCO_EGL_DEVICE_ID=0 \
    -e FFMPEG_THREADS=1 \
    -e OMP_NUM_THREADS=1 \
    -v "${REPO_ROOT}:${REPO_ROOT}:ro" \
    -v "${RESULT_HOST}:${RESULT_HOST}" \
    -v "${LIBERO_PLUS_ROOT}:${LIBERO_PLUS_ROOT}:ro" \
    -v "${LIBERO_PLUS_CONFIG}:${LIBERO_PLUS_CONFIG}:ro" \
    -w "$REPO_ROOT" \
    "$LIBERO_PLUS_DOCKER_IMAGE" python3 "$@"
}

if [[ "$PLUS_MODE" -eq 1 ]]; then
  LIBERO_PLUS_ROOT="$(cd "$LIBERO_PLUS_ROOT" && pwd)"
  LIBERO_PLUS_CONFIG="$(cd "$LIBERO_PLUS_CONFIG" && pwd)"
  [[ -s "${LIBERO_PLUS_CONFIG}/config.yaml" ]] ||
    { echo "missing LIBERO-Plus config: ${LIBERO_PLUS_CONFIG}/config.yaml" >&2; exit 1; }
  if [[ -n "$LIBERO_PLUS_PYTHON" ]]; then
    if [[ ! -x "$LIBERO_PLUS_PYTHON" ]]; then
      echo "LIBERO-Plus Python is not executable: $LIBERO_PLUS_PYTHON" >&2
      exit 1
    fi
    LIBERO_PLUS_PYTHON="$("$LIBERO_PLUS_PYTHON" -c 'import sys; print(sys.executable)')"
  elif ! docker image inspect "$LIBERO_PLUS_DOCKER_IMAGE" >/dev/null 2>&1; then
    echo "missing LIBERO-Plus evaluator image: $LIBERO_PLUS_DOCKER_IMAGE" >&2
    exit 1
  fi
  LIBERO_PLUS_MANIFEST="${LIBERO_PLUS_ROOT}/libero/libero/benchmark/task_classification.json"
  [[ -s "$LIBERO_PLUS_MANIFEST" ]] ||
    { echo "missing LIBERO-Plus manifest: $LIBERO_PLUS_MANIFEST" >&2; exit 1; }
  if [[ -n "$LIBERO_PLUS_SUBSET" ]]; then
    LIBERO_PLUS_SUBSET="$(cd "$(dirname "$LIBERO_PLUS_SUBSET")" && pwd)/$(basename "$LIBERO_PLUS_SUBSET")"
    [[ -s "$LIBERO_PLUS_SUBSET" ]] ||
      { echo "missing LIBERO-Plus subset: $LIBERO_PLUS_SUBSET" >&2; exit 1; }
    LIBERO_PLUS_SUBSET_SHA256="$(sha256sum "$LIBERO_PLUS_SUBSET" | awk '{print $1}')"
    LIBERO_PLUS_SUBSET_ARGS=(
      --libero-plus-subset "$LIBERO_PLUS_SUBSET"
    )
  fi
  count_args=(
    -m examples.LIBERO.libero_plus_manifest
    --manifest "$LIBERO_PLUS_MANIFEST"
    --suite "$TASK_SUITE"
    --task-id "$TASK_ID"
  )
  if [[ -n "$LIBERO_PLUS_CATEGORY" && "$LIBERO_PLUS_CATEGORY" != "all" ]]; then
    count_args+=(--category "$LIBERO_PLUS_CATEGORY")
    LIBERO_PLUS_CATEGORY_ARGS=(
      --libero-plus-category "$LIBERO_PLUS_CATEGORY"
    )
  fi
  if [[ -n "$LIBERO_PLUS_SUBSET" ]]; then
    count_args+=(--subset "$LIBERO_PLUS_SUBSET")
  fi
  EXPECTED_TRIALS="$(
    cd "$REPO_ROOT"
    run_libero_plus_python "${count_args[@]}"
  )"
  if [[ ! "$EXPECTED_TRIALS" =~ ^[0-9]+$ ]] || (( EXPECTED_TRIALS < 1 )); then
    echo "invalid LIBERO-Plus target count: $EXPECTED_TRIALS" >&2
    exit 1
  fi
fi

if [[ "$METHOD" == "single" ]]; then
  METHOD_TAG="single"
  if [[ "$PCA_DIM" -ne 128 ]]; then
    METHOD_TAG="single-pca${PCA_DIM}"
  fi
  BACKEND="single_stage"
  RESULT_METHOD="single_stage_skip"
  KEY_TAG="pca${PCA_DIM}"
  KEY_DIRECTORY="pca${PCA_DIM}_seed7"
  if [[ "$KEYS_VARIANT" == "whitened1bit" ]]; then
    METHOD_TAG="single-w${PCA_DIM}1bit"
    KEY_TAG="w${PCA_DIM}1bit"
    KEY_DIRECTORY="w${PCA_DIM}_1bit_seed7"
  fi
  RUN_NAME="d256_l4_cosine_only_balanced_rollout1_maxupd1.5_seed7_vla_dit_${KEY_TAG}"
  PREDICTOR="/persistent/observation_centric_predictor/${TASK_SUITE}_multitask/runs/d256_l4_cosine_only_balanced_rollout1_maxupd1.5_seed7/checkpoints/best.pt"
  ORACLE="/persistent/oracles/${TASK_NAME}_stride1"
  PCA="/persistent/anchored_predictor/${TASK_NAME}/compression/${KEY_DIRECTORY}"
else
  METHOD_TAG="tmt"
  BACKEND="tmt"
  RESULT_METHOD="tmt_skip"
  MODEL_RUN_NAME="d192_l3_seed7_suite_aux0"
  RUN_NAME="$MODEL_RUN_NAME"
  TMT_RUN="/persistent/tmt_retriever/${TASK_SUITE}_suite/runs/${MODEL_RUN_NAME}"
  TMT_CHECKPOINT="${TMT_RUN}/model_best.pt"
  TMT_DICTIONARY="${TMT_RUN}/dictionary_task${TASK_PADDED}.npz"
fi
if [[ "$LOCAL_PRECISION" == "asic_bf8_bf16" ]]; then
  METHOD_TAG="${METHOD_TAG}-asic"
  # The tag names the frozen numerical contract, so a run with different
  # operand formats never lands in a directory holding another contract's
  # results.  The default reproduces the original E5M2/E5M2 layout.
  RUN_NAME="${RUN_NAME}_asic_${ASIC_TAG}"
fi
if [[ "$METHOD" == "single" ]]; then
  VIDEO_LEGEND='"videos": "always_saved; blue border=exact, orange border=local"'
else
  VIDEO_LEGEND='"videos": "always_saved; blue border=full VLA-JEPA, orange border=TMT"'
fi
PLUS_CATEGORY_TAG="all_categories"
if [[ -n "$LIBERO_PLUS_CATEGORY" && "$LIBERO_PLUS_CATEGORY" != "all" ]]; then
  PLUS_CATEGORY_TAG="$(tr '[:upper:] ' '[:lower:]_' <<< "$LIBERO_PLUS_CATEGORY")"
fi

SERVER_NAME="cao-sweep-${METHOD_TAG}-${SUITE_TAG}-t${TASK_ID}-g${GPU_ID}"
ACTIVE_SERVER=""

output_host() {
  local skip="$1"
  if [[ "$PLUS_MODE" -eq 1 ]]; then
    if [[ -n "$LIBERO_PLUS_RUN_TAG" ]]; then
      printf '%s/results/libero_plus_zero_shot/%s/%s/%s/%s/%s/skip%s' \
        "$RESULT_HOST" "$LIBERO_PLUS_RUN_TAG" "$RESULT_METHOD" "$TASK_NAME" \
        "$RUN_NAME" "$PLUS_CATEGORY_TAG" "$skip"
    else
      printf '%s/results/libero_plus_zero_shot/%s/%s/%s/%s/skip%s' \
        "$RESULT_HOST" "$RESULT_METHOD" "$TASK_NAME" "$RUN_NAME" \
        "$PLUS_CATEGORY_TAG" "$skip"
    fi
    return
  fi
  printf '%s/results/%s/%s/%s/skip%s' \
    "$RESULT_HOST" "$RESULT_METHOD" "$TASK_NAME" "$RUN_NAME" "$skip"
}

output_container() {
  local skip="$1"
  printf '/persistent/results/%s/%s/%s/skip%s' \
    "$RESULT_METHOD" "$TASK_NAME" "$RUN_NAME" "$skip"
}

complete_output() {
  local directory="$1" skip="$2" video_count
  [[ -s "$directory/summary.json" && -s "$directory/episodes.jsonl" ]] || return 1
  [[ "$(wc -l < "$directory/episodes.jsonl")" -eq "$EXPECTED_TRIALS" ]] || return 1
  [[ -s "$directory/retrievals.jsonl" && -d "$directory/videos" ]] || return 1
  video_count="$(find "$directory/videos" -maxdepth 1 -type f -name '*.mp4' | wc -l)"
  if [[ "$SAVE_VIDEOS" -eq 1 ]]; then
    [[ "$video_count" -eq "$EXPECTED_TRIALS" ]] || return 1
    # The two evaluators word this field differently; check the one the
    # selected method actually writes rather than only the single-stage text.
    grep -Fq "$VIDEO_LEGEND" "$directory/summary.json" || return 1
  else
    [[ "$video_count" -eq 0 ]] || return 1
    grep -Fq '"videos": "disabled"' "$directory/summary.json" || return 1
  fi
  [[ ! -e "$directory/FAILED.json" ]] || return 1
  grep -Eq "\"task_suite\"[[:space:]]*:[[:space:]]*\"${TASK_SUITE}\"" \
    "$directory/summary.json" || return 1
  grep -Eq "\"task_id\"[[:space:]]*:[[:space:]]*${TASK_ID}" \
    "$directory/summary.json" || return 1
  grep -Eq "\"trials\"[[:space:]]*:[[:space:]]*${EXPECTED_TRIALS}" \
    "$directory/summary.json" || return 1
  grep -Eq "\"max_steps\"[[:space:]]*:[[:space:]]*${MAX_STEPS}" \
    "$directory/summary.json" || return 1
  grep -Eq "\"requested_skip_rate\"[[:space:]]*:[[:space:]]*${skip}" \
    "$directory/summary.json" || return 1
  grep -Eq '"exact_backend"[[:space:]]*:[[:space:]]*"vla_jepa_full_action_head"' \
    "$directory/summary.json" || return 1
  grep -Eq '"exact_flow_matching_dit"[[:space:]]*:[[:space:]]*"called"' \
    "$directory/summary.json" || return 1
  grep -Eq '"exact_state_conditioning"[[:space:]]*:[[:space:]]*true' \
    "$directory/summary.json" || return 1
  if [[ "$PLUS_MODE" -eq 1 ]]; then
    grep -Eq '"protocol"[[:space:]]*:[[:space:]]*"zero_shot_standard_libero_training_only"' \
      "$directory/summary.json" || return 1
    grep -Fq "\"manifest\": \"${LIBERO_PLUS_MANIFEST}\"" \
      "$directory/summary.json" || return 1
    grep -Eq "\"selection_count\"[[:space:]]*:[[:space:]]*${EXPECTED_TRIALS}" \
      "$directory/summary.json" || return 1
    if [[ -n "$LIBERO_PLUS_SUBSET" ]]; then
      grep -Fq "\"path\": \"${LIBERO_PLUS_SUBSET}\"" \
        "$directory/summary.json" || return 1
      grep -Fq "\"sha256\": \"${LIBERO_PLUS_SUBSET_SHA256}\"" \
        "$directory/summary.json" || return 1
    fi
  fi
  if [[ "$METHOD" == "single" ]]; then
    grep -Eq '"anchor_stride"[[:space:]]*:[[:space:]]*1' \
      "$directory/summary.json" || return 1
    grep -Eq '"retrieval_key_space"[[:space:]]*:[[:space:]]*"fixed_slot_pca"' \
      "$directory/summary.json" || return 1
    grep -Eq '"posthoc_retrieval_projection"[[:space:]]*:[[:space:]]*true' \
      "$directory/summary.json" || return 1
    grep -Fq "\"compressed_keys\": \"${PCA}\"" \
      "$directory/summary.json" || return 1
    grep -A3 '"retrieval_latent_shape"' "$directory/summary.json" |
      tr -d '[:space:]' |
      grep -Fq "\"retrieval_latent_shape\":[32,${PCA_DIM}]" || return 1
    grep -Eq "\"local_task_id\"[[:space:]]*:[[:space:]]*${TASK_ID}" \
      "$directory/summary.json" || return 1
    if [[ "$KEYS_VARIANT" == "whitened1bit" ]]; then
      grep -Eq '"retrieval_quantization"[[:space:]]*:[[:space:]]*"rabitq_1bit"' \
        "$directory/summary.json" || return 1
      grep -Eq '"retrieval_nuisance_whitening"[[:space:]]*:[[:space:]]*\{' \
        "$directory/summary.json" || return 1
    fi
  else
    grep -Eq '"policy_type"[[:space:]]*:[[:space:]]*"tmt_skip_vla_action_head"' \
      "$directory/summary.json" || return 1
    grep -Fq "${TMT_CHECKPOINT}" "$directory/summary.json" || return 1
    grep -Fq "${TMT_DICTIONARY}" "$directory/summary.json" || return 1
  fi
  if [[ "$LOCAL_PRECISION" == "asic_bf8_bf16" ]]; then
    grep -Eq '"local_precision"[[:space:]]*:[[:space:]]*"asic_bf8_bf16"' \
      "$directory/summary.json" || return 1
    grep -Fq "\"scale_table\": \"${ASIC_SCALES}\"" \
      "$directory/summary.json" || return 1
    if grep -Eq '"simulator_output_chunk"[[:space:]]*:' \
      "$directory/summary.json"; then
      grep -Eq "\"simulator_output_chunk\"[[:space:]]*:[[:space:]]*${ASIC_OUTPUT_CHUNK}" \
        "$directory/summary.json" || return 1
    elif [[ "$ASIC_OUTPUT_CHUNK" -ne 32 ]]; then
      # Results predating this metadata field used the server default of 32.
      return 1
    fi
  fi
  return 0
}

worker_errors() {
  local directory="$1"
  rg -i 'traceback|runtimeerror|policy inference failed|connection refused' \
    "$directory"/worker_*.log >/dev/null 2>&1
}

archive_incomplete() {
  local directory="$1"
  [[ -e "$directory" ]] || return 0
  local archived="${directory}.incomplete.$(date +%Y%m%d_%H%M%S)"
  mv "$directory" "$archived"
  echo "[archive] $directory -> $archived"
}

stop_server() {
  if [[ -z "$ACTIVE_SERVER" ]]; then
    return
  fi
  if [[ "$(docker inspect -f '{{.State.Running}}' "$ACTIVE_SERVER" 2>/dev/null || true)" == true ]]; then
    docker stop "$ACTIVE_SERVER" >/dev/null || true
  fi
  docker rm "$ACTIVE_SERVER" >/dev/null 2>&1 || true
  ACTIVE_SERVER=""
}
trap stop_server EXIT INT TERM

required=(
  "${RUNTIME_HOST}${VLA_CHECKPOINT#/persistent}"
)
if [[ "$METHOD" == "single" ]]; then
  required+=(
    "${RUNTIME_HOST}${PREDICTOR#/persistent}"
    "${RUNTIME_HOST}${ORACLE#/persistent}/metadata.json"
    "${RUNTIME_HOST}${PCA#/persistent}/metadata.json"
    "${RUNTIME_HOST}${PCA#/persistent}/pca.npz"
  )
  if [[ "$KEYS_VARIANT" == "whitened1bit" ]]; then
    required+=("${RUNTIME_HOST}${PCA#/persistent}/codes.npz")
  else
    required+=("${RUNTIME_HOST}${PCA#/persistent}/keys.npy")
  fi
else
  required+=(
    "${RUNTIME_HOST}${TMT_CHECKPOINT#/persistent}"
    "${RUNTIME_HOST}${TMT_DICTIONARY#/persistent}"
    "${RUNTIME_HOST}/tmt_retriever/${TASK_SUITE}_suite/runs/${MODEL_RUN_NAME}/dataset_summary.json"
  )
fi
if [[ "$LOCAL_PRECISION" == "asic_bf8_bf16" ]]; then
  required+=("${RUNTIME_HOST}${ASIC_SCALES#/persistent}")
fi
for input in "${required[@]}"; do
  [[ -s "$input" ]] || { echo "missing required input: $input" >&2; exit 1; }
done
if [[ "$LOCAL_PRECISION" == "asic_bf8_bf16" ]]; then
  scale_host="${RUNTIME_HOST}${ASIC_SCALES#/persistent}"
  grep -Eq '"format"[[:space:]]*:[[:space:]]*"OCP_(E5M2|E4M3)"' "$scale_host" ||
    { echo "ASIC scale table has an unsupported activation format: $scale_host" >&2; exit 1; }
  grep -Eq '"rounding"[[:space:]]*:[[:space:]]*"round_to_nearest_even"' "$scale_host" ||
    { echo "ASIC scale table is not round-to-nearest-even: $scale_host" >&2; exit 1; }
  if grep -Eq '"schema_version"[[:space:]]*:[[:space:]]*2' "$scale_host"; then
    grep -Eq '"weight_format"[[:space:]]*:[[:space:]]*"(e5m2|e4m3|int[45678]_per_(tensor|channel))"'       "$scale_host" ||
      { echo "ASIC scale table has an unsupported weight format: $scale_host" >&2; exit 1; }
    if [[ "$ASIC_TAG" == "bf8_bf16" ]]; then
      echo "a schema-2 scale table needs an explicit --asic-tag naming its contract" >&2
      exit 1
    fi
  fi
  if [[ "$METHOD" == "single" ]]; then
    grep -Fq "\"pca${PCA_DIM}.task${TASK_ID}.project.left\"" "$scale_host" ||
      { echo "ASIC scale table has no PCA${PCA_DIM} task${TASK_ID} scale" >&2; exit 1; }
  else
    grep -Fq '"tmt.output_proj.activation"' "$scale_host" ||
      { echo "ASIC scale table has no TMT scales" >&2; exit 1; }
  fi
fi
if [[ "$METHOD" == "tmt_aux0" ]]; then
  grep -Eq '"stride"[[:space:]]*:[[:space:]]*1' \
    "${RUNTIME_HOST}/tmt_retriever/${TASK_SUITE}_suite/runs/${MODEL_RUN_NAME}/dataset_summary.json" ||
    { echo "TMT dataset is not stride=1" >&2; exit 1; }
fi
if [[ "$PLUS_MODE" -eq 1 ]]; then
  (
    cd "$REPO_ROOT"
    run_libero_plus_python \
      examples/LIBERO/verify_libero_plus_setup.py \
      --manifest "$LIBERO_PLUS_MANIFEST" >/dev/null
  ) ||
    { echo "LIBERO-Plus virtual environment preflight failed" >&2; exit 1; }
fi

MISSING_SKIPS=()
for skip in "${REQUESTED_SKIPS[@]}"; do
  host_output="$(output_host "$skip")"
  if complete_output "$host_output" "$skip"; then
    echo "[reuse] ${METHOD} ${TASK_SUITE} task${TASK_ID} skip${skip}"
  else
    MISSING_SKIPS+=("$skip")
  fi
done
echo "method=${METHOD} suite=${TASK_SUITE} task=${TASK_ID} gpu=${GPU_ID} port=${PORT} pca_dim=${PCA_DIM} keys=${KEYS_VARIANT} local_precision=${LOCAL_PRECISION} asic_output_chunk=${ASIC_OUTPUT_CHUNK} save_videos=${SAVE_VIDEOS} libero_plus=${PLUS_MODE} category=${LIBERO_PLUS_CATEGORY:-all} subset=${LIBERO_PLUS_SUBSET:-none} run_tag=${LIBERO_PLUS_RUN_TAG:-none} trials=${EXPECTED_TRIALS}"
echo "missing_skips=${MISSING_SKIPS[*]:-none}"
if [[ "${#MISSING_SKIPS[@]}" -eq 0 || "$DRY_RUN" -eq 1 ]]; then
  exit 0
fi

if docker ps -a --format '{{.Names}}' | grep -Fxq "$SERVER_NAME"; then
  echo "refusing existing server container: $SERVER_NAME" >&2
  exit 1
fi
if timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then
  echo "refusing occupied port: $PORT" >&2
  exit 1
fi

ACTIVE_SERVER="$SERVER_NAME"
PRECISION_ARGS=(--local-precision "$LOCAL_PRECISION")
if [[ "$LOCAL_PRECISION" == "asic_bf8_bf16" ]]; then
  PRECISION_ARGS+=(
    --asic-scales "$ASIC_SCALES"
    --asic-output-chunk "$ASIC_OUTPUT_CHUNK"
  )
fi
if [[ "$METHOD" == "single" ]]; then
  VLA_GPU="$GPU_ID" docker compose -f "$POLICY_COMPOSE" run -d \
    --name "$SERVER_NAME" -e "NVIDIA_VISIBLE_DEVICES=${GPU_ID}" \
    vla-jepa "$PYTHON_BIN" \
    -m deployment.model_server.server_single_stage_predictor \
    --ckpt_path "$VLA_CHECKPOINT" \
    --dictionary "$ORACLE" \
    --predictor-checkpoint "$PREDICTOR" \
    --retrieval-compressed-keys "$PCA" \
    --exact-backend vla_action_head \
    --unnorm-key franka \
    --task-id "$TASK_ID" \
    "${PRECISION_ARGS[@]}" \
    --theia-local-files-only \
    --port "$PORT" --cuda 0 --use_bf16
else
  VLA_GPU="$GPU_ID" docker compose -f "$POLICY_COMPOSE" run -d \
    --name "$SERVER_NAME" -e "NVIDIA_VISIBLE_DEVICES=${GPU_ID}" \
    vla-jepa "$PYTHON_BIN" \
    -m deployment.model_server.server_tmt_retriever \
    --ckpt_path "$VLA_CHECKPOINT" \
    --tmt-checkpoint "$TMT_CHECKPOINT" \
    --dictionary "$TMT_DICTIONARY" \
    "${PRECISION_ARGS[@]}" \
    --unnorm-key franka --use_bf16 --theia-local-files-only \
    --cuda 0 --port "$PORT"
fi

ready=0
for _ in $(seq 1 240); do
  if [[ "$(docker inspect -f '{{.State.Running}}' "$SERVER_NAME" 2>/dev/null || true)" != true ]]; then
    docker logs "$SERVER_NAME" >&2 || true
    echo "policy server exited during startup: $SERVER_NAME" >&2
    exit 1
  fi
  if timeout 1 bash -c "</dev/tcp/127.0.0.1/${PORT}" 2>/dev/null; then
    ready=1
    break
  fi
  sleep 1
done
if [[ "$ready" -ne 1 ]]; then
  docker logs "$SERVER_NAME" >&2 || true
  echo "policy server did not open port ${PORT}" >&2
  exit 1
fi

metadata_ready=0
for _ in $(seq 1 30); do
  precision_ready=1
  if [[ "$LOCAL_PRECISION" == "asic_bf8_bf16" ]] &&
     ! docker logs "$SERVER_NAME" 2>&1 | grep -Fq "$ASIC_SCALES"; then
    precision_ready=0
  fi
  if [[ "$METHOD" == "single" ]]; then
    if docker logs "$SERVER_NAME" 2>&1 | grep -Fq "$PREDICTOR" &&
       docker logs "$SERVER_NAME" 2>&1 | grep -Fq "$PCA" &&
       [[ "$precision_ready" -eq 1 ]]; then
      metadata_ready=1
      break
    fi
  else
    if docker logs "$SERVER_NAME" 2>&1 | grep -Fq "$TMT_CHECKPOINT" &&
       docker logs "$SERVER_NAME" 2>&1 | grep -Fq "$TMT_DICTIONARY" &&
       [[ "$precision_ready" -eq 1 ]]; then
      metadata_ready=1
      break
    fi
  fi
  sleep 1
done
if [[ "$metadata_ready" -ne 1 ]]; then
  docker logs "$SERVER_NAME" >&2 || true
  echo "server metadata does not match the requested checkpoint and task data" >&2
  exit 1
fi

for skip in "${MISSING_SKIPS[@]}"; do
  host_output="$(output_host "$skip")"
  container_output="$(output_container "$skip")"
  skip_tag="${skip/./}"
  eval_name="cao-sweep-${METHOD_TAG}-${SUITE_TAG}-t${TASK_ID}-s${skip_tag}-eval"
  success=0
  for attempt in 1 2; do
    archive_incomplete "$host_output"
    if docker ps -a --format '{{.Names}}' | grep -Fxq "$eval_name"; then
      docker rm -f "$eval_name" >/dev/null 2>&1 || true
    fi
    echo "[eval] method=${METHOD} suite=${TASK_SUITE} task=${TASK_ID} skip=${skip} attempt=${attempt}"
    eval_args=(
      examples/LIBERO/eval_single_stage_closed_loop_parallel.py
      --backend "$BACKEND"
      --host 127.0.0.1 --port "$PORT"
      --task-suite "$TASK_SUITE" --task-id "$TASK_ID"
      --start-trial 0 --trials "$EXPECTED_TRIALS" --workers "$WORKERS"
      --expected-local-precision "$LOCAL_PRECISION"
      --skip-rate "$skip" --seed 7 --num-steps-wait 10 --max-steps "$MAX_STEPS"
    )
    if [[ "$SAVE_VIDEOS" -eq 0 ]]; then
      eval_args+=(--no-save-videos)
    fi
    if [[ "$PLUS_MODE" -eq 1 ]]; then
      eval_args+=(
        --output "$host_output"
        --libero-plus-manifest "$LIBERO_PLUS_MANIFEST"
        "${LIBERO_PLUS_CATEGORY_ARGS[@]}"
        "${LIBERO_PLUS_SUBSET_ARGS[@]}"
      )
      eval_status=0
      (
        cd "$REPO_ROOT"
        run_libero_plus_python "${eval_args[@]}"
      ) || eval_status=$?
    else
      eval_args+=(--output "$container_output")
      eval_status=0
      docker compose -f "$EVAL_COMPOSE" run --rm -T --name "$eval_name" \
        libero-eval python3 "${eval_args[@]}" || eval_status=$?
    fi
    if [[ "$eval_status" -eq 0 ]]; then
      mkdir -p "$host_output"
      docker logs "$SERVER_NAME" > "$host_output/server.log" 2>&1 || true
      if complete_output "$host_output" "$skip" && ! worker_errors "$host_output"; then
        success=1
        break
      fi
    fi
    echo "[retry] incomplete or failed ${METHOD} ${TASK_SUITE} task${TASK_ID} skip${skip}" >&2
  done
  if [[ "$success" -ne 1 ]]; then
    echo "evaluation failed after two attempts: ${METHOD} ${TASK_SUITE} task${TASK_ID} skip${skip}" >&2
    exit 1
  fi
  echo "[complete] ${METHOD} ${TASK_SUITE} task${TASK_ID} skip${skip}"
done

stop_server
echo "task group complete: ${METHOD} ${TASK_SUITE} task${TASK_ID}"
