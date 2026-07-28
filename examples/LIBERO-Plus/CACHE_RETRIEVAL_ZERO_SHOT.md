# LIBERO-Plus cache retrieval: zero-shot protocol

This is the first LIBERO-Plus evaluation route. It deliberately does **not**
use the LIBERO-Plus generalized training trajectories.

## Fixed training artifacts

Each perturbation variant is routed to its canonical ordinary-LIBERO suite and
task. The following remain unchanged:

- released `VLA-JEPA-LIBERO.pt`;
- suite-wide TMT `d192_l3_seed7_suite_aux0` checkpoint and task dictionary; or
- suite-wide Single-stage
  `d256_l4_cosine_only_balanced_rollout1_maxupd1.5_seed7` checkpoint, task
  stride-1 oracle, and PCA128 keys;
- reference numerical precision.

This matches the VLA-JEPA zero-shot claim: training uses ordinary LIBERO data,
and only the evaluation environment is changed to LIBERO-Plus.

## Evaluation contract

- Four suites and 40 canonical tasks.
- All 10,030 official perturbation variants.
- One episode per variant, using initial-state index 0 as in the official
  VLA-JEPA LIBERO-Plus evaluator.
- Seed 7, 10 settling steps, suite-specific standard step limits, horizon 7.
- Exact baseline at skip 0.0, then fixed schedules at skip 0.6 and 0.8.
- Eight workers by default.
- Report micro success, macro success over the seven categories, suite/category/
  difficulty breakdowns, effective skip rate, and paired deltas from skip 0.0.

`task_classification.json` uses one-based IDs even though Python benchmark
indices are zero-based. The manifest loader validates the full mapping and uses
`variant_index = official_id - 1`; it never treats the manifest ID as a Python
list index.

The actual variant instruction is sent to VLA-JEPA. A separate canonical
instruction is sent only for task-local cache routing. Consequently, language
rewrites are preserved for the exact VLA path while TMT/Single-stage cannot
silently use a dictionary belonging to another canonical task.

## Setup verification

Use the Python executable from the dedicated LIBERO-Plus virtual environment:

```bash
LIBERO_PLUS_ROOT=/path/to/LIBERO-plus
LIBERO_PLUS_PYTHON=/path/to/libero-plus-venv/bin/python
LIBERO_PLUS_CONFIG=/path/to/existing/libero-plus-config

LIBERO_CONFIG_PATH="$LIBERO_PLUS_CONFIG" \
PYTHONPATH="$LIBERO_PLUS_ROOT:$PWD" \
"$LIBERO_PLUS_PYTHON" examples/LIBERO/verify_libero_plus_setup.py \
  --manifest \
  "$LIBERO_PLUS_ROOT/libero/libero/benchmark/task_classification.json"
```

The verifier checks every official manifest row against the installed
`libero_task_map`, including the one-based/zero-based ID contract.

To keep the host Python environment untouched, the same runner can instead use
the dedicated evaluator image:

```bash
docker build \
  -f docker/Dockerfile.libero_plus \
  -t cao/vla-jepa-libero-plus-eval:py310-4976dc3 \
  .

scripts/run_full_skip_sweep_task_group.sh \
  --method single \
  --task-suite libero_spatial \
  --task-id 0 \
  --gpu 0 \
  --workers 8 \
  --libero-plus-root "$LIBERO_PLUS_ROOT" \
  --libero-plus-docker-image \
    cao/vla-jepa-libero-plus-eval:py310-4976dc3 \
  --libero-plus-config "$LIBERO_PLUS_CONFIG" \
  --libero-plus-category "Camera Viewpoints" \
  --dry-run
```

The image adds only the two official LIBERO-Plus Python dependencies to the
existing pinned LIBERO evaluator. The source tree, assets, configuration,
caches, and results remain in explicitly mounted runtime directories.

## One canonical task

The existing task-group runner starts the policy server in Docker and runs the
simulator through the supplied LIBERO-Plus virtual environment, or the
containerized evaluator above:

```bash
scripts/run_full_skip_sweep_task_group.sh \
  --method single \
  --task-suite libero_spatial \
  --task-id 0 \
  --gpu 0 \
  --workers 8 \
  --libero-plus-root "$LIBERO_PLUS_ROOT" \
  --libero-plus-python "$LIBERO_PLUS_PYTHON" \
  --libero-plus-config "$LIBERO_PLUS_CONFIG" \
  --dry-run
```

Remove `--dry-run` after validation. LIBERO-Plus mode defaults to
`--skips 0.0,0.6,0.8`. Use `--method tmt_aux0` for TMT. An optional exact
category filter is available, for example:

```bash
--libero-plus-category "Camera Viewpoints"
```

Without it, all seven categories for that canonical task are evaluated.
Ordinary LIBERO results and prior runner behavior are unchanged.
The config directory must already contain `config.yaml`; the runner never
allows LIBERO-Plus to create or prompt for configuration on the host.

## Aggregation

After all 40 canonical task groups for a method are complete:

```bash
"$LIBERO_PLUS_PYTHON" \
  examples/LIBERO/summarize_libero_plus.py \
  --root \
  /home/cao/vla-jepa-libero-runtime/results/libero_plus_zero_shot/single_stage_skip \
  --manifest \
  "$LIBERO_PLUS_ROOT/libero/libero/benchmark/task_classification.json" \
  --skip-rate 0.6 \
  --baseline-skip-rate 0.0 \
  --output /path/to/single_stage_skip0.6_summary.json
```

The aggregator rejects duplicate variants, checks completeness against the
official manifest, and computes the paired exact McNemar test.
