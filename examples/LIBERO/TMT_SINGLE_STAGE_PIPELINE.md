# LIBERO TMT and single-stage pipeline

This document covers only the two skip-policy routes used in the main LIBERO
experiments:

- observation-centric single-stage latent transition prediction followed by
  task-local Slot-PCA retrieval;
- H=7 TMT action retrieval with no latent auxiliary loss (`aux0`).

Both routes share the same exact policy. An exact block calls the released
VLA-JEPA LIBERO checkpoint with proprioception and its Flow-matching DiT action
head. A local block skips VLA-JEPA and uses one of the two routes above. The
closed-loop evaluator uses the official 50 initial states, suite-specific step
limits, seven-action blocks, seed 7, and saves one video per episode.

Large datasets, checkpoints, caches, and evaluation results are deliberately not
tracked by Git. They remain under `/home/cao/vla-jepa-runtime` and
`/home/cao/vla-jepa-libero-runtime`, mounted as `/persistent` in the relevant
containers.

## Functional layout

| Stage | Shared | Single-stage | TMT |
|---|---|---|---|
| VLA token collection | `build_embodied_oracle.py`, `embodied_oracle.py` | shared stride-1 oracle | shared stride-1 oracle |
| frozen vision features | `latent_predictor/prepare_features.py` | Theia g7 | Theia g7, then cache preparation adds g4 |
| task data preparation | manifests under `observation_centric_predictor/configs/` | `prepare_slot_pca.py` for retrieval only | `tmt_retriever/prepare_cache.py` |
| training | shared split and utility code under `latent_predictor/` | `observation_centric_predictor/train_multitask.py` | `tmt_retriever/train.py` |
| policy server | released VLA-JEPA checkpoint | `server_single_stage_predictor.py` | `server_tmt_retriever.py` |
| closed-loop evaluation | `eval_single_stage_closed_loop_parallel.py` | `--backend single_stage` | `--backend tmt` |

The task manifests are the source of truth for canonical task ids, dataset task
indices, instructions, and cache paths. Do not infer the dataset task index from
the canonical suite task id.

## Containers

Build the GPU policy image and the isolated LIBERO evaluator image:

```bash
HOST_UID="$(id -u)" HOST_GID="$(id -g)" VLA_GPU=0 \
  docker compose -f docker/compose.yaml build

HOST_UID="$(id -u)" HOST_GID="$(id -g)" \
  docker compose -f docker/compose.libero.yaml build
```

The Compose files retain `/home/cao/VLA-JEPA` as their default source mount.
Repository scripts export `VLA_JEPA_ROOT` automatically, so a script run from a
branch or worktree mounts that exact checkout instead. It can also be set
explicitly for a direct Compose command.

## 1. Collect stride-1 embodied tokens and Theia features

Start a VLA-JEPA token server with
`deployment.model_server.server_policy`, then run
`examples.LIBERO.build_embodied_oracle`. Each anchor stores the exact
`[32, 2048]` embodied-action tokens and its demonstrated seven-action value.
`--anchor-stride 1` is mandatory for these experiments.

The LIBERO-10 helper validates and reuses complete outputs and refuses
unrecognized partial outputs:

```bash
scripts/build_libero10_predictor_caches.sh
```

For any suite/task, use its manifest instruction and dataset task mapping:

```bash
docker compose -f docker/compose.predictor-cache.yaml run --rm cache-builder \
  /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.build_embodied_oracle \
  --dataset /datasets/SUITE_no_noops_1.0.0_lerobot \
  --output /persistent/oracles/SUITE_taskN_stride1 \
  --instruction "EXACT MANIFEST INSTRUCTION" \
  --host 127.0.0.1 --port 10094 --batch-size 4 \
  --image-size 224 --action-horizon 7 --anchor-stride 1 \
  --checkpoint-config /persistent/models/VLA-JEPA-release/LIBERO/config.yaml

docker compose -f docker/compose.predictor-cache.yaml run --rm \
  -e NVIDIA_VISIBLE_DEVICES=0 cache-builder \
  /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.latent_predictor.prepare_features \
  --oracle /persistent/oracles/SUITE_taskN_stride1 \
  --output /persistent/latent_predictor/SUITE_taskN/features \
  --device cuda:0 --batch-size 64 --grid 7 --local-files-only
```

The oracle and feature builders write atomically and record completion metadata.
Never train from an output whose `metadata.json` is not complete.

## 2A. Prepare and train the single-stage route

Single-stage suite training reads the ten oracle/feature pairs directly through
the suite manifest. The validated main configuration is task-balanced,
cosine-only, rollout 1, seed 7, and `max_update_norm=1.5`:

```bash
docker compose -f docker/compose.latent-predictor.yaml run --rm -T \
  -e CUDA_VISIBLE_DEVICES=0 latent-predictor \
  /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.observation_centric_predictor.train_multitask \
  --manifest /workspace/VLA-JEPA/examples/LIBERO/observation_centric_predictor/configs/SUITE.json \
  --data-root /persistent \
  --output /persistent/observation_centric_predictor/SUITE_multitask/runs/d256_l4_cosine_only_balanced_rollout1_maxupd1.5_seed7 \
  --device cuda:0 --seed 7 --epochs 20 --patience 5 \
  --batch-size 64 --num-workers 4 --rollout-steps 1 \
  --learning-rate 3e-4 --weight-decay 0.05 --warmup-steps 100 \
  --gradient-clip 1.0 --scheduled-sampling 0.5 \
  --max-update-norm 1.5 --max-train-steps 0 \
  --max-val-batches 0 --log-every 20
```

For the three smaller suites, the checked-in three-GPU launcher reproduces the
same configuration:

```bash
scripts/run_other_suite_multitask_rollout1_3gpu.sh
```

Slot-PCA is fitted independently for each task and is used only for the final
retrieval query. It does not alter the full `[32, 2048]` recurrent predictor
state:

```bash
docker compose -f docker/compose.latent-predictor.yaml run --rm -T \
  -e CUDA_VISIBLE_DEVICES=0 latent-predictor \
  /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.prepare_slot_pca \
  --oracle /persistent/oracles/SUITE_taskN_stride1 \
  --features /persistent/latent_predictor/SUITE_taskN/features \
  --output /persistent/anchored_predictor/SUITE_taskN/compression/pca128_seed7 \
  --output-dim 128 --max-fit-samples 32768 \
  --batch-size 256 --seed 7 --device cuda:0
```

The historical `anchored_predictor` directory name above is only the artifact
location used by completed evaluations. This route does not import or execute an
anchored-predictor implementation.

### Optional: predictor-error whitening and 1-bit keys

`prepare_slot_pca.py` defaults reproduce the artifact above byte for byte. Two
opt-in flags change what it writes, and the policy server consumes either kind
through the same `--retrieval-compressed-keys` argument.

The retrieval query is a *predicted* latent, so the useful directions are the
ones the predictor gets right rather than the ones the dictionary varies along.
Measure the predictor's own residual covariance first — a forward pass over its
training episodes, no training, about twenty seconds per task:

```bash
docker compose -f docker/compose.latent-predictor.yaml run --rm -T \
  -e CUDA_VISIBLE_DEVICES=0 latent-predictor \
  /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.prepare_residual_calibration \
  --oracle /persistent/oracles/SUITE_taskN_stride1 \
  --features /persistent/latent_predictor/SUITE_taskN/features \
  --checkpoint /persistent/observation_centric_predictor/SUITE_multitask/runs/RUN/checkpoints/best.pt \
  --task-id N \
  --output /persistent/anchored_predictor/SUITE_taskN/compression/residuals_seed7 \
  --device cuda:0
```

Then fit the whitened basis and store one sign bit per dimension:

```bash
docker compose -f docker/compose.latent-predictor.yaml run --rm -T \
  -e CUDA_VISIBLE_DEVICES=0 latent-predictor \
  /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.prepare_slot_pca \
  --oracle /persistent/oracles/SUITE_taskN_stride1 \
  --features /persistent/latent_predictor/SUITE_taskN/features \
  --output /persistent/anchored_predictor/SUITE_taskN/compression/w128_1bit_seed7 \
  --output-dim 128 --max-fit-samples 32768 --batch-size 256 --seed 7 --device cuda:0 \
  --nuisance /persistent/anchored_predictor/SUITE_taskN/compression/residuals_seed7 \
  --shrinkage 0.7 --quantization rabitq_1bit
```

`--shrinkage` is the identity weight in the residual covariance: 1.0 is exactly
the plain PCA above and 0.7 is the validated setting. `--quantization` is
independent of it, so either flag can be adopted on its own. The two are also
independent of `--output-dim`; the 1-bit path additionally requires
`slots * output-dim` to be a power of two.

The calibration episodes become the fitting episodes, which the metadata records
as `fit_episode_source`. This is deliberate: the basis solves a generalized
eigenproblem between the anchor scatter and the residual scatter, and estimating
those two on different episode sets measurably destroys the gain.

Offline on LIBERO-10 tasks 0, 1, and 5, against predicted queries from held-out
episodes, `--output-dim 128 --shrinkage 0.7 --quantization rabitq_1bit` costs
514 bytes per anchor against 4096 for `--output-dim 64`, and lowers the RMSE of
the retrieved action chunk by 0.005 to 0.008 on every task. Closed-loop success
rate has not been measured. The 1-bit similarity is an unbiased estimate of the
float16 one and stays on the same scale, but it carries about 0.005 of noise;
any policy that thresholds a distance derived from `retrieval_similarity` should
be re-checked against that.

A binary artifact has no float16 key matrix, so `SlotPCAKeyStore.load` refuses it
and the TMT `--latent-aux-weight` target still requires a float16 artifact.

Check the compression code itself with:

```bash
python -m examples.LIBERO.verify_latent_compression
```

## 2B. Prepare and train the TMT aux0 route

Prepare one H=7 cache per task from the same stride-1 oracle and g7 features:

```bash
docker compose -f docker/compose.latent-predictor.yaml run --rm -T \
  -e CUDA_VISIBLE_DEVICES=0 latent-predictor \
  /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.tmt_retriever.prepare_cache \
  --oracle /persistent/oracles/SUITE_taskN_stride1 \
  --features /persistent/latent_predictor/SUITE_taskN/features \
  --output /persistent/tmt_retriever/SUITE_taskN/cache_h7 \
  --device cuda:0 --batch-size 64 --local-files-only
```

Train one suite-wide encoder over all ten task caches. The following explicitly
pins every non-zero/default training setting used by the validated `aux0` run:

```bash
docker compose -f docker/compose.latent-predictor.yaml run --rm -T \
  -e CUDA_VISIBLE_DEVICES=0 latent-predictor \
  /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.tmt_retriever.train \
  --cache /persistent/tmt_retriever/SUITE_task0/cache_h7 \
          /persistent/tmt_retriever/SUITE_task1/cache_h7 \
          /persistent/tmt_retriever/SUITE_task2/cache_h7 \
          /persistent/tmt_retriever/SUITE_task3/cache_h7 \
          /persistent/tmt_retriever/SUITE_task4/cache_h7 \
          /persistent/tmt_retriever/SUITE_task5/cache_h7 \
          /persistent/tmt_retriever/SUITE_task6/cache_h7 \
          /persistent/tmt_retriever/SUITE_task7/cache_h7 \
          /persistent/tmt_retriever/SUITE_task8/cache_h7 \
          /persistent/tmt_retriever/SUITE_task9/cache_h7 \
  --output /persistent/tmt_retriever/SUITE_suite/runs/d192_l3_seed7_suite_aux0 \
  --device cuda:0 --seed 7 --epochs 120 --patience 15 \
  --batch-size 24 --learning-rate 6e-4 --weight-decay 0.05 \
  --warmup-epochs 8 --gradient-clip 1.0 \
  --n1-candidates 16 --self-candidates 16 \
  --hard-candidates 16 --random-candidates 8 \
  --target-temperature 0.3 --lambda-idm 0.5 --lambda-effect 0.5 \
  --latent-weight 0 --latent-aux-weight 0 \
  --max-rows-per-split 0 --max-train-steps 0
```

`dataset_summary.json` must report `horizon: 7` and `stride: 1`. A suite run
produces one `dictionary_taskNN.npz` per task; closed-loop evaluation must match
the task checkpoint dictionary to its canonical task id.

## 3. Closed-loop evaluation

The task-group runner validates all inputs and completed result metadata before
reuse. It starts one policy server, evaluates all requested skip rates, and uses
the released VLA-JEPA action head with state conditioning for exact blocks:

```bash
scripts/run_full_skip_sweep_task_group.sh \
  --method single --task-suite libero_10 --task-id 0 \
  --gpu 0 --workers 8 --skips 0.6,0.8

scripts/run_full_skip_sweep_task_group.sh \
  --method tmt_aux0 --task-suite libero_10 --task-id 0 \
  --gpu 0 --workers 8 --skips 0.6,0.8
```

### Optional BF8/BF16 ASIC numerical path

The server defaults to `--local-precision reference`, preserving the existing
Theia, predictor/TMT, and retrieval implementation. The opt-in
`asic_bf8_bf16` mode changes only local decisions; exact VLA-JEPA/DiT calls,
scheduling, and evaluator behavior are unchanged:

```bash
scripts/run_full_skip_sweep_task_group.sh \
  --method single --task-suite libero_10 --task-id 0 --gpu 0 \
  --local-precision asic_bf8_bf16 --dry-run

scripts/run_full_skip_sweep_task_group.sh \
  --method tmt_aux0 --task-suite libero_10 --task-id 0 --gpu 0 \
  --local-precision asic_bf8_bf16 --dry-run
```

The LIBERO-10 default selects PCA32 for single-stage and reads
`/persistent/asic_precision/pca32_bf8_bf16_c32_q64_v1/scales.json`. Use
`--asic-scales /persistent/.../scales.json` for another table calibrated against
the exact checkpoint suite. ASIC and reference result run names differ, and the
runner validates `local_precision` and the scale path in result metadata before
reuse. See `asic_precision/README.md` for the numerical contract.

Use `--dry-run` first to validate artifacts and list incomplete conditions
without starting a container. The full four-suite, two-method, skip
`0.1,...,1.0` dynamic three-GPU queue is:

LIBERO-Plus uses the same ordinary-LIBERO training artifacts through a separate
zero-shot evaluation route. See
[`../LIBERO-Plus/CACHE_RETRIEVAL_ZERO_SHOT.md`](../LIBERO-Plus/CACHE_RETRIEVAL_ZERO_SHOT.md)
for the manifest contract, setup verification, runner arguments, and aggregate
reporting.

```bash
scripts/run_full_skip_sweep_3gpu.sh
```

For a controlled post-hoc PCA width ablation on LIBERO-10:

```bash
scripts/run_libero10_pca_dim_eval_3gpu.sh \
  --pca-dim 256 --skips 0.6,0.8 --workers 8
```

For the whitened 1-bit keys, first build one key store per task, then run the
matching queue. `--keys whitened1bit` changes only the retrieval key store, so
the result is directly comparable to a `pca` sweep at the same skip rates:

```bash
HOST_UID="$(id -u)" HOST_GID="$(id -g)" \
  scripts/build_libero10_whitened_1bit_keys.sh --gpu 0

scripts/run_libero10_whitened_1bit_eval_3gpu.sh \
  --output-dim 128 --skips 0.6,0.8 --workers 8
```

An evaluation is complete only when it has a matching `summary.json`, 50 episode
records, 50 videos, retrieval records, no `FAILED.json`, and metadata confirming:

- the requested task, step limit, and skip rate;
- exact backend `vla_jepa_full_action_head`;
- exact Flow-matching DiT called with state conditioning;
- stride-1 and the requested task-local Slot-PCA for single-stage, or the
  requested suite checkpoint and `dictionary_taskNN.npz` for TMT;
- `retrieval_quantization` and a non-null `retrieval_nuisance_whitening` when
  `--keys whitened1bit` was requested.

### Evaluation practice

These are properties of the runners rather than things to remember, but they
determine what a comparison is worth, so they are worth stating.

**A run is only comparable if exactly one thing changed.** Result directories are
named `.../<result_method>/<suite>_task<N>/<run_name>/skip<rate>`, where
`run_name` encodes the predictor configuration and the key store
(`..._vla_dit_pca64`, `..._vla_dit_w1281bit`). Two runs under the same suite,
task, and skip that differ only in the key-store part of `run_name` differ only
in the key store; anything else means a new `run_name` is required, otherwise the
completeness check will reuse a stale directory.

**Preflight before occupying a GPU.** `--dry-run` validates every input path and
reports which skip rates are missing without starting a container. The three-GPU
launchers run it for all ten tasks up front, so a missing artifact stops the
queue immediately instead of halfway through.

**Preconditions the launchers enforce**, and which are worth checking by hand
when running a group directly: both images present, at least 24 GiB free on each
GPU, the per-GPU port free, at least 20 GiB free on `/home`, and no supervisor
already holding the fleet lock. Each launcher uses its own port base and its own
`evaluation_state` directory so two sweeps can run side by side.

**Completed work is reused, partial work is archived.** A directory that fails
the completeness check is moved to `<dir>.incomplete.<timestamp>` before the
retry, so a rerun of the same command is always safe and never silently mixes
episodes from two attempts. Each condition is attempted twice; worker logs are
scanned for tracebacks and connection failures even when the process exits zero.

**Fixed across every run in these experiments**: seed 7, 50 trials from the
official initial states, 8 parallel workers, `--num-steps-wait 10`, 7-step action
blocks, and the suite step limit (520 for LIBERO-10, 300/280/250 for
goal/object/spatial). One video per episode is always saved, with a blue border
on exact blocks and orange on local ones.

**Reading the result.** 50 trials per condition puts the standard error of a
success rate near 0.07 at 50%, so a single task's difference is rarely
meaningful on its own; compare the mean over all ten tasks, and report per-task
numbers so the spread is visible.
