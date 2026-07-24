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

Use `--dry-run` first to validate artifacts and list incomplete conditions
without starting a container. The full four-suite, two-method, skip
`0.1,...,1.0` dynamic three-GPU queue is:

```bash
scripts/run_full_skip_sweep_3gpu.sh
```

For a controlled post-hoc PCA width ablation on LIBERO-10:

```bash
scripts/run_libero10_pca_dim_eval_3gpu.sh \
  --pca-dim 256 --skips 0.6,0.8 --workers 8
```

An evaluation is complete only when it has a matching `summary.json`, 50 episode
records, 50 videos, retrieval records, no `FAILED.json`, and metadata confirming:

- the requested task, step limit, and skip rate;
- exact backend `vla_jepa_full_action_head`;
- exact Flow-matching DiT called with state conditioning;
- stride-1 and the requested task-local Slot-PCA for single-stage, or the
  requested suite checkpoint and `dictionary_taskNN.npz` for TMT.
