# Observation-centric single-stage predictor

This package is an independent replacement experiment for the two-stage
`latent_predictor`. It keeps the same transition inputs and recursive two-step
protocol, while replacing the Dynamics Prior and Observation Corrector with one
cross-attention decoder:

```text
query:  previous exact/predicted embodied tokens (32 x 2048)
memory: latest Theia tokens + executed 7-step demo action + pre/post state and delta + task
output: normalize(previous tokens + learned tokenwise update)
```

The old image is deliberately not encoded again because the previous embodied tokens
already represent it. There is no correction gate and no observation-only direct
generation branch. The model therefore has to learn the observation- and
action-conditioned correction to the previous latent in a single stage. The slotwise
update norm has a smooth `tanh` ceiling of 1.25 (above the measured p99 transition
norm of 1.143) to prevent an optimizer step from destroying the previous latent while
retaining a magnitude gradient; this is not a learned gate.

The forward argument list matches `latent_predictor.LatentPredictor.forward`. The
result is available under both the native `tokens` key and the existing call site's
`corrected_tokens` final-output key. Fake `prior_tokens`, gates, or effect predictions
are intentionally not exposed.

Shared, read-only components from `latent_predictor` provide transition construction,
episode-disjoint splits, normalization, logging and atomic checkpoints. Outputs use a
separate `/persistent/observation_centric_predictor` tree.

## LIBERO-10 multi-task cosine baseline

`train_multitask.py` adds a manifest-backed path without changing the existing
single-task trainer. A canonical contiguous task id selects one learned decoder
memory token; all remaining parameters are shared. Existing oracle and Theia caches
stay independent and read-only.

Training uses an episode-disjoint split inside every task and a task-balanced
round-robin batch sampler. Validation retrieves only from the matching task's
dictionary and records both per-task metrics and their macro average. The supplied
manifest explicitly separates canonical LIBERO suite ids from the permuted dataset
task indices:

```bash
python -m examples.LIBERO.observation_centric_predictor.train_multitask \
  --manifest examples/LIBERO/observation_centric_predictor/configs/libero_10.json \
  --data-root /persistent \
  --output /persistent/observation_centric_predictor/libero_10_multitask/runs/example
```

The objective is cosine-only (`rank=0`, `change=0`). The manifest, stable task-id
mapping, split episodes, and task-specific best-validation metrics are embedded in
the checkpoint. Multi-task checkpoints can be served with
`server_single_stage_predictor.py --task-id <canonical_id>`; the default remains
task id zero for backward compatibility with single-task checkpoints.
The smooth residual ceiling is independently ablatable through
`--max-update-norm`; its default remains 1.25 for compatibility.

## Action-aware rank loss

The rank target is the demonstrated action chunk associated with the next-state
latent. It is neither the chunk executed to reach that state nor an action predicted
by VLA-JEPA. For each target, training uses 64 unique candidates from other
demonstration episodes:

- 8 action positives: the smallest normalized demonstrated-action distance;
- 24 hard negatives: the largest action distance among the 128 closest exact VLA-JEPA latent keys;
- 32 random negatives, resampled during training.

Continuous action distance is mean Smooth-L1 after per-dimension standardization;
gripper distance is the sign-mismatch rate. These distances define the detached
teacher distribution `softmax(-distance / action_temperature)`. The student
distribution is `softmax(mean_slot_cosine(predicted_latent, exact_key) /
rank_temperature)`, and the rank term is `KL(teacher || student)`. No expected-action
regression term is used. Candidate rows and mining metadata are saved under
`action_rank_candidates/` in each run.

For efficiency, the complete exact-key dictionary is normalized once and kept on
the GPU in BF16 together with the demonstrated actions. Each batch transfers only
candidate row indices and gathers keys/actions on-device. This is numerically
equivalent to the previous per-step key reconstruction and normalization, without
the repeated CPU conversion and host-to-device transfer.

## Verify

```bash
docker compose -f docker/compose.latent-predictor.yaml run --rm \
  -e CUDA_VISIBLE_DEVICES=1 latent-predictor \
  /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.observation_centric_predictor.verify
```

## Train

```bash
docker compose -f docker/compose.latent-predictor.yaml run --rm \
  -e CUDA_VISIBLE_DEVICES=1 latent-predictor \
  /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.observation_centric_predictor.train \
  --oracle /persistent/oracles/libero_10_task0_stride1 \
  --features /persistent/latent_predictor/libero_10_task0/features \
  --output /persistent/observation_centric_predictor/libero_10_task0/runs/d256_l4_action_rank_seed7 \
  --device cuda:0 --rollout-steps 2 --epochs 60 --batch-size 16 --seed 7
```

Training defaults to four persistent DataLoader workers with a prefetch factor of
two. Use `--num-workers 0` to disable multiprocessing when debugging or when the host
cannot spare worker processes.

Training uses the demonstrated action chunk, not a VLA-JEPA-generated action. At the
second recursive step, scheduled sampling chooses between the exact previous token
and the model prediction. The objective combines target-token cosine, action-aware
rank distillation and a Smooth-L1 loss on the correction vector. Correction-direction
cosine is logged but not optimized directly because its gradient is ill-conditioned
when the initial residual is near zero. Validation performs full exact-key retrieval
and selects the best checkpoint by action RMSE, then gripper agreement and latent
cosine as tie breakers.

### Cosine-only control

The matched control keeps the model, split, optimizer, schedule and recursive
training protocol unchanged, while disabling both action-rank and correction-vector
losses. Its optimized loss is exactly `1 - tokenwise_cosine`:

```bash
docker compose -f docker/compose.latent-predictor.yaml run --rm \
  -e CUDA_VISIBLE_DEVICES=0 latent-predictor \
  /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.observation_centric_predictor.train \
  --oracle /persistent/oracles/libero_10_task0_stride1 \
  --features /persistent/latent_predictor/libero_10_task0/features \
  --output /persistent/observation_centric_predictor/libero_10_task0/runs/d256_l4_cosine_only_seed7 \
  --device cuda:0 --rollout-steps 2 --epochs 60 --batch-size 16 --seed 7 \
  --rank-weight 0 --change-weight 0
```

Validation retrieval metrics are still computed for comparison, but retrieval is not
part of the training loss and no action-rank candidate cache is built.

## Evaluate

```bash
docker compose -f docker/compose.latent-predictor.yaml run --rm \
  -e CUDA_VISIBLE_DEVICES=1 latent-predictor \
  /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.observation_centric_predictor.evaluate \
  --checkpoint /persistent/observation_centric_predictor/libero_10_task0/runs/d256_l4_action_rank_seed7/checkpoints/best.pt \
  --oracle /persistent/oracles/libero_10_task0_stride1 \
  --features /persistent/latent_predictor/libero_10_task0/features \
  --output /persistent/observation_centric_predictor/libero_10_task0/runs/d256_l4_action_rank_seed7/offline_test \
  --split test --device cuda:0 --batch-size 16
```

The evaluator reports recursive and teacher-forced persistence, the single-stage
prediction, exact-teacher action ceiling, per-rollout-step metrics and paired
improvements. All retrieval excludes the query demonstration episode.

## Closed-loop skip evaluation

`server_single_stage_predictor.py` exposes two scheduling modes. By default, `exact`
runs the complete VLA-JEPA policy including its state-conditioned Flow-matching DiT
action head, and returns the embodied-action tokens from that same VLA forward pass so
they can seed a later local transition. `--exact-backend token_retrieval` preserves the
previous behavior in which exact calls stop at embodied tokens and use top-1
demonstration retrieval. `local` always predicts tokens from the previous token state,
the actually executed seven-step chunk, pre/post proprioception, and the latest two
camera observations, then performs top-1 search in the exact VLA-JEPA demonstration-key
dictionary. The local path never calls DiT.

The server also accepts `--retrieval-compressed-keys PATH`. The recursive
single-stage state remains full `[32, 2048]`; only each top-1 query is projected
into the fixed PCA dictionary through the shared post-hoc retrieval adapter.
Omitting the option preserves the original full-token behavior.

The evaluator uses the step-weighted error-diffusion schedule from Isaac-GR00T with
precharge enabled. The mandatory first exact block is charged to the requested skip
budget, and the schedule advances only once a previous latent/action transition is
available. For uniform seven-step blocks, a 0.5 schedule is
`exact, local, exact, local, ...`; consecutive local blocks recursively consume the
previous predictor output. Every rollout saves a two-camera video (blue border for
exact blocks and orange for local blocks), plus atomic summary, episode, and retrieval
records.

Start the combined GPU server in the policy container:

```bash
HF_HUB_OFFLINE=1 python -m deployment.model_server.server_single_stage_predictor \
  --ckpt_path /persistent/models/VLA-JEPA-release/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt \
  --dictionary /persistent/oracles/libero_10_task0_stride1 \
  --predictor-checkpoint /persistent/observation_centric_predictor/libero_10_task0/runs/d256_l4_action_rank_seed7/checkpoints/best.pt \
  --exact-backend vla_action_head --unnorm-key franka \
  --port 10094 --cuda 0 --use_bf16 --theia-local-files-only
```

`vla_action_head` is the default and may be omitted. Use
`--exact-backend token_retrieval` for the legacy DiT-free exact backend. The server
metadata records `exact_backend`, `exact_flow_matching_dit`,
`local_flow_matching_dit`, and the selected normalization key so result artifacts can
distinguish the policies.

Then run a paired LIBERO-10 task-0 condition in the simulator container, changing
only `--skip-rate` and `--output` between conditions:

```bash
python3 -m examples.LIBERO.eval_single_stage_closed_loop \
  --host 127.0.0.1 --port 10094 --task-suite libero_10 --task-id 0 \
  --trials 50 --skip-rate 0.5 \
  --output /persistent/results/single_stage_skip/libero_10_task0/rate_0.5
```

Use `--skip-rate 0` for the default full VLA-JEPA/DiT control. To reproduce the
legacy exact-token retrieval control, start the server with
`--exact-backend token_retrieval` and also use `--skip-rate 0`. The same seed and
official initial-state indices make conditions paired. `--max-steps` is intended only
for a short smoke test; omitting it uses LIBERO-10's 520-step evaluation limit.
