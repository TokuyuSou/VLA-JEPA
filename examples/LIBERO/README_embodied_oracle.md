# Exact embodied-action latent offline oracle

This path evaluates whether VLA-JEPA's exact `embodied_action_tokens` have a useful
retrieval geometry before training a TMT student. It does not invoke the Flow-matching
action head and does not change the normal LIBERO evaluator.

For `libero_spatial` evaluation task 0, the matching LeRobot task is resolved by the
exact instruction string (currently dataset `task_index=4`). Every frame with a complete
7-step future action chunk is used as an anchor (`stride=1`). Keys apply per-slot L2
normalization and preserve all 32 token slots. Values are the demonstrated physical
`action[t:t+7]` chunks.

The offline metric masks every key from the query's own episode. Without that
leave-one-episode-out mask, the exact query is also a dictionary key and self-retrieval
would be a trivial result.

## Build

The policy server must be running from code that supports
`output_mode="embodied_tokens"`. The data-side container needs `pyarrow` in addition to
the LIBERO evaluator requirements.

```bash
python examples/LIBERO/build_embodied_oracle.py \
  --dataset /datasets/libero_spatial_no_noops_1.0.0_lerobot \
  --output /oracles/libero_spatial_task0_stride1 \
  --checkpoint-config /models/VLA-JEPA-release/LIBERO/config.yaml \
  --host 127.0.0.1 --port 10093 --batch-size 4
```

The output is a directory containing a disk-backed `keys.npy`, small `anchors.npz`, and
`metadata.json`. The full task has 4,217 anchors and the float16 key matrix is about
527 MiB. Raw images and raw unnormalized Qwen hidden states are not saved.

## Evaluate

```bash
python examples/LIBERO/eval_embodied_oracle.py \
  /persistent/oracles/libero_spatial_task0_stride1 \
  --device cuda:1
```

Results are written to `offline_oracle/summary.json` and
`offline_oracle/retrievals.jsonl`.

To rerank the exact token top-10 by the nearest per-dimension z-scored 8-D state, use:

```bash
python examples/LIBERO/eval_embodied_oracle.py \
  /persistent/oracles/libero_spatial_task0_stride1 \
  --device cuda:1 --state-rerank-top-k 10
```

This uses the same evaluation path as token top-1. The default value is
`--state-rerank-top-k 1`, for which the sole token candidate is selected and the legacy
behavior is unchanged. Top-10 output is kept separately under
`offline_oracle_state_rerank_top10/`.

The compose file mounts the same host oracle directory as `/oracles` in the LIBERO
data/evaluation container. The existing policy-server container sees that host directory
under `/persistent/oracles`, which is why the two commands use different container paths.

## Closed-loop top-1 evaluation

Run a separate oracle server so the normal action-head server remains untouched. The
server keeps the 4,217 float16-stored keys as a float32 search matrix on its GPU and
forces `output_mode="embodied_tokens"`, so the Flow-matching DiT is skipped:

```bash
CUDA_VISIBLE_DEVICES=1 python -u deployment/model_server/server_embodied_oracle.py \
  --ckpt_path /persistent/models/VLA-JEPA-release/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt \
  --dictionary /persistent/oracles/libero_spatial_task0_stride1 \
  --port 10094 --use_bf16 --cuda 0
```

Evaluate only `libero_spatial` task 0 with the official 50 initial states. Replanning is
every 7 environment steps. No state is used in retrieval. Rollout videos are saved for
every episode:

```bash
python examples/LIBERO/eval_libero.py \
  --args.pretrained-path /models/VLA-JEPA-release/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt \
  --args.host 127.0.0.1 --args.port 10094 \
  --args.task-suite-name libero_spatial \
  --args.start-task-id 0 --args.num-tasks 1 \
  --args.num-trials-per-task 50 --args.seed 7 \
  --args.policy-mode embodied_retrieval \
  --args.with-state false \
  --args.video-out-path /persistent/results/embodied_oracle/libero_spatial_task0/videos \
  --args.result-out-path /persistent/results/embodied_oracle/libero_spatial_task0
```

The retrieval score is the mean of the 32 corresponding-token cosine similarities.
The global top-1 among all stride-1 demo anchors is selected; there is no episode mask
in closed loop and no state reranking. Its demonstrated physical 7-step action chunk is
executed open-loop, including the normal LIBERO gripper convention conversion.

## Offline oracle transition-delta comparison

`eval_embodied_transition_oracle.py` compares the existing current-token query with an
oracle transition query on exactly the same rows and candidates.  A row is eligible only
when its exact `d+7` embodied tokens exist.  The transition representation is the
corresponding-slot difference `z[d+7] - z[d]`, normalized independently per slot before
cosine retrieval.  Both conditions exclude the complete query episode, and both retrieve
the demonstrated physical `action[d:d+7]` value.  This is an offline inverse-dynamics
diagnostic: the transition condition assumes the post-action latent is known before
choosing the action, so it is not a causal closed-loop policy.

```bash
docker compose -f docker/compose.latent-predictor.yaml run --rm -T \
  -e CUDA_VISIBLE_DEVICES=0 latent-predictor \
  /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.eval_embodied_transition_oracle \
  /persistent/oracles/libero_10_task0_stride1 --device cuda:0
```

For subsequent runs, use the two-worker episode-sharded evaluator. It shares one policy
server, keeps model inference serialized, overlaps MuJoCo stepping and video encoding,
and always saves one video per official initial state. Use two workers on a shared server:

```bash
python examples/LIBERO/eval_libero_parallel.py \
  --pretrained-path /models/VLA-JEPA-release/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt \
  --host 127.0.0.1 --port 10094 \
  --task-suite-name libero_10 --task-id 0 \
  --num-trials 50 --workers 2 --seed 7 \
  --policy-mode embodied_retrieval --with-state false \
  --output /persistent/results/embodied_oracle/libero_10_task0_top1_parallel
```

Each worker receives a disjoint contiguous range of official initial-state indices.
Worker summaries and logs remain under `shards/` and `worker_XX.log`; validated merged
`summary.json`, `episodes.jsonl`, and `retrievals.jsonl` are written at the output root.
