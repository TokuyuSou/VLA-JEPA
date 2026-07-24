# H=7 TMT retrieval for VLA-JEPA / LIBERO

This package is an independent local-policy backend. It does not modify the existing
embodied-token predictors.

At an exact decision, `server_tmt_retriever.py` runs ordinary VLA-JEPA inference,
including its Flow-matching DiT action head and proprio conditioning. At a local
decision, it skips VLA-JEPA completely and uses TMT to retrieve one demonstrated
7-step physical-action chunk.

## Model and data contract

- Query: current and exactly 7-physical-steps-old Theia g7 features, the last seven
  actions actually executed, and current 8-D proprio.
- Asymmetric key: the query fields plus Theia g4 and proprio effects from `d` to `d+7`.
- Value: the demonstrated physical action chunk `action[d:d+7]`.
- Model: the reference d192/L3 TMT encoder with only `H=16 -> H=7` changed
  (2,000,827 parameters, 256-D unit embedding).
- Rows: stride 1. The relation `(d-7, d, d+7)` must exist in one demonstration.
- Split: whole episodes, 70/15/15 train/validation/test, seed 7 by default.
- Deployment dictionary: train + validation rows. Test episodes are never dictionary
  entries and are used only for offline reporting.

Training keeps the reference losses and candidate construction:

1. listwise KD whose target distribution is defined by z-scored future-action distance;
2. inverse-dynamics MSE for the previous seven actions;
3. future-effect proprio MSE;
4. N1, self-mined hard, and random candidates, always excluding the anchor episode.

`val_rmse1` (lower is better) selects `model_best.pt`. The final `summary.json` reports
the held-out ladder `random`, state-only N1, `TMT@1`, `TMT@5`, and action-oracle.

## Task-partitioned suite training

Passing several caches to `--cache` trains one shared encoder on their union
(Isaac-GR00T `libero_tmt` recipe): episode splits are drawn per task and unioned,
normalization statistics are suite-global, and every candidate pool (N1, self-mined,
random), the per-epoch validation retrieval, and the offline ladder are restricted to
the anchor's task. By default the model itself is unchanged and task separation lives
entirely outside it.
Suite runs write one server-compatible `dictionary_task{NN}.npz` per task (task-local
ids and instruction) plus `test_per_task` in `summary.json`; a single `--cache` keeps
the original behavior and artifacts exactly.

The validated default route uses no latent auxiliary target or task-specific model
parameters. For LIBERO-10 it is reproduced with:

```bash
python -m examples.LIBERO.tmt_retriever.train \
  --cache /persistent/tmt_retriever/libero_10_task{0..9}/cache_h7 \
  --output /persistent/tmt_retriever/libero_10_suite/runs/d192_l3_seed7_suite_aux0 \
  --device cuda:0 --seed 7 --epochs 120 --patience 15 --batch-size 24 \
  --learning-rate 6e-4 --weight-decay 0.05 --warmup-epochs 8
```

## Artifacts

Cache preparation reuses the existing stride-1 oracle and Theia g7 cache read-only. It
stores only g4 tokens and TMT row relations:

```text
cache_h7/
  metadata.json
  rows.npz
  visual_g4.npy
  prepare.log
```

Training produces:

```text
run/
  model_best.pt
  dictionary.npz or dictionary_task{NN}.npz
  train.log
  history.{json,csv}
  run_config.json
  dataset_summary.json
  parameters.json
  summary.json
```

## Commands inside the policy container

```bash
python -m examples.LIBERO.tmt_retriever.prepare_cache \
  --oracle /persistent/oracles/libero_10_task0_stride1 \
  --features /persistent/latent_predictor/libero_10_task0/features \
  --output /persistent/tmt_retriever/libero_10_task0/cache_h7 \
  --device cuda:0 --local-files-only

python -m examples.LIBERO.tmt_retriever.train \
  --cache /persistent/tmt_retriever/libero_10_task0/cache_h7 \
  --output /persistent/tmt_retriever/libero_10_task0/runs/d192_l3_seed7 \
  --device cuda:0 --seed 7
```

Start the mixed server:

```bash
python deployment/model_server/server_tmt_retriever.py \
  --ckpt_path /models/VLA-JEPA-release/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt \
  --tmt-checkpoint /persistent/tmt_retriever/libero_10_task0/runs/d192_l3_seed7/model_best.pt \
  --dictionary /persistent/tmt_retriever/libero_10_task0/runs/d192_l3_seed7/dictionary.npz \
  --unnorm-key franka --use_bf16 --theia-local-files-only --cuda 0 --port 10094
```

Run the same precharged skip schedule and official initial states used by the existing
predictor evaluation. Videos are mandatory and are checked during parallel merging:

```bash
python examples/LIBERO/eval_single_stage_closed_loop_parallel.py \
  --backend tmt --host 127.0.0.1 --port 10094 \
  --task-suite libero_10 --task-id 0 --trials 50 --workers 2 \
  --skip-rate 0.7 --seed 7 --num-steps-wait 10 --output /results/tmt_skip/skip0.7
```

Blue video borders denote full VLA-JEPA blocks; orange borders denote TMT blocks.
