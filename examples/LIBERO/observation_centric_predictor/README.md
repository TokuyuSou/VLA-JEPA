# Observation-centric single-stage predictor

This package contains the suite-wide cosine-only single-stage route used by the
LIBERO skip experiments.

For one seven-action transition, the model receives:

- the previous exact or recursively predicted VLA-JEPA tokens `[32, 2048]`;
- Theia tokens from the observations before and after the executed chunk;
- the seven actions actually executed;
- pre/post 8-D proprioception and their delta;
- the canonical task id.

A four-layer cross-attention decoder predicts a bounded residual for every
latent slot and returns the normalized updated tokens. The validated checkpoint
uses `d_model=256`, eight heads, four layers, rollout 1, task-balanced sampling,
cosine-only loss, seed 7, and `max_update_norm=1.5`.

`train_multitask.py` reads one of the checked-in suite manifests. Each manifest
explicitly maps the canonical task id to the dataset task index, exact
instruction, stride-1 oracle, and Theia feature store. Splits are
episode-disjoint within each task. Validation retrieval is restricted to the
matching task.

At closed loop, `server_single_stage_predictor.py` has two paths:

- exact: run the released VLA-JEPA policy with state conditioning and its
  Flow-matching DiT action head;
- local: predict the next full latent state and retrieve a demonstrated
  seven-action chunk from the task-local dictionary.

Slot-PCA is an optional post-hoc retrieval projection. It never changes the full
latent state carried recursively by the model.

See [TMT_SINGLE_STAGE_PIPELINE.md](../TMT_SINGLE_STAGE_PIPELINE.md) for cache
preparation, the exact training configuration, server/evaluator wiring, and
three-GPU launchers.

Run the focused model and closed-loop checks in the predictor container:

```bash
docker compose -f docker/compose.latent-predictor.yaml run --rm -T \
  latent-predictor /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.observation_centric_predictor.verify

docker compose -f docker/compose.latent-predictor.yaml run --rm -T \
  latent-predictor /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.observation_centric_predictor.verify_closed_loop

docker compose -f docker/compose.latent-predictor.yaml run --rm -T \
  latent-predictor /persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.observation_centric_predictor.verify_mixed_exact
```
