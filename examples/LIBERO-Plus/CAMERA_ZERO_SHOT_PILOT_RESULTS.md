# LIBERO-Plus Camera zero-shot pilot

Date: 2026-07-27

## Protocol

- Released VLA-JEPA-LIBERO checkpoint; no LIBERO-Plus training data.
- One representative canonical task per suite: task 0 in `libero_spatial`,
  `libero_object`, `libero_goal`, and `libero_10`.
- All Camera Viewpoints variants for those tasks: 68 episodes in total
  (6, 21, 21, and 20 respectively).
- The exact baseline and retrieval conditions use the same official variant
  IDs, manifest order, initial-state index 0, seed 7, ten settling steps, and
  suite-standard step limits.
- Reference precision, PCA128, stride-1 dictionaries, action horizon 7, and
  eight workers (six for the six-variant Spatial task).
- Exact baseline: skip 0.0. Single-stage and TMT: skip 0.6 and 0.8.

## Results

Success rates:

| Suite | Episodes | Exact | Single 0.6 | Single 0.8 | TMT 0.6 | TMT 0.8 |
|---|---:|---:|---:|---:|---:|---:|
| Spatial task 0 | 6 | 100.0% | 83.3% | 50.0% | 100.0% | 83.3% |
| Object task 0 | 21 | 95.2% | 90.5% | 90.5% | 81.0% | 61.9% |
| Goal task 0 | 21 | 100.0% | 81.0% | 100.0% | 100.0% | 90.5% |
| LIBERO-10 task 0 | 20 | 85.0% | 85.0% | 55.0% | 75.0% | 30.0% |
| **Micro total** | **68** | **94.1%** | **85.3%** | **79.4%** | **86.8%** | **63.2%** |

Paired comparison against the shared exact baseline:

| Method | Effective local step rate | Delta | Baseline-only wins | Candidate-only wins | Exact McNemar p |
|---|---:|---:|---:|---:|---:|
| Single 0.6 | 59.0% | -8.8 pt | 8 | 2 | 0.109 |
| Single 0.8 | 78.8% | -14.7 pt | 12 | 2 | 0.0129 |
| TMT 0.6 | 58.9% | -7.4 pt | 6 | 1 | 0.125 |
| TMT 0.8 | 79.1% | -30.9 pt | 21 | 0 | 9.54e-7 |

At skip 0.6, Single-stage and TMT are close in aggregate and neither paired
drop is significant in this small pilot. At skip 0.8, Single-stage is
substantially more robust than TMT. The largest high-skip losses occur on
LIBERO-10 task 0; TMT also drops clearly on Object task 0.

## Scope and limitations

This is a diagnostic pilot, not the official LIBERO-Plus score: it covers one
canonical task per suite, only the Camera Viewpoints category, and one episode
per variant. Success rates for the six-variant Spatial subset are especially
coarse. Environment variants and initial states are paired exactly, but the
parallel policy server does not bind the action-head random-number stream to a
variant across separate conditions. A larger confirmatory run should therefore
repeat variants or make per-episode policy randomness deterministic.

Ordinary LIBERO remains the default execution path. Post-change Single-stage
and TMT dry-runs both resolved `libero_plus=0`, the original 50-trial protocol,
and the existing ordinary-LIBERO result locations. A standard
`libero_spatial/task0` environment reset and both 256x256 camera observations
also passed in the pinned ordinary-LIBERO Docker image. The only shared
evaluator compatibility change is conversion of a BDDL `Path` to the
equivalent string accepted by both ordinary LIBERO and LIBERO-Plus.

## Artifacts

- [Exact aggregate](/home/cao/vla-jepa-libero-runtime/results/libero_plus_zero_shot/aggregates/exact_camera_skip0.0.json)
- [Single-stage skip 0.6 aggregate](/home/cao/vla-jepa-libero-runtime/results/libero_plus_zero_shot/aggregates/single_stage_camera_skip0.6.json)
- [Single-stage skip 0.8 aggregate](/home/cao/vla-jepa-libero-runtime/results/libero_plus_zero_shot/aggregates/single_stage_camera_skip0.8.json)
- [TMT skip 0.6 aggregate](/home/cao/vla-jepa-libero-runtime/results/libero_plus_zero_shot/aggregates/tmt_camera_skip0.6.json)
- [TMT skip 0.8 aggregate](/home/cao/vla-jepa-libero-runtime/results/libero_plus_zero_shot/aggregates/tmt_camera_skip0.8.json)
- [Single-stage episode outputs](/home/cao/vla-jepa-libero-runtime/results/libero_plus_zero_shot/single_stage_skip)
- [TMT episode outputs](/home/cao/vla-jepa-libero-runtime/results/libero_plus_zero_shot/tmt_skip)
- [Official manifest](/home/cao/vla-jepa-libero-runtime/libero_plus/source/libero/libero/benchmark/task_classification.json)
