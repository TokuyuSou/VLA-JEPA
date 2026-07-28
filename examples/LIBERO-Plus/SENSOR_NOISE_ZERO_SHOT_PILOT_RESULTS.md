# LIBERO-Plus Sensor Noise zero-shot pilot

Date: 2026-07-28

## Protocol

- Released VLA-JEPA-LIBERO checkpoint; no LIBERO-Plus training data.
- Canonical task 0 from `libero_spatial`, `libero_object`, `libero_goal`,
  and `libero_10`.
- All matching Sensor Noise variants: 162 episodes in total
  (32, 42, 42, and 46 respectively).
- One episode per official variant, initial-state index 0, seed 7, ten
  settling steps, suite-standard step limits, and action horizon 7.
- Reference precision, PCA128, stride-1 dictionaries, and eight workers.
- Exact baseline: skip 0.0. Single-stage and TMT: skip 0.6 and 0.8.

## Results

Success rates:

| Suite | Episodes | Exact | Single 0.6 | Single 0.8 | TMT 0.6 | TMT 0.8 |
|---|---:|---:|---:|---:|---:|---:|
| Spatial task 0 | 32 | 100.0% | 87.5% | 28.1% | 84.4% | 53.1% |
| Object task 0 | 42 | 61.9% | 73.8% | 73.8% | 64.3% | 35.7% |
| Goal task 0 | 42 | 100.0% | 66.7% | 69.0% | 97.6% | 76.2% |
| LIBERO-10 task 0 | 46 | 56.5% | 45.7% | 39.1% | 47.8% | 30.4% |
| **Micro total** | **162** | **77.8%** | **66.7%** | **53.7%** | **72.2%** | **48.1%** |

Paired comparison against the shared exact baseline:

| Method | Effective local step rate | Delta | Baseline-only wins | Candidate-only wins | Exact McNemar p |
|---|---:|---:|---:|---:|---:|
| Single 0.6 | 59.0% | -11.1 pt | 28 | 10 | 0.00510 |
| Single 0.8 | 79.0% | -24.1 pt | 44 | 5 | 7.60e-9 |
| TMT 0.6 | 59.1% | -5.6 pt | 22 | 13 | 0.175 |
| TMT 0.8 | 79.2% | -29.6 pt | 56 | 8 | 5.56e-10 |

TMT at skip 0.6 is the strongest retrieval condition in aggregate and its
paired drop is not statistically clear in this pilot. Single-stage at skip
0.6 drops significantly overall, driven chiefly by Goal task 0. At skip 0.8,
both methods degrade strongly; Single-stage remains 5.6 points above TMT in
the unpaired aggregate comparison, but it collapses on Spatial task 0.

The exact baseline scores 100.0%, 93.5%, 81.2%, 63.3%, and 47.1% across
manifest difficulty levels 1 through 5 (18/46/32/49/17 episodes). These are
empirical instance-difficulty labels: L1 through L5 mean that four, three, two,
one, or none of the four official reference models solved the instance. They
are not the Sensor Noise parameter severity.

The released environment independently encodes five noise types, each with
parameter severity 1 through 10. Aggregating this pilot over noise types and
suites gives Exact success of 100.0%, 100.0%, 93.3%, 75.0%, 77.8%, 75.0%,
75.0%, 77.8%, 68.4%, and 57.9% for parameter severity 1 through 10. The trend
is adverse but not monotonic because each bucket mixes different noise types
and tasks.

The selected Sensor Noise subset has lower Exact success than the earlier
Camera subset (77.8% versus 94.1%), but the subsets contain different official
variants and difficulty mixtures. This is a descriptive pilot comparison, not
a controlled causal claim that Sensor Noise is intrinsically harder than
Camera Viewpoints.

## Scope and limitations

This remains a diagnostic pilot: one canonical task per suite and one episode
per variant, not an official all-task LIBERO-Plus score. Environment variants
and initial states are paired exactly. Separate conditions do not bind the
action-head random-number stream to each variant, so isolated candidate-only
wins—especially the nonsignificant Object improvements—must not be interpreted
as proof that retrieval is better than exact inference.

Sensor Noise processing is CPU-heavy for the later variants. This changes
wall-clock evaluation time but not the model, variant order, worker count, or
numeric settings.

## Artifacts

- [Exact aggregate](/home/cao/vla-jepa-libero-runtime/results/libero_plus_zero_shot/aggregates/exact_sensor_noise_skip0.0.json)
- [Single-stage skip 0.6 aggregate](/home/cao/vla-jepa-libero-runtime/results/libero_plus_zero_shot/aggregates/single_stage_sensor_noise_skip0.6.json)
- [Single-stage skip 0.8 aggregate](/home/cao/vla-jepa-libero-runtime/results/libero_plus_zero_shot/aggregates/single_stage_sensor_noise_skip0.8.json)
- [TMT skip 0.6 aggregate](/home/cao/vla-jepa-libero-runtime/results/libero_plus_zero_shot/aggregates/tmt_sensor_noise_skip0.6.json)
- [TMT skip 0.8 aggregate](/home/cao/vla-jepa-libero-runtime/results/libero_plus_zero_shot/aggregates/tmt_sensor_noise_skip0.8.json)
- [Single-stage raw outputs](/home/cao/vla-jepa-libero-runtime/results/libero_plus_zero_shot/single_stage_skip)
- [TMT raw outputs](/home/cao/vla-jepa-libero-runtime/results/libero_plus_zero_shot/tmt_skip)
- [Official difficulty definition](https://arxiv.org/html/2510.13626#Sx10.SS3)
- [Released Sensor Noise implementation](/home/cao/vla-jepa-libero-runtime/libero_plus/source/libero/libero/envs/env_wrapper.py)
