# LIBERO-10 BF8/BF16 closed-loop results

This document records the ASIC numerical-simulation evaluation completed on
2026-07-27. It is intended to be the durable reference for the evaluated
configuration, artifacts, results, and interpretation.

## Numerical contract

Only the local-policy path is changed by `asic_bf8_bf16`. Exact VLA-JEPA
decisions and the Flow-matching DiT action head remain unchanged.

- BF8 format: OCP E5M2
- Scaling: frozen static per-tensor
- Rounding: round-to-nearest-even
- Overflow: saturate to maximum finite
- GEMM operands: BF8
- Products: BF16
- Accumulator: balanced tree, rounded to BF16 after every adder
- Dictionary keys and query scores: BF16
- Top-1 tie break: lowest dictionary index
- Retrieval-selection FP32 use: none; reporting and the stored action values
  convert to FP32 only after Top-1 selection

The scale table is:

```text
/persistent/asic_precision/pca32_bf8_bf16_c32_q64_v1/scales.json
```

## Evaluation configuration

Both methods used LIBERO-10 tasks 0 through 9, seed 7, 50 trials per task,
maximum 520 environment steps, 10 initial wait steps, action horizon 7, and the
step-weighted error-diffusion schedule with precharge. The requested skip rates
were 0.6 and 0.8.

All ASIC runs used eight rollout workers. The single-stage reference runs also
used eight workers. The stored TMT reference runs used four workers at skip 0.6
and eight workers at skip 0.8; this makes TMT skip-0.6 latency unsuitable for a
direct comparison, but does not change the stateless policy inputs or paired
success criterion.

The TMT checkpoint was:

```text
/persistent/tmt_retriever/libero_10_suite/runs/d192_l3_seed7_suite_aux0/model_best.pt
```

The single-stage checkpoint was:

```text
/persistent/observation_centric_predictor/libero_10_multitask/runs/d256_l4_cosine_only_balanced_rollout1_maxupd1.5_seed7/checkpoints/best.pt
```

Single-stage retrieval used each task's stride-1 oracle and
`compression/pca32_seed7` keys.

## TMT results

| Task | Skip 0.6 reference | Skip 0.6 ASIC | Delta | Skip 0.8 reference | Skip 0.8 ASIC | Delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 84% | 78% | -6 pp | 60% | 42% | -18 pp |
| 1 | 90% | 96% | +6 pp | 80% | 62% | -18 pp |
| 2 | 86% | 94% | +8 pp | 54% | 46% | -8 pp |
| 3 | 90% | 96% | +6 pp | 66% | 76% | +10 pp |
| 4 | 76% | 72% | -4 pp | 38% | 12% | -26 pp |
| 5 | 88% | 80% | -8 pp | 68% | 58% | -10 pp |
| 6 | 76% | 78% | +2 pp | 34% | 40% | +6 pp |
| 7 | 90% | 84% | -6 pp | 48% | 72% | +24 pp |
| 8 | 78% | 72% | -6 pp | 34% | 16% | -18 pp |
| 9 | 82% | 84% | +2 pp | 48% | 52% | +4 pp |
| **All tasks** | **84.0%** | **83.4%** | **-0.6 pp** | **53.0%** | **47.6%** | **-5.4 pp** |

Paired McNemar exact-test results:

- Skip 0.6: 58 reference-only successes, 55 ASIC-only successes,
  `p = 0.851`
- Skip 0.8: 122 reference-only successes, 95 ASIC-only successes,
  `p = 0.077`

The first local query selected the same dictionary row as the reference path in
30.2% of trials at skip 0.6 and 27.0% at skip 0.8. This is a same-input
comparison because the query occurs before a differing local action can change
the trajectory. The result is consistent with the 31.25% TMT Top-1
preservation measured by the offline evaluator.

Tasks 0 through 2 were completed with simulator output chunk 32. Tasks 3 through
9 were completed with chunk 512. Chunking groups independent output columns and
does not change the K-reduction tree; bitwise-equality tests showed zero
difference, so the accuracy results can be combined.

Result layout:

```text
/home/cao/vla-jepa-libero-runtime/results/tmt_skip/
  libero_10_task{0..9}/
  d192_l3_seed7_suite_aux0_asic_bf8_bf16/
  skip{0.6,0.8}/
```

## Single-stage PCA32 results

| Task | Skip 0.6 reference | Skip 0.6 ASIC | Delta | Skip 0.8 reference | Skip 0.8 ASIC | Delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 98% | 100% | +2 pp | 58% | 78% | +20 pp |
| 1 | 100% | 100% | 0 pp | 90% | 90% | 0 pp |
| 2 | 94% | 92% | -2 pp | 72% | 64% | -8 pp |
| 3 | 96% | 94% | -2 pp | 100% | 94% | -6 pp |
| 4 | 86% | 88% | +2 pp | 72% | 58% | -14 pp |
| 5 | 92% | 92% | 0 pp | 84% | 90% | +6 pp |
| 6 | 90% | 80% | -10 pp | 38% | 40% | +2 pp |
| 7 | 100% | 98% | -2 pp | 84% | 68% | -16 pp |
| 8 | 88% | 78% | -10 pp | 68% | 46% | -22 pp |
| 9 | 84% | 88% | +4 pp | 68% | 74% | +6 pp |
| **All tasks** | **92.8%** | **91.0%** | **-1.8 pp** | **73.4%** | **70.2%** | **-3.2 pp** |

Paired McNemar exact-test results:

- Skip 0.6: 29 reference-only successes, 20 ASIC-only successes,
  `p = 0.253`
- Skip 0.8: 82 reference-only successes, 66 ASIC-only successes,
  `p = 0.217`

The first local query selected the same dictionary row in 61.4% of trials at
skip 0.6 and 62.2% at skip 0.8. This is substantially higher than TMT and is
reasonably consistent with the 67.5% single-stage Top-1 preservation from the
offline evaluator.

All single-stage runs used simulator output chunk 512.

Result layout:

```text
/home/cao/vla-jepa-libero-runtime/results/single_stage_skip/
  libero_10_task{0..9}/
  d256_l4_cosine_only_balanced_rollout1_maxupd1.5_seed7_vla_dit_pca32_asic_bf8_bf16/
  skip{0.6,0.8}/
```

## Interpretation

- Single-stage PCA32 is more robust to this numerical contract than TMT. Its
  same-input Top-1 preservation is about twice as high.
- At skip 0.6, neither method shows a statistically detectable aggregate
  success-rate loss.
- At skip 0.8, both methods trend downward, with TMT showing the larger
  aggregate loss. Neither aggregate difference reaches the 5% threshold in the
  paired test.
- Individual task deltas are heterogeneous and sometimes positive. Per-task
  conclusions should be confirmed with additional seeds rather than interpreted
  as monotonic quantization effects.

## Simulator chunk benchmark

Chunk 512 was selected because it preserves results while reducing launch
overhead. On an RTX A6000, every tested output was bitwise equal to chunk 32.

| Operation | Chunk-32 median | Chunk-512 median | Speedup |
| --- | ---: | ---: | ---: |
| TMT dictionary, `1 x 512 x 10057` | 105.17 ms | 6.86 ms | 15.32x |
| Theia patch projection | 2.85 ms | 1.55 ms | 1.84x |
| Theia FFN | 9.03 ms | 1.58 ms | 5.71x |
| End-to-end TMT local query | 546.22 ms | 250.33 ms | 2.18x |

This is a numerical simulator benchmark, not an ASIC performance prediction.
The simulator explicitly materializes products and BF16 reduction levels rather
than calling a Tensor Core GEMM with a hidden FP32 accumulator.

## PCA32 retrieval-cache capacity

A PCA32 key contains 32 slots by 32 dimensions in BF16:

```text
32 * 32 * 2 bytes = 2,048 bytes per entry
```

Across the ten LIBERO-10 task dictionaries:

- Mean entries per task: 9,919.5
- Maximum entries: 12,408, task 1
- Mean BF16 key cache: 19.37 MiB
- Maximum BF16 key cache: 24.23 MiB
- All ten task caches: 99,195 entries and 193.74 MiB

If the current FP32 `7 x 7` action chunk is colocated with each key, the mean
becomes 21.23 MiB and the maximum becomes 26.55 MiB. The PCA projection
parameters add 512 KiB per task in their current FP32 artifact representation,
or 192 KiB when represented as a BF16 slot mean and BF8 components for the
intended ASIC.

## Integrity checks

Each of the 40 evaluated outputs (two methods, ten tasks, two skip rates)
contains:

- one complete summary;
- 50 episode records;
- 50 videos;
- retrieval records;
- no worker error matched by the validation scan.

The saved summaries also verify the expected exact backend, checkpoint,
task-local dictionary or oracle, PCA32 projection where applicable, local
precision, frozen scale table, worker count, and requested skip rate.

## Reproduction

Run one task in the Docker-backed task-group runner:

```bash
# Single-stage PCA32
scripts/run_full_skip_sweep_task_group.sh \
  --method single --task-suite libero_10 --task-id 0 --gpu 0 \
  --workers 8 --skips 0.6,0.8 --pca-dim 32 \
  --local-precision asic_bf8_bf16 --asic-output-chunk 512

# TMT
scripts/run_full_skip_sweep_task_group.sh \
  --method tmt_aux0 --task-suite libero_10 --task-id 0 --gpu 0 \
  --workers 8 --skips 0.6,0.8 \
  --local-precision asic_bf8_bf16 --asic-output-chunk 512
```
