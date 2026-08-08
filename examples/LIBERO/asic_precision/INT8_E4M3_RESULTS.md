# INT8 per-channel weights + E4M3 activations — results across all four LIBERO suites

Completed 2026-08-04. This is the durable record for the numerical contract, its
verification, and the offline and closed-loop results. It supersedes nothing:
[CLOSED_LOOP_RESULTS.md](CLOSED_LOOP_RESULTS.md) remains the record for the
earlier E5M2/E5M2 contract, and the design rationale lives in
[INT8_WEIGHT_PROPOSAL.md](/home/cao/VLA-JEPA/examples/LIBERO/asic_precision/INT8_WEIGHT_PROPOSAL.md).

---

## 1. Scope

Only the **local path** is quantized: the Theia-tiny visual backbone, the TMT
query encoder (or the single-stage predictor), the Slot-PCA projection, and the
dictionary search. Exact VLA-JEPA decisions, the Flow-matching DiT action head,
the dictionary contents, the oracle actions and the skip schedule are byte-for-byte
unchanged. Every success-rate difference below is therefore attributable to the
local path's numerics alone.

## 2. The two numerical contracts

### 2.1 Reference — BF16 operands with FP32 accumulation

The baseline called "full precision" is not FP32. The policy server runs the
local path under `torch.autocast(device_type="cuda", dtype=torch.bfloat16)`
(`--use_bf16` is always passed by the sweep runner).

| Stage | Reference |
| --- | --- |
| Weights | FP32 master, rounded to BF16 at each GEMM input |
| Activations | BF16, no scaling and no clipping |
| Product | BF16 x BF16 |
| Accumulator | **FP32** inside cuBLAS; a single rounding after the whole K reduction |
| LayerNorm / softmax | promoted to FP32 by the autocast policy |
| Dictionary keys | FP32 |
| Retrieval score | `torch.cdist` L2 distance, `argmin` |

### 2.2 INT8-pc / E4M3 — the ASIC contract

The quantized path deliberately never calls a GEMM kernel, so no hidden FP32
accumulator can enter the model.

| Stage | INT8-pc / E4M3 |
| --- | --- |
| Weights | **INT8 symmetric**, range −127…+127, no zero point, one scale per output channel |
| Activations | **OCP E4M3**, one static per-tensor scale, RNE, saturate to max finite |
| Product | rounded to BF16 |
| Accumulator | **BF16 balanced binary tree, rounded after every adder** (10 levels at K=768) |
| Scale application | epilogue only, after the entire K reduction, on the same axis as bias |
| LayerNorm / softmax / GELU / normalize / residual | BF16 in and out |
| Dictionary keys | BF16 |
| Retrieval score | BF16 product + BF16 tree dot product, `argmax`, ties break to the lowest index |

Image resize and normalization stay FP32 in both arms and are rounded to BF16 at
the patch GEMM input.

### 2.3 A naming caveat: "BF8" means E5M2, not E4M3

`BF8` is the bfloat-style 8-bit format — it keeps FP16's five exponent bits and
truncates the mantissa to two, exactly as BF16 keeps FP32's exponent and
truncates to seven. So **BF8 = E5M2**. The other FP8 format, E4M3, trades an
exponent bit for a mantissa bit and is informally called `HF8` (hybrid float 8).
Neither name appears in the OCP OFP8 specification, which uses only E4M3 and
E5M2. This repository follows the same convention: `numeric.py` binds
`BF8_DTYPE = torch.float8_e5m2`.

**Stale enum warning.** The runner and policy server still take
`--local-precision asic_bf8_bf16`, and every run in this study — including the
INT8/E4M3 ones — records `"local_precision": "asic_bf8_bf16"`. That value is now
only a legacy label meaning "the explicit ASIC numeric path"; it does **not**
mean E5M2 was used. The contract actually executed is recorded unambiguously in
`server.metadata.local_numeric_contract` (`format`, `activation_format`,
`weight_format`) and in the result directory name (`..._asic_int8pc_e4m3`). The
enum was left unrenamed because the runner's completeness check greps it against
the stored E5M2 results.

### 2.4 Bit layouts

| Format | Sign | Exponent | Mantissa | Significand | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| BF16 | 1 | 8 | 7 | 8 bits | reference operand, relative ulp 2⁻⁸ |
| E4M3 | 1 | 4 | 3 | 4 bits | max finite 448, min normal 2⁻⁶, min subnormal 2⁻⁹ |
| E5M2 | 1 | 5 | 2 | 3 bits | the previous contract, max finite 57344 |
| INT8 | 1 | — | 7 magnitude | ±127 levels | uniform absolute step per output row |

Floating point carries a constant **relative** error; the integer grid carries a
constant **absolute** step set by the row maximum. Weights are near-Gaussian with
no outlier channels (kurtosis 2.8–3.5, `amax/std` ≤ 5.7), which is why the
integer grid wins there; activations span more decades, which is why they stay
floating point.

### 2.5 Where the scales come from

| | Activation scale | Weight scale |
| --- | --- | --- |
| Formula | `s = amax / (448 x 0.875)` | `s_o = max_k |W[o,k]| / 127` |
| Data | train split only, 32 samples/task x 10 tasks = 320 | **none — data-free** |
| Frozen | 400 tensors, computed once per suite | derived from the tensor itself |
| Runtime cost | none; static, not dynamic quantization | none |
| Storage | float in the scale table | BF16 (costs 0.20 dB versus an FP32 scale) |

The 0.875 utilization means the path **does not clip**: the representable
magnitude is `amax / 0.875 = 1.143 x amax`, i.e. 14% above the calibrated
maximum. Measured saturation is **0.000000%** of 2.86 x 10¹⁰ values. Because the
clip point is set by `amax`, not by the format maximum, moving E5M2 → E4M3 does
not introduce any new clipping.

### 2.6 LUT-GEMM compatibility (a hard constraint on the weight format)

- weights are **uniform** integers — bit-plane *i* carries the constant weight 2ⁱ,
  so an INT8 weight is exactly 8 bit-planes with no additional quantization error;
- weights are **symmetric with no zero point**, so a bit-plane key needs no
  per-tile correction term;
- a weight scale is at most **one value per output channel, applied after the
  whole K reduction**. Nothing rescales inside the reduction, which is what would
  break a single LUT accumulation chain. No group-along-K weight format is
  offered for this reason.

## 3. Verification before any result was believed

| Check | Result |
| --- | --- |
| Default `e5m2/e5m2` path after the refactor | **bit-identical** to the pre-change implementation, [check_format_equivalence.py](/home/cao/VLA-JEPA/examples/LIBERO/asic_precision/check_format_equivalence.py) |
| Closed-loop runtime vs offline evaluator | **200/200 GEMMs bit-identical** on three frozen tables incl. the legacy schema-1 E5M2 one, [verify_runtime_matches_evaluator.py](verify_runtime_matches_evaluator.py) |
| Control arm reproducing the stored 2026-07-27 baseline | exact match (Theia cos 0.9159, TMT cos 0.9746, Top-1 31.2%, zRMSE 0.4414) |
| INT8 weight invariants | integer, \|q\|≤127, symmetric, scale shape `[out]`, epilogue-only |
| Sweep dispatch | all 20 groups dispatched exactly once across 3 lanes; suite / PCA width / precision forwarding verified with negative controls, [test_asic_contract_sweep_dispatch.sh](/home/cao/VLA-JEPA-libero-pipeline/scripts/test_asic_contract_sweep_dispatch.sh) |

## 4. Offline results (LIBERO-10, full local path, 640 queries)

Weight-format SQNR over the 25 TMT inference-path tensors, energy weighted:

| Weight format | SQNR | vs E5M2 |
| --- | ---: | ---: |
| E5M2 per-tensor (previous contract) | 25.55 dB | — |
| E4M3 per-tensor | 31.49 dB | +5.9 |
| INT8 per-tensor | 38.32 dB | +12.8 |
| **INT8 per-output-channel** | **42.69 dB** | **+17.1** |

TMT embedding error `1 − cos`, x10⁻³, terms measured separately:

| Term | E5M2/E5M2 | INT8-pc/E4M3 |
| --- | ---: | ---: |
| BF16 reduction tree alone | 0.03 | 0.03 |
| weight operand alone | 0.81 | 0.05 |
| activation operand alone | 3.77 | 1.03 |
| **total** | **4.57** | **1.04** |

The terms are additive (0.81 + 3.77 ≈ 4.57). The accumulator contributes 0.7% of
the budget, so it is not the limiter; after INT8 weights the activation format
holds the entire remaining budget.

Full-path offline metrics per arm (LIBERO-10, calibration 32/task, 64 queries/task):

| Arm | Theia cos | TMT cos | TMT Top-1 | TMT Top-5 | single-stage cos |
| --- | ---: | ---: | ---: | ---: | ---: |
| E5M2/E5M2 (control) | 0.9159 | 0.9746 | 31.2% | 65.9% | 0.9970 |
| INT8-pc / E5M2 | 0.9250 | 0.9789 | 34.1% | 69.1% | 0.9979 |
| **INT8-pc / E4M3** | **0.9759** | **0.9940** | 51.7% | 87.7% | **0.9994** |
| INT8-pc / E4M3, `.pv.left`=E5M2 | 0.9758 | 0.9940 | 54.8% | 89.1% | 0.9994 |
| INT8-pc / BF16 activations | 0.9990 | 0.9998 | 70.0% | 98.9% | 0.9999 |
| INT6-pc / E4M3 | 0.9715 | 0.9933 | 54.1% | 86.9% | 0.9991 |

Offline metrics for the other three suites under the shipped contract
(INT8-pc/E4M3, PCA32); `excess` is the retrieved-action zRMSE above the FP32 path:

| Suite | Theia cos | TMT cos | TMT excess | single-stage cos | single-stage excess |
| --- | ---: | ---: | ---: | ---: | ---: |
| libero_10 | 0.9759 | 0.9940 | +0.00236 | 0.9994 | +0.00205 |
| spatial | 0.9771 | 0.9899 | +0.00349 | 0.9991 | −0.00089 |
| object | 0.9923 | 0.9977 | +0.00207 | 0.9996 | +0.00149 |
| goal | 0.9756 | 0.9896 | +0.00282 | 0.9992 | −0.00131 |

**Metric warning.** Pure BF16 GEMM with no 8-bit operand anywhere already fails
to reproduce the FP32 Top-1 for 25.9% of queries: the dictionary rows are
near-degenerate, so Top-1 preservation measures dictionary conditioning far more
than numerics. Judge by action drift and zRMSE; keep Top-1 as a diagnostic only.

## 5. Prerequisite established — PCA32 is lossless

The other three suites had **no** PCA32 single-stage evaluation, so 60
full-precision PCA32 reference runs were produced first, at settings matched to
the existing PCA128 references (seed 7, 50 trials/task, suite-default max steps,
10 wait steps, action horizon 7, step-weighted error diffusion with precharge,
8 workers). Paired against PCA128 on the same trials, n=500 per cell:

| Suite | Skip | PCA128 | PCA32 | Delta | McNemar |
| --- | ---: | ---: | ---: | ---: | ---: |
| spatial | 0.6 | 95.2% | 94.8% | −0.4 | `p=0.875` |
| spatial | 0.8 | 89.0% | 92.2% | +3.2 | `p=0.056` |
| object | 0.6 | 98.0% | 98.4% | +0.4 | `p=0.774` |
| object | 0.8 | 92.4% | 93.6% | +1.2 | `p=0.480` |
| goal | 0.6 | 94.8% | 95.0% | +0.2 | `p=1.000` |
| goal | 0.8 | 81.4% | 81.2% | −0.2 | `p=1.000` |

PCA32 is indistinguishable from PCA128 in all six conditions with a 4x smaller
key, consistent with the `slot-pca-is-a-denoiser` finding.

## 6. Closed-loop results — all four suites

LIBERO tasks 0–9 per suite, skip 0.6 and 0.8, 50 trials/task, seed 7,
suite-default max steps, action horizon 7, 8 workers, output chunk 512. Paired
McNemar against that suite's own reference. Each cell is n=500.

### 6.1 versus the unquantized reference (percentage points)

| Suite | TMT 0.6 | TMT 0.8 | Single 0.6 | Single 0.8 | Pooled 0.6 | Pooled 0.8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| libero_10 | +1.6 (`0.488`) | −3.0 (`0.344`) | −1.0 (`0.551`) | +1.0 (`0.731`) | +0.3 (`0.869`) | −1.0 (`0.632`) |
| spatial | **−4.0** (`0.007`) | −0.4 (`0.925`) | +0.4 (`0.864`) | **−4.4** (`0.005`) | −1.8 (`0.063`) | −2.4 (`0.076`) |
| object | −1.0 (`0.500`) | −4.4 (`0.069`) | −0.4 (`0.804`) | +0.0 (`1.000`) | −0.7 (`0.401`) | −2.2 (`0.109`) |
| goal | +0.0 (`1.000`) | −2.8 (`0.239`) | −0.8 (`0.608`) | +1.6 (`0.403`) | −0.4 (`0.752`) | −0.6 (`0.718`) |
| **three new suites** | −1.7 (`0.043`) | −2.5 (`0.054`) | −0.3 (`0.744`) | −0.9 (`0.310`) | −1.0 (`0.062`) | **−1.7** (`0.027`) |

### 6.2 absolute success rates

| Suite | Method | Skip | Reference | INT8-pc/E4M3 |
| --- | --- | ---: | ---: | ---: |
| libero_10 | TMT | 0.6 | 84.0% | 85.6% |
| libero_10 | TMT | 0.8 | 53.0% | 50.0% |
| libero_10 | single | 0.6 | 92.8% | 91.8% |
| libero_10 | single | 0.8 | 73.4% | 74.4% |
| spatial | TMT | 0.6 | 96.4% | 92.4% |
| spatial | TMT | 0.8 | 83.0% | 82.6% |
| spatial | single | 0.6 | 94.8% | 95.2% |
| spatial | single | 0.8 | 92.2% | 87.8% |
| object | TMT | 0.6 | 95.4% | 94.4% |
| object | TMT | 0.8 | 83.6% | 79.2% |
| object | single | 0.6 | 98.4% | 98.0% |
| object | single | 0.8 | 93.6% | 93.6% |
| goal | TMT | 0.6 | 91.8% | 91.8% |
| goal | TMT | 0.8 | 81.2% | 78.4% |
| goal | single | 0.6 | 95.0% | 94.2% |
| goal | single | 0.8 | 81.2% | 82.8% |

### 6.3 LIBERO-10 only, against the previous E5M2 contract

| Method | Skip | Reference | E5M2/E5M2 | INT8-pc/E4M3 | vs reference | vs E5M2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TMT | 0.6 | 84.0% | 83.4% | 85.6% | +1.6 (`0.488`) | +2.2 (`0.329`) |
| TMT | 0.8 | 53.0% | 47.6% | 50.0% | −3.0 (`0.344`) | +2.4 (`0.441`) |
| single | 0.6 | 92.8% | 91.0% | 91.8% | −1.0 (`0.551`) | +0.8 (`0.683`) |
| single | 0.8 | 73.4% | 70.2% | 74.4% | +1.0 (`0.731`) | +4.2 (`0.094`) |

The E5M2 contract's worst measured loss, TMT at skip 0.8 (−5.4 pp, `p=0.077`),
shrinks to −3.0 pp at `p=0.344`. The advantage over E5M2 is positive in all four
cells but is not established at n=500. The E5M2 arm was **not** run on the other
three suites, so no cross-suite comparison against it exists.

## 7. Interpretation

- On LIBERO-10 alone every cell is statistically indistinguishable from
  reference, which is what Stage 3 reported.
- Across the three new suites the deltas are consistently negative: **12 of 16
  cells are negative**, and the three-suite pooled skip-0.8 difference reaches
  −1.7 pp (`p=0.027`, n=3000). Only two individual cells are significant out of
  16 tested, which is close to what multiple comparisons produce by chance, but
  the sign imbalance is not (sign test `p≈0.038`).
- The honest summary is a **small, consistent 1–2 pp closed-loop cost**, not
  parity. The earlier "reference-equivalent" claim held only for LIBERO-10.
- TMT is more affected than the single-stage path (three-suite pooled −1.7/−2.5 pp
  versus −0.3/−0.9 pp). This is consistent with PCA32 acting as a denoiser on the
  single-stage keys while TMT does a dense 256-dimensional `argmax`.
- **Offline metrics again failed to predict the closed-loop outcome.** All three
  new suites were as good as or better than LIBERO-10 offline (Theia cosine
  0.976–0.992), yet all three lost ground in the closed loop.

Adoption should therefore be argued on hardware grounds — identical 8-bit
storage, zero dataflow change, and a LUT-GEMM bit-plane count that Stage 2 showed
can drop to 6 planes — weighed against a 1–2 pp accuracy cost, not on a claim of
equal accuracy.

## 8. Open follow-ups

1. Calibration sample size (32/task) has not been varied; a larger train-split
   sample may or may not close part of the gap.
2. The two Stage-2 refinements measured offline on LIBERO-10 — keeping
   `.pv.left` softmax probabilities on E5M2, and BF16 activations, which a
   LUT-GEMM datapath makes affordable — have not been run in the closed loop on
   any suite.
3. INT6 per-channel (6 bit-planes, offline Theia cosine 0.9715) has not been run
   in the closed loop.
4. Additional seeds would raise the power; per-task deltas span ±24 pp, so
   n=500 per cell cannot resolve 2 pp differences.

## 9. Reproduction

Offline calibration and evaluation, per suite, inside the repository Docker
compose service:

```bash
HOST_UID=$(id -u) HOST_GID=$(id -g) \
docker compose -f docker/compose.latent-predictor.yaml run --rm --no-deps \
  -e NVIDIA_VISIBLE_DEVICES=0 latent-predictor \
  /persistent/envs/vla-jepa/bin/python -m examples.LIBERO.asic_precision.evaluate_retrieval \
  --task-suite libero_spatial --pca-dim 32 \
  --predictor-checkpoint /persistent/observation_centric_predictor/libero_spatial_multitask/runs/d256_l4_cosine_only_balanced_rollout1_maxupd1.5_seed7/checkpoints/best.pt \
  --tmt-checkpoint /persistent/tmt_retriever/libero_spatial_suite/runs/d192_l3_seed7_suite_aux0/model_best.pt \
  --tasks 0 1 2 3 4 5 6 7 8 9 --calibration-per-task 32 --queries-per-task 64 --seed 7 \
  --output-chunk 512 --weight-format int8_per_channel --activation-format e4m3 \
  --output /persistent/asic_precision/stage4_libero_spatial_int8pc_e4m3_pca32
```

Closed-loop sweep for one suite under that frozen table:

```bash
bash scripts/run_asic_contract_sweep_3gpu.sh \
  --asic-scales /persistent/asic_precision/stage4_libero_spatial_int8pc_e4m3_pca32/scales.json \
  --asic-tag int8pc_e4m3 --local-precision asic_bf8_bf16 \
  --task-suite libero_spatial --pca-dim 32 --methods tmt_aux0,single --skips 0.6,0.8 --gpus 0
```

Before any long sweep, run the dispatch test and the equivalence guards:

```bash
bash scripts/test_asic_contract_sweep_dispatch.sh
python -m examples.LIBERO.asic_precision.verify_runtime_matches_evaluator \
  --table /persistent/asic_precision/stage4_libero_spatial_int8pc_e4m3_pca32/scales.json
```

## 10. Artifacts

- Frozen tables and offline summaries: `/home/cao/vla-jepa-runtime/asic_precision/stage4_{suite}_int8pc_e4m3_pca32`
- LIBERO-10 arms: `/home/cao/vla-jepa-runtime/asic_precision/stage1_*`, `stage2_*`
- New PCA32 references: `/home/cao/vla-jepa-libero-runtime/results/single_stage_skip/{suite}_task*/..._vla_dit_pca32`
- Quantized runs: `..._asic_int8pc_e4m3/skip{0.6,0.8}` under `tmt_skip` and `single_stage_skip`
- Sweep logs and watchdog records: `/home/cao/vla-jepa-libero-runtime/results/asic_contract_sweeps`
- Chronological index: `/home/cao/EVALUATION_PROGRESS.md`, entries dated 2026-08-04

## 11. Process notes

Two orchestration bugs cost wall-clock before being caught and are now covered by
tests: a sweep driver whose queue was consumed from stdin by its docker children
(each lane ran exactly one group and exited cleanly, ~38 minutes idle), and a
pre-existing runner completeness check that only accepted the single-stage video
legend, so every TMT run was archived as incomplete and retried twice before
failing. The dispatch test was verified to fail on a deliberately reintroduced
version of the first bug. A stall watchdog with auto-resume ran all subsequent
sweeps with zero restarts.
