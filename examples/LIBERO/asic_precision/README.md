# BF8/BF16 local-policy runtime

This package is an opt-in numerical model for the closed-loop local path.  The
default `reference` path is unchanged.  `asic_bf8_bf16` replaces:

- Theia-tiny patch projection, attention, and MLP GEMMs;
- the single-stage predictor or suite `aux0` TMT query encoder;
- the task-local Slot-PCA projection for single-stage retrieval;
- PCA/TMT dictionary dot products.

The completed LIBERO-10 evaluation, statistical comparison, simulator
benchmark, and PCA32 cache-capacity calculation are recorded in
[`CLOSED_LOOP_RESULTS.md`](CLOSED_LOOP_RESULTS.md).

Exact VLA-JEPA decisions and the Flow-matching DiT action head are never changed.

BF8 is OCP E5M2 with static per-tensor scaling, RNE, and finite saturation.
Every product and balanced-tree accumulator output is BF16. Dictionary keys are
BF16 rather than BF8. Quantized execution does not call a CUDA GEMM kernel, so
its result cannot inherit a hidden FP32 accumulator. Image resize/normalization
remains FP32 and is rounded to BF16 at the patch-GEMM boundary.
BF16 produces exact score ties more often than the reference path; Top-1 uses
the lowest dictionary index among equal maxima, matching `torch.max` and making
the choice independent of the requested Top-K width.

The runtime accepts only a frozen scale table produced by the matching offline
calibration. Single-stage mode additionally requires float16 Slot-PCA keys;
binary key stores are rejected. Missing scales and incompatible TMT variants
fail during server startup.

Use the task-group runner to keep reference and ASIC results in separate output
directories:

```bash
# Existing behavior (also the default).
scripts/run_full_skip_sweep_task_group.sh \
  --method single --task-suite libero_10 --task-id 0 --gpu 0 \
  --pca-dim 32 --local-precision reference --dry-run

# ASIC single-stage; defaults to PCA32 and the validated c32 scale table.
scripts/run_full_skip_sweep_task_group.sh \
  --method single --task-suite libero_10 --task-id 0 --gpu 0 \
  --local-precision asic_bf8_bf16 --dry-run

# ASIC TMT using the same frozen suite scale table.
scripts/run_full_skip_sweep_task_group.sh \
  --method tmt_aux0 --task-suite libero_10 --task-id 0 --gpu 0 \
  --local-precision asic_bf8_bf16 --asic-output-chunk 512 --dry-run
```

Pass `--asic-scales /persistent/.../scales.json` to select another compatible
table. For non-LIBERO-10 suites this explicit argument is mandatory.
`--asic-output-chunk` changes only how many independent output columns the
simulator processes together; it does not change the BF16 K-reduction tree.

Run the fast numerical smoke test inside the policy Docker environment:

```bash
/persistent/envs/vla-jepa/bin/python \
  -m examples.LIBERO.asic_precision.verify_runtime --device cuda:0
```

## Results

- [CLOSED_LOOP_RESULTS.md](CLOSED_LOOP_RESULTS.md) — the original E5M2/E5M2 contract on LIBERO-10.
- [INT8_E4M3_RESULTS.md](INT8_E4M3_RESULTS.md) — INT8 per-channel weights with E4M3 activations, all four suites, including the numerical contract of both arms and the verification that the closed-loop runtime is bit-identical to the offline evaluator.
