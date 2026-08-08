"""Guard: the closed-loop runtime must execute exactly what the offline evaluator froze.

The pipeline keeps an inference-only copy of ``numeric.py`` while the research
repository keeps the calibrating one.  A closed-loop number is only comparable
to an offline number if both copies produce bit-identical GEMM results for the
same frozen scale table, so this loads both modules from their files and
compares them directly, for every frozen table it is given.

Usage:
  python -m examples.LIBERO.asic_precision.verify_runtime_matches_evaluator \\
      --table /persistent/asic_precision/pca32_bf8_bf16_c32_q64_v1/scales.json \\
      --table /persistent/asic_precision/stage1_int8pc_e4m3/scales.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

RUNTIME = Path(__file__).resolve().parent / "numeric.py"
EVALUATOR = Path("/home/cao/VLA-JEPA/examples/LIBERO/asic_precision/numeric.py")


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, action="append", required=True)
    parser.add_argument("--evaluator", type=Path, default=EVALUATOR)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-chunk", type=int, default=512)
    args = parser.parse_args()
    device = torch.device(args.device)
    runtime = load("_asic_runtime_numeric", RUNTIME)
    evaluator = load("_asic_evaluator_numeric", args.evaluator)
    torch.manual_seed(7)

    failures = 0
    for table_path in args.table:
        payload = json.loads(table_path.read_text(encoding="utf-8"))
        rt_table = runtime.ScaleTable.load(table_path)
        ev_table = evaluator.ScaleTable.load(table_path)
        rt = runtime.AsicSimulator(rt_table, output_chunk=args.output_chunk)
        ev = evaluator.AsicSimulator(ev_table, "quantized", output_chunk=args.output_chunk)
        print(f"== {table_path}")
        print(f"   schema={payload.get('schema_version')} "
              f"activation={rt_table.activation_format} weight={rt_table.weight_format} "
              f"overrides={dict(rt_table.activation_overrides)}")

        # Every linear whose activation and weight scales are both present.
        names = sorted(
            n[: -len(".activation")] for n in payload["scales"]
            if n.endswith(".activation") and n[: -len(".activation")] + ".weight" in payload["scales"]
        )
        matmuls = sorted(
            n[: -len(".left")] for n in payload["scales"]
            if n.endswith(".left") and n[: -len(".left")] + ".right" in payload["scales"]
        )
        checked = mismatched = 0
        for name in names:
            k, out = 192, 128
            value = torch.randn(3, k, device=device) * 1.7
            weight = torch.randn(out, k, device=device) * 0.09
            bias = torch.randn(out, device=device) * 0.03
            a = rt.linear(name, value, weight, bias)
            b = ev.linear(name, value, weight, bias)
            checked += 1
            if not torch.equal(a, b):
                mismatched += 1
                if mismatched <= 3:
                    print(f"   MISMATCH linear {name}: max|d|={float((a-b).abs().max()):.3e}")
        for name in matmuls:
            left = torch.randn(2, 5, 7, device=device) * 1.1
            right = torch.randn(2, 7, 4, device=device) * 0.8
            a = rt.matmul(name, left, right)
            b = ev.matmul(name, left, right)
            checked += 1
            if not torch.equal(a, b):
                mismatched += 1
                if mismatched <= 3:
                    print(f"   MISMATCH matmul {name}: max|d|={float((a-b).abs().max()):.3e}")
        print(f"   {checked - mismatched}/{checked} GEMMs bit-identical")
        failures += mismatched

    print("FAILURES:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
