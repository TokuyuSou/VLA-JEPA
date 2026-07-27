"""Fast CUDA smoke checks for the inference-only ASIC numerical contract."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import torch

from .modeling import bf16_top1
from .numeric import AsicSimulator, ScaleTable, bf16_matmul, bf16_sum


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("OCP E5M2 verification requires CUDA")

    value = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.bfloat16, device=device)
    if float(bf16_sum(value)) != 15.0:
        raise AssertionError("BF16 reduction tree returned the wrong sum")
    left = torch.arange(1, 7, dtype=torch.bfloat16, device=device).reshape(2, 3)
    right = torch.arange(1, 13, dtype=torch.bfloat16, device=device).reshape(3, 4)
    product = bf16_matmul(left, right, output_chunk=2)
    if product.dtype != torch.bfloat16 or product.shape != (2, 4):
        raise AssertionError("explicit BF16 matmul has the wrong contract")

    payload = {
        "schema_version": 1,
        "format": "OCP_E5M2",
        "rounding": "round_to_nearest_even",
        "granularity": "static_per_tensor",
        "utilization": 0.875,
        "scales": {"query": 1.0, "keys": 1.0},
    }
    with tempfile.TemporaryDirectory(prefix="asic-runtime-") as directory:
        path = Path(directory) / "scales.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        simulator = AsicSimulator(ScaleTable.load(path))
        # Equal maxima must select the lowest dictionary row, independent of K.
        query = torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16, device=device)
        keys = torch.tensor(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            dtype=torch.bfloat16,
            device=device,
        )
        # Dictionary search deliberately bypasses BF8 scales.
        score, row = bf16_top1(simulator, query, keys)
        if int(row) != 0 or float(score) != 1.0:
            raise AssertionError("BF16 Top-1 tie break is not lowest-index-first")
    print("ASIC runtime verification passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
