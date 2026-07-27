"""OCP-E5M2 operands with an explicit BF16 GEMM reduction tree.

Quantized execution deliberately never calls a GEMM kernel.  Products and every
balanced-tree adder output are rounded to BF16, preventing a hidden FP32
accumulator from entering the numerical model.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F


BF8_DTYPE = torch.float8_e5m2
BF8_MAX = float(torch.finfo(BF8_DTYPE).max)
BF16 = torch.bfloat16

NUMERIC_CONTRACT = {
    "format": "OCP_E5M2",
    "rounding": "round_to_nearest_even",
    "overflow": "saturate_to_max_finite",
    "scaling": "static_per_tensor",
    "product": "BF16",
    "accumulator": "balanced_tree_BF16_every_adder",
    "dictionary_keys": "BF16",
    "top1_tie_break": "lowest_dictionary_index",
}


def _bf16(value: torch.Tensor) -> torch.Tensor:
    return value.to(BF16)


def bf16_sum(value: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Balanced reduction with BF16 rounding after every addition."""

    dim = dim if dim >= 0 else value.ndim + dim
    work = _bf16(value).movedim(dim, -1)
    while work.shape[-1] > 1:
        width = work.shape[-1]
        if width & 1:
            work = torch.cat([work, torch.zeros_like(work[..., :1])], dim=-1)
            width += 1
        work = _bf16(work[..., 0:width:2] + work[..., 1:width:2])
    return work[..., 0]


def bf16_mean(
    value: torch.Tensor, dim: int = -1, keepdim: bool = False
) -> torch.Tensor:
    result = _bf16(
        bf16_sum(value, dim)
        / torch.tensor(value.shape[dim], dtype=BF16, device=value.device)
    )
    return result.unsqueeze(dim) if keepdim else result


def bf16_layer_norm(
    value: torch.Tensor,
    normalized_shape: tuple[int, ...] | list[int] | torch.Size,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    shape = tuple(int(item) for item in normalized_shape)
    if len(shape) != 1 or value.shape[-1] != shape[0]:
        raise NotImplementedError("ASIC runtime supports one-dimensional LayerNorm")
    x = _bf16(value)
    mean = bf16_mean(x, -1, keepdim=True)
    centered = _bf16(x - mean)
    variance = bf16_mean(_bf16(centered * centered), -1, keepdim=True)
    denominator = _bf16(
        torch.sqrt(
            _bf16(variance + torch.tensor(eps, dtype=BF16, device=x.device))
        )
    )
    output = _bf16(centered / denominator)
    if weight is not None:
        output = _bf16(output * _bf16(weight))
    if bias is not None:
        output = _bf16(output + _bf16(bias))
    return output


def bf16_softmax(value: torch.Tensor, dim: int = -1) -> torch.Tensor:
    x = _bf16(value)
    shifted = _bf16(x - x.max(dim=dim, keepdim=True).values)
    exponential = _bf16(torch.exp(shifted))
    return _bf16(exponential / bf16_sum(exponential, dim).unsqueeze(dim))


def bf16_normalize(
    value: torch.Tensor, dim: int = -1, eps: float = 1e-12
) -> torch.Tensor:
    x = _bf16(value)
    norm = _bf16(torch.sqrt(bf16_sum(_bf16(x * x), dim))).unsqueeze(dim)
    floor = torch.tensor(eps, dtype=BF16, device=x.device)
    return _bf16(x / torch.maximum(norm, floor))


def bf16_gelu(value: torch.Tensor) -> torch.Tensor:
    return _bf16(F.gelu(_bf16(value), approximate="none"))


def bf16_matmul(
    left: torch.Tensor, right: torch.Tensor, *, output_chunk: int = 32
) -> torch.Tensor:
    """Matmul with BF16 products and an explicit BF16 K-reduction tree."""

    a, b = _bf16(left), _bf16(right)
    if a.ndim < 2 or b.ndim < 2 or a.shape[-1] != b.shape[-2]:
        raise ValueError(f"incompatible matmul shapes {tuple(a.shape)} and {tuple(b.shape)}")
    batch_shape = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a = a.expand(*batch_shape, *a.shape[-2:])
    b = b.expand(*batch_shape, *b.shape[-2:])
    output = []
    for start in range(0, b.shape[-1], output_chunk):
        stop = min(start + output_chunk, b.shape[-1])
        products = _bf16(a.unsqueeze(-1) * b[..., start:stop].unsqueeze(-3))
        output.append(bf16_sum(products, dim=-2))
    return torch.cat(output, dim=-1)


@dataclass(frozen=True)
class ScaleTable:
    """Validated frozen static scales produced by the offline evaluator."""

    path: Path
    utilization: float
    scales: dict[str, float]

    @classmethod
    def load(cls, path: str | Path) -> "ScaleTable":
        source = Path(path).resolve()
        payload = json.loads(source.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1 or payload.get("format") != "OCP_E5M2":
            raise ValueError(f"unsupported ASIC scale table: {source}")
        if payload.get("granularity") != "static_per_tensor":
            raise ValueError("ASIC runtime requires static per-tensor scales")
        if payload.get("rounding") != "round_to_nearest_even":
            raise ValueError("ASIC runtime requires round-to-nearest-even scales")
        scales = {str(name): float(value) for name, value in payload["scales"].items()}
        if not scales or any(not math.isfinite(value) or value <= 0 for value in scales.values()):
            raise ValueError("ASIC scale table contains a non-positive or non-finite scale")
        return cls(source, float(payload["utilization"]), scales)

    def scale(self, name: str) -> float:
        try:
            return self.scales[name]
        except KeyError as error:
            raise KeyError(f"missing frozen ASIC scale {name!r}") from error

    @property
    def metadata(self) -> dict:
        return {
            **NUMERIC_CONTRACT,
            "scale_table": str(self.path),
            "scale_utilization": self.utilization,
            "scale_tensors": len(self.scales),
        }


class AsicSimulator:
    """Inference-only BF8 operand/BF16 accumulator execution context."""

    def __init__(self, scales: ScaleTable, *, output_chunk: int = 32):
        if output_chunk <= 0:
            raise ValueError("output_chunk must be positive")
        self.scales = scales
        self.output_chunk = int(output_chunk)

    def _operand(self, name: str, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = _bf16(value)
        scale = torch.tensor(self.scales.scale(name), dtype=BF16, device=x.device)
        encoded = (
            _bf16(x / scale)
            .clamp(-BF8_MAX, BF8_MAX)
            .to(BF8_DTYPE)
            .to(BF16)
        )
        return encoded, scale

    def linear(
        self,
        name: str,
        value: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        left, left_scale = self._operand(f"{name}.activation", value)
        right, right_scale = self._operand(f"{name}.weight", weight)
        shape = left.shape
        product = bf16_matmul(
            left.reshape(-1, shape[-1]),
            right.transpose(0, 1),
            output_chunk=self.output_chunk,
        ).reshape(*shape[:-1], weight.shape[0])
        output = _bf16(product * _bf16(left_scale * right_scale))
        return _bf16(output + _bf16(bias)) if bias is not None else output

    def matmul(self, name: str, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        a, a_scale = self._operand(f"{name}.left", left)
        b, b_scale = self._operand(f"{name}.right", right)
        product = bf16_matmul(a, b, output_chunk=self.output_chunk)
        return _bf16(product * _bf16(a_scale * b_scale))

    def patch_conv(self, name: str, image: torch.Tensor, convolution) -> torch.Tensor:
        if tuple(convolution.kernel_size) != tuple(convolution.stride):
            raise ValueError("patch convolution requires non-overlapping patches")
        patches = F.unfold(
            _bf16(image),
            kernel_size=convolution.kernel_size,
            stride=convolution.stride,
            padding=convolution.padding,
            dilation=convolution.dilation,
        ).transpose(1, 2)
        output = self.linear(
            name, patches, convolution.weight.flatten(1), convolution.bias
        )
        side = int(round(math.sqrt(output.shape[1])))
        if side * side != output.shape[1]:
            raise ValueError("patch count is not square")
        return output.transpose(1, 2).reshape(
            len(output), output.shape[-1], side, side
        )

    def bf16_dictionary_matmul(
        self, left: torch.Tensor, right: torch.Tensor
    ) -> torch.Tensor:
        return bf16_matmul(
            _bf16(left), _bf16(right), output_chunk=self.output_chunk
        )
