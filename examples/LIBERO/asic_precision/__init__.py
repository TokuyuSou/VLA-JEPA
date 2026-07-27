"""Runtime numerical model for the BF8/BF16 local-policy ASIC."""

from .numeric import AsicSimulator, ScaleTable

LOCAL_PRECISIONS = ("reference", "asic_bf8_bf16")

__all__ = ["AsicSimulator", "ScaleTable", "LOCAL_PRECISIONS"]
