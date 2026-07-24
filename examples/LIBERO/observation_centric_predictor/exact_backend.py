"""Shared metadata contract for single-stage exact backends."""

from __future__ import annotations


EXACT_BACKENDS = ("vla_action_head", "token_retrieval")
EXACT_DIT_CONTRACT = {
    "vla_jepa_full_action_head": "called",
    "exact_vla_embodied_tokens_top1": "not_called",
    "exact_vla_tokens_learned_bottleneck_top1": "not_called",
}


def validate_exact_backend_metadata(metadata: dict) -> str:
    """Validate exact/local DiT declarations and return the exact backend name."""

    exact_backend = metadata.get("exact_backend", metadata.get("cloud_backend"))
    expected_dit = EXACT_DIT_CONTRACT.get(exact_backend)
    if expected_dit is None:
        raise ValueError(f"unsupported exact backend: {exact_backend!r}")
    declared_dit = metadata.get("exact_flow_matching_dit")
    if declared_dit is None:
        # Compatibility with pre-option token-retrieval servers.
        declared_dit = (
            "not_called"
            if metadata.get("flow_matching_dit") == "never_called"
            else None
        )
    if declared_dit != expected_dit:
        raise ValueError(
            f"exact backend {exact_backend!r} requires DiT={expected_dit!r}, "
            f"server declares {declared_dit!r}"
        )
    if metadata.get("local_flow_matching_dit", "not_called") != "not_called":
        raise ValueError("local backend must not call the Flow-matching DiT")
    return exact_backend
