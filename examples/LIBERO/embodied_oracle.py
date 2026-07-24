"""Shared storage and metric helpers for the exact VLA latent offline oracle."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


KEYS_FILE = "keys.npy"
ANCHORS_FILE = "anchors.npz"
METADATA_FILE = "metadata.json"


def tokenwise_cosine_keys(tokens: np.ndarray) -> np.ndarray:
    """Normalize each embodied token and preserve all token slots.

    The returned flattened vector has unit norm in float32 before its final
    float16 storage conversion. Its dot product is the mean cosine similarity
    across token slots.
    """

    value = np.asarray(tokens, dtype=np.float32)
    if value.ndim != 3:
        raise ValueError(f"tokens must be [batch, slots, dim], got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("tokens contain non-finite values")
    norm = np.linalg.norm(value, axis=-1, keepdims=True)
    if np.any(norm <= 1e-12):
        raise ValueError("tokens contain a zero-norm slot")
    value = value / norm
    value = value / np.sqrt(value.shape[1])
    return value.astype(np.float16)


@dataclass(frozen=True)
class OracleDictionary:
    root: Path
    metadata: dict
    keys: np.ndarray
    actions: np.ndarray
    states: np.ndarray
    episode_index: np.ndarray
    frame_index: np.ndarray
    episode_length: np.ndarray
    task_index: np.ndarray

    @classmethod
    def load(cls, root: str | Path) -> "OracleDictionary":
        root = Path(root)
        metadata = json.loads((root / METADATA_FILE).read_text(encoding="utf-8"))
        if metadata.get("status") != "complete":
            raise ValueError(f"dictionary is not complete: status={metadata.get('status')!r}")

        keys = np.load(root / KEYS_FILE, mmap_mode="r", allow_pickle=False)
        with np.load(root / ANCHORS_FILE, allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}

        required = {
            "actions",
            "states",
            "episode_index",
            "frame_index",
            "episode_length",
            "task_index",
        }
        missing = required - arrays.keys()
        if missing:
            raise ValueError(f"missing anchor arrays: {sorted(missing)}")

        count = len(arrays["actions"])
        if keys.ndim != 3 or keys.shape[0] != count:
            raise ValueError(f"keys must be [anchors, slots, dim], got {keys.shape}")
        if keys.dtype != np.float16:
            raise ValueError(f"keys must be float16, got {keys.dtype}")
        if arrays["actions"].shape != (count, metadata["action_horizon"], 7):
            raise ValueError(f"unexpected actions shape: {arrays['actions'].shape}")
        if arrays["states"].shape != (count, 8):
            raise ValueError(f"unexpected states shape: {arrays['states'].shape}")
        for name in ("episode_index", "frame_index", "episode_length", "task_index"):
            if arrays[name].shape != (count,):
                raise ValueError(f"unexpected {name} shape: {arrays[name].shape}")
        if count != metadata.get("anchors"):
            raise ValueError(f"anchor count {count} != metadata {metadata.get('anchors')}")

        return cls(root=root, metadata=metadata, keys=keys, **arrays)

    def validate_key_norms(self, batch: int = 256, tolerance: float = 2e-3) -> None:
        """Check the disk-backed key matrix without materializing it all at once."""

        for start in range(0, len(self.keys), batch):
            flat = self.keys[start : start + batch].astype(np.float32).reshape(-1, np.prod(self.keys.shape[1:]))
            norm = np.linalg.norm(flat, axis=1)
            if not np.isfinite(norm).all():
                raise ValueError(f"non-finite key norm in rows {start}:{start + len(norm)}")
            if np.max(np.abs(norm - 1.0)) > tolerance:
                raise ValueError(
                    f"key norm outside tolerance in rows {start}:{start + len(norm)}: "
                    f"min={norm.min():.6f} max={norm.max():.6f}"
                )


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
