"""Fixed, slot-preserving PCA artifacts shared by LIBERO latent policies."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from examples.LIBERO.embodied_oracle import KEYS_FILE, OracleDictionary


PCA_FILE = "pca.npz"
METADATA_FILE = "metadata.json"
PURPOSE = "vla_jepa_slot_preserving_pca_keys"


def _unit_slots(tokens: np.ndarray) -> np.ndarray:
    value = np.asarray(tokens, dtype=np.float32)
    if value.ndim != 3:
        raise ValueError(f"tokens must be [batch, slots, dim], got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("tokens contain non-finite values")
    norm = np.linalg.norm(value, axis=-1, keepdims=True)
    if np.any(norm <= 1e-12):
        raise ValueError("tokens contain a zero-norm slot")
    return value / norm


@dataclass(frozen=True)
class SlotPCAKeyStore:
    """Disk-backed compressed keys and their fixed slotwise projection."""

    root: Path
    metadata: dict
    keys: np.ndarray
    slot_mean: np.ndarray
    components: np.ndarray

    @classmethod
    def load(cls, root: str | Path) -> "SlotPCAKeyStore":
        root = Path(root).resolve()
        metadata = json.loads((root / METADATA_FILE).read_text(encoding="utf-8"))
        if metadata.get("purpose") != PURPOSE or metadata.get("status") != "complete":
            raise ValueError(f"unrecognized or incomplete PCA key store: {root}")
        keys = np.load(root / KEYS_FILE, mmap_mode="r", allow_pickle=False)
        with np.load(root / PCA_FILE, allow_pickle=False) as values:
            slot_mean = values["slot_mean"].astype(np.float32, copy=True)
            components = values["components"].astype(np.float32, copy=True)
        source_shape = tuple(int(value) for value in metadata["source_latent_shape"])
        output_shape = tuple(int(value) for value in metadata["latent_shape"])
        expected = (int(metadata["anchors"]), *output_shape)
        if keys.shape != expected or keys.dtype != np.float16:
            raise ValueError(
                f"compressed keys are {keys.shape}/{keys.dtype}, expected {expected}/float16"
            )
        if slot_mean.shape != source_shape:
            raise ValueError(f"slot_mean is {slot_mean.shape}, expected {source_shape}")
        if components.shape != (source_shape[1], output_shape[1]):
            raise ValueError(
                f"components are {components.shape}, expected "
                f"{(source_shape[1], output_shape[1])}"
            )
        if output_shape[0] != source_shape[0]:
            raise ValueError("PCA key store changed the number of latent slots")
        return cls(root, metadata, keys, slot_mean, components)

    @property
    def latent_shape(self) -> tuple[int, int]:
        return tuple(int(value) for value in self.keys.shape[1:])

    def validate_source(self, dictionary: OracleDictionary) -> None:
        expected_shape = tuple(int(value) for value in self.metadata["source_latent_shape"])
        if len(dictionary.keys) != len(self.keys):
            raise ValueError("PCA key store and dictionary have different anchor counts")
        if tuple(dictionary.keys.shape[1:]) != expected_shape:
            raise ValueError("PCA key store and dictionary have different source latent shapes")
        expected_instruction = self.metadata.get("instruction")
        if expected_instruction and dictionary.metadata.get("instruction") != expected_instruction:
            raise ValueError("PCA key store and dictionary have different instructions")

    def transform(self, tokens: np.ndarray) -> np.ndarray:
        """Project full VLA tokens and return unit-normalized compressed slots."""

        value = _unit_slots(tokens)
        expected = tuple(int(item) for item in self.metadata["source_latent_shape"])
        if tuple(value.shape[1:]) != expected:
            raise ValueError(f"source tokens are {value.shape[1:]}, expected {expected}")
        projected = np.einsum(
            "bsd,dk->bsk", value - self.slot_mean[None], self.components, optimize=True
        )
        return _unit_slots(projected)

    def unit_tokens(self, rows: np.ndarray | list[int]) -> np.ndarray:
        return (
            self.keys[np.asarray(rows)].astype(np.float32, copy=True)
            * np.sqrt(self.keys.shape[1])
        )

    def validate_key_norms(self, batch_size: int = 512, tolerance: float = 3e-3) -> None:
        for start in range(0, len(self.keys), batch_size):
            value = self.keys[start : start + batch_size].astype(np.float32)
            norm = np.linalg.norm(value.reshape(len(value), -1), axis=1)
            if not np.isfinite(norm).all() or np.max(np.abs(norm - 1.0)) > tolerance:
                raise ValueError(
                    f"invalid compressed key norms at rows {start}:{start + len(value)}; "
                    f"range={norm.min():.6f}..{norm.max():.6f}"
                )


def load_key_database(
    key_store: SlotPCAKeyStore, device: torch.device, batch_size: int = 1024
) -> torch.Tensor:
    """Materialize flattened compressed keys on the retrieval device in float32."""

    shape = (len(key_store.keys), int(np.prod(key_store.keys.shape[1:])))
    database = torch.empty(shape, dtype=torch.float32, device=device)
    for start in range(0, len(key_store.keys), batch_size):
        value = np.array(
            key_store.keys[start : start + batch_size], dtype=np.float32, copy=True
        ).reshape(-1, shape[1])
        database[start : start + len(value)].copy_(torch.from_numpy(value).to(device))
    return database
