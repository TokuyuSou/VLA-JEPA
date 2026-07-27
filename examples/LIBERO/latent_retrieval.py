"""Shared exact-key retrieval with an optional post-hoc latent projection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from examples.LIBERO.embodied_oracle import OracleDictionary, tokenwise_cosine_keys
from examples.LIBERO.latent_compression import (
    BinarySlotKeyStore,
    SlotPCAKeyStore,
    load_key_store,
)


class LatentRetrievalIndex:
    """Search exact demonstration keys without coupling model and retrieval spaces.

    Model tokens may stay in the original VLA space while the retrieval dictionary
    uses a fixed slot-preserving PCA space.  A model trained in the compressed space
    is also accepted, preserving the earlier PCA/PCA path.
    """

    def __init__(
        self,
        dictionary: str | Path | OracleDictionary,
        device: torch.device,
        compressed_keys: str | Path | SlotPCAKeyStore | BinarySlotKeyStore | None = None,
        load_batch_size: int = 1024,
    ) -> None:
        self.dictionary = (
            dictionary
            if isinstance(dictionary, OracleDictionary)
            else OracleDictionary.load(dictionary)
        )
        self.dictionary.validate_key_norms()
        self.device = device
        self.key_store = (
            compressed_keys
            if isinstance(compressed_keys, (SlotPCAKeyStore, BinarySlotKeyStore))
            else load_key_store(compressed_keys)
            if compressed_keys is not None
            else None
        )
        if self.key_store is not None:
            self.key_store.validate_source(self.dictionary)
            self.key_store.validate_key_norms()

        if load_batch_size <= 0:
            raise ValueError("load_batch_size must be positive")
        if self.key_store is not None:
            self.keys = self.key_store.build_database(device, load_batch_size)
        else:
            stored_keys = self.dictionary.keys
            flat_dim = int(np.prod(stored_keys.shape[1:]))
            self.keys = torch.empty(
                (len(stored_keys), flat_dim), dtype=torch.float32, device=device
            )
            for start in range(0, len(stored_keys), load_batch_size):
                stop = min(start + load_batch_size, len(stored_keys))
                host_keys = np.array(
                    stored_keys[start:stop], dtype=np.float32, copy=True
                ).reshape(stop - start, flat_dim)
                self.keys[start:stop].copy_(torch.from_numpy(host_keys).to(device))

    @property
    def source_latent_shape(self) -> tuple[int, int]:
        return tuple(int(value) for value in self.dictionary.keys.shape[1:])

    @property
    def retrieval_latent_shape(self) -> tuple[int, int]:
        if self.key_store is not None:
            return self.key_store.latent_shape
        return self.source_latent_shape

    @property
    def retrieval_key_space(self) -> str:
        return "fixed_slot_pca" if self.key_store is not None else "full_vla_tokens"

    @property
    def retrieval_quantization(self) -> str:
        return self.key_store.quantization if self.key_store is not None else "float16"

    def token_space(self, latent_shape: tuple[int, int]) -> str:
        """Identify a model's token space and reject incompatible checkpoints."""

        shape = tuple(int(value) for value in latent_shape)
        source_match = shape == self.source_latent_shape
        retrieval_match = shape == self.retrieval_latent_shape
        if source_match:
            return "source"
        if retrieval_match:
            return "retrieval"
        raise ValueError(
            f"latent shape {shape} matches neither source {self.source_latent_shape} "
            f"nor retrieval {self.retrieval_latent_shape}"
        )

    def to_retrieval_space(self, tokens: np.ndarray) -> np.ndarray:
        """Return unit-slot tokens in the dictionary's retrieval space."""

        value = np.asarray(tokens, dtype=np.float32)
        if value.ndim != 3:
            raise ValueError(f"tokens must be [batch, slots, dim], got {value.shape}")
        token_space = self.token_space(tuple(value.shape[1:]))
        if self.key_store is not None and token_space == "source":
            return self.key_store.transform(value)
        # tokenwise_cosine_keys below performs the authoritative normalization.
        return value

    def to_retrieval_tensor(self, tokens: torch.Tensor) -> torch.Tensor:
        """Project a model tensor for retrieval while keeping model state untouched."""

        shape = tuple(int(value) for value in tokens.shape[1:])
        token_space = self.token_space(shape)
        if self.key_store is None or token_space == "retrieval":
            return tokens.to(device=self.device, dtype=torch.float32)
        projected = self.key_store.transform(tokens.detach().float().cpu().numpy())
        return torch.from_numpy(projected).to(self.device)

    def search(self, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Search tokens from either accepted space and return similarity and row."""

        retrieval_tokens = self.to_retrieval_space(tokens)
        query = tokenwise_cosine_keys(retrieval_tokens).astype(np.float32)
        query_tensor = torch.from_numpy(query.reshape(len(query), -1)).to(self.device)
        with torch.inference_mode():
            if self.key_store is not None:
                query_tensor = self.key_store.encode_query(query_tensor)
            similarity, row = (query_tensor.to(self.keys.dtype) @ self.keys.T).max(dim=1)
        return similarity.float().cpu().numpy(), row.cpu().numpy().astype(np.int64)

    def response(self, model_tokens: np.ndarray) -> dict:
        """Build the standard retrieval response while preserving model-space tokens."""

        tokens = np.asarray(model_tokens, dtype=np.float32)
        similarity, rows = self.search(tokens)
        return {
            "retrieved_actions": self.dictionary.actions[rows].copy(),
            "embodied_action_tokens": tokens,
            "retrieval_row": rows,
            "retrieval_similarity": similarity,
            "retrieval_episode": self.dictionary.episode_index[rows].copy(),
            "retrieval_frame": self.dictionary.frame_index[rows].copy(),
        }

    @property
    def metadata(self) -> dict:
        return {
            "source_latent_shape": list(self.source_latent_shape),
            "retrieval_latent_shape": list(self.retrieval_latent_shape),
            "retrieval_key_space": self.retrieval_key_space,
            "retrieval_quantization": self.retrieval_quantization,
            "retrieval_nuisance_whitening": (
                self.key_store.metadata.get("nuisance_whitening")
                if self.key_store is not None
                else None
            ),
            "compressed_keys": (
                str(self.key_store.root) if self.key_store is not None else None
            ),
        }
