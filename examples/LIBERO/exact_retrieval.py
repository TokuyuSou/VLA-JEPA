"""Exact leave-one-episode-out retrieval helpers."""

from __future__ import annotations

import numpy as np
import torch

from examples.LIBERO.latent_predictor.data import TransitionCorpus


def load_database(
    corpus: TransitionCorpus, device: torch.device, batch_size: int = 256
) -> torch.Tensor:
    shape = (len(corpus.oracle.keys), int(np.prod(corpus.oracle.keys.shape[1:])))
    database = torch.empty(shape, dtype=torch.float32, device=device)
    for start in range(0, len(database), batch_size):
        stop = min(start + batch_size, len(database))
        values = corpus.oracle.keys[start:stop].astype(np.float32, copy=True)
        database[start:stop].copy_(torch.from_numpy(values.reshape(stop - start, -1)).to(device))
    return database


def retrieve(
    tokens: torch.Tensor,
    query_episode: torch.Tensor,
    database: torch.Tensor,
    database_episode: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = torch.nn.functional.normalize(tokens.float(), dim=-1)
    query = (tokens / np.sqrt(tokens.shape[1])).flatten(1)
    scores = query @ database.T
    scores.masked_fill_(query_episode[:, None] == database_episode[None, :], -torch.inf)
    values, indices = scores.topk(top_k, dim=1, largest=True, sorted=True)
    if not torch.isfinite(values).all():
        raise RuntimeError("retrieval has no cross-episode candidate")
    return indices, values

