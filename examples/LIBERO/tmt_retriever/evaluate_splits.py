"""Cross-episode train/val/test retrieval ladder for a trained TMT checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from examples.LIBERO.latent_predictor.utils import atomic_write_json

from .config import ModelConfig
from .data import TMTCorpus
from .model import TMTEncoder
from .training import TensorStore, n1_candidates


def _load_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def retrieval_ladder(
    corpus: TMTCorpus,
    query_rows: np.ndarray,
    key_rows: np.ndarray,
    query_embedding: np.ndarray,
    key_embedding: np.ndarray,
    action_std: np.ndarray,
    exclude_same_episode: bool,
) -> dict[str, float | int]:
    """All metrics use the same key set; train queries exclude their whole episode."""

    excluded = (
        corpus.episode[query_rows, None] == corpus.episode[None, key_rows]
        if exclude_same_episode
        else np.zeros((len(query_rows), len(key_rows)), dtype=bool)
    )
    if np.any(excluded.all(1)):
        raise ValueError("at least one query has no allowed cross-episode key")

    embedding_distance = torch.cdist(
        torch.from_numpy(query_embedding), torch.from_numpy(key_embedding)
    )
    embedding_distance.masked_fill_(torch.from_numpy(excluded), float("inf"))
    nearest = embedding_distance.topk(min(5, len(key_rows)), largest=False).indices.numpy()
    values = corpus.target_actions[key_rows]
    targets = corpus.target_actions[query_rows]
    tmt1_actions = values[nearest[:, 0]]
    tmt5_actions = values[nearest[:, :5]].mean(1)

    def zrmse(actions: np.ndarray) -> np.ndarray:
        return np.sqrt((((actions - targets) / action_std) ** 2).mean(axis=(1, 2)))

    scale = np.tile(action_std, targets.shape[1]).astype(np.float32)
    action_distance = torch.cdist(
        torch.from_numpy(targets.reshape(len(targets), -1) / scale),
        torch.from_numpy(values.reshape(len(values), -1) / scale),
    ).numpy() / np.sqrt(targets.shape[1] * targets.shape[2])
    action_distance[excluded] = np.inf

    state_rows = n1_candidates(corpus, query_rows, key_rows, 1)[:, 0]
    key_position = {int(row): index for index, row in enumerate(key_rows)}
    state_column = np.asarray([key_position[int(row)] for row in state_rows])
    state = action_distance[np.arange(len(query_rows)), state_column]

    rng = np.random.RandomState(0)
    random_column = np.empty(len(query_rows), dtype=np.int64)
    for index in range(len(query_rows)):
        allowed = np.flatnonzero(~excluded[index])
        random_column[index] = allowed[rng.randint(len(allowed))]
    random = action_distance[np.arange(len(query_rows)), random_column]
    oracle = action_distance.min(1)
    tmt1 = zrmse(tmt1_actions)
    tmt5 = zrmse(tmt5_actions)
    return {
        "queries": len(query_rows),
        "keys": len(key_rows),
        "random_rmse1": float(random.mean()),
        "state_rmse1": float(state.mean()),
        "tmt_rmse1": float(tmt1.mean()),
        "tmt_rmse5": float(tmt5.mean()),
        "oracle_rmse1": float(oracle.mean()),
        "tmt_oracle_gap": float(tmt1.mean() - oracle.mean()),
    }


def embed_and_score(
    model: TMTEncoder,
    store: TensorStore,
    corpus: TMTCorpus,
    train_rows: np.ndarray,
    val_rows: np.ndarray,
    action_std: np.ndarray,
) -> dict:
    train_keys = store.embed(model, train_rows, key=True)
    train_query = store.embed(model, train_rows, key=False)
    val_query = store.embed(model, val_rows, key=False)
    train = retrieval_ladder(
        corpus,
        train_rows,
        train_rows,
        train_query,
        train_keys,
        action_std,
        exclude_same_episode=True,
    )
    val = retrieval_ladder(
        corpus,
        val_rows,
        train_rows,
        val_query,
        train_keys,
        action_std,
        exclude_same_episode=False,
    )
    gaps = {
        name: float(val[name] - train[name])
        for name in (
            "random_rmse1",
            "state_rmse1",
            "tmt_rmse1",
            "tmt_rmse5",
            "oracle_rmse1",
        )
    }
    return {"train_cross_episode": train, "validation": val, "val_minus_train": gaps}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    checkpoint = _load_checkpoint(args.checkpoint)
    if checkpoint.get("purpose") != "vla_jepa_tmt_h7_retriever":
        raise ValueError("checkpoint is not an H=7 TMT retriever")
    corpus = TMTCorpus.load(args.cache)
    split, episode_groups = corpus.split(int(checkpoint["run_config"]["seed"]))
    train_rows = np.flatnonzero(split == 0)
    val_rows = np.flatnonzero(split == 1)
    stats = corpus.statistics(train_rows)
    device = torch.device(args.device)
    model = TMTEncoder(ModelConfig.from_dict(checkpoint["model_config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    store = TensorStore(corpus, device)

    learned_weight = float(torch.sigmoid(model.weight_logit.detach()))
    learned = embed_and_score(
        model, store, corpus, train_rows, val_rows, stats["action_std"]
    )
    model.set_deployment_weight(0.5)
    deployment = embed_and_score(
        model, store, corpus, train_rows, val_rows, stats["action_std"]
    )
    result = {
        "schema_version": 1,
        "checkpoint": str(args.checkpoint.resolve()),
        "best_epoch": int(checkpoint["best_epoch"]),
        "episode_splits": episode_groups,
        "same_episode_keys_excluded_for_train": True,
        "learned_weight": {"weight": learned_weight, **learned},
        "deployment_weight": {"weight": 0.5, **deployment},
    }
    atomic_write_json(args.output, result)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
