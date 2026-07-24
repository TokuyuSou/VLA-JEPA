"""Action-aware retrieval targets and deterministic hard-negative mining."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from examples.LIBERO.latent_predictor.data import TransitionCorpus
from examples.LIBERO.latent_predictor.utils import atomic_write_json


def action_chunk_distance(
    candidate_actions: torch.Tensor,
    target_actions: torch.Tensor,
    action_std: torch.Tensor,
    gripper_weight: float,
) -> torch.Tensor:
    """Huber distance for continuous actions plus discrete gripper mismatch.

    Inputs may have arbitrary broadcastable leading dimensions and must end in
    ``[action_horizon, action_dim]``.
    """

    continuous_error = (
        candidate_actions[..., :6] - target_actions[..., :6]
    ) / action_std[:6]
    continuous = F.smooth_l1_loss(
        continuous_error,
        torch.zeros_like(continuous_error),
        reduction="none",
    ).mean(dim=(-1, -2))
    candidate_gripper = candidate_actions[..., 6] > 0
    target_gripper = target_actions[..., 6] > 0
    gripper = (candidate_gripper != target_gripper).float().mean(dim=-1)
    return continuous + gripper_weight * gripper


def retrieval_scores(
    prediction: torch.Tensor,
    candidate_keys: torch.Tensor,
) -> torch.Tensor:
    """Mean slot cosine against GPU-cached unit-per-slot exact keys.

    The dictionary is normalized once when it is loaded. Training can therefore
    gather candidates on-device without reconstructing or renormalizing them.
    """

    prediction = F.normalize(prediction.float(), dim=-1).to(candidate_keys.dtype)
    return torch.einsum("bsd,bcsd->bc", prediction, candidate_keys) / prediction.shape[1]


def action_rank_distillation(
    prediction: torch.Tensor,
    target_actions: torch.Tensor,
    candidate_keys: torch.Tensor,
    candidate_actions: torch.Tensor,
    action_std: torch.Tensor,
    retrieval_temperature: float,
    action_temperature: float,
    gripper_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Match latent retrieval probabilities to action-distance probabilities."""

    scores = retrieval_scores(prediction, candidate_keys)
    distances = action_chunk_distance(
        candidate_actions.float(),
        target_actions[:, None].float(),
        action_std.float(),
        gripper_weight,
    )
    action_probability = F.softmax(-distances / action_temperature, dim=1).detach()
    retrieval_log_probability = F.log_softmax(
        scores / retrieval_temperature, dim=1
    )
    loss = F.kl_div(
        retrieval_log_probability,
        action_probability,
        reduction="batchmean",
    )
    entropy = -(action_probability * action_probability.clamp_min(1e-12).log()).sum(dim=1)
    selected_distance = distances.gather(1, scores.argmax(dim=1, keepdim=True))[:, 0]
    return loss, {
        "action_teacher_entropy": entropy.mean(),
        "action_best_distance": distances.min(dim=1).values.mean(),
        "action_selected_distance": selected_distance.mean(),
    }


@dataclass(frozen=True)
class ActionRankCandidateIndex:
    """Per-target mined positives/hard negatives plus a random-candidate universe."""

    candidate_rows: np.ndarray
    query_rows: np.ndarray
    action_positive_rows: np.ndarray
    hard_negative_rows: np.ndarray
    row_to_query: np.ndarray

    @classmethod
    def build(
        cls,
        corpus: TransitionCorpus,
        candidate_rows: np.ndarray,
        action_std: np.ndarray,
        device: torch.device,
        action_positives: int,
        hard_negatives: int,
        latent_hard_pool: int,
        mining_batch_size: int,
        gripper_weight: float,
    ) -> "ActionRankCandidateIndex":
        candidate_rows = np.asarray(sorted(set(map(int, candidate_rows))), dtype=np.int64)
        if action_positives <= 0 or hard_negatives <= 0:
            raise ValueError("action positives and hard negatives must be positive")
        if latent_hard_pool < action_positives + hard_negatives:
            raise ValueError("latent hard pool is too small")
        episodes_np = corpus.oracle.episode_index[candidate_rows].astype(np.int64)
        if len(np.unique(episodes_np)) < 2:
            raise ValueError("candidate mining needs at least two episodes")
        actions_np = corpus.oracle.actions[candidate_rows].astype(np.float32, copy=True)
        key_dtype = torch.float16 if device.type == "cuda" else torch.float32
        keys = torch.from_numpy(
            corpus.oracle.keys[candidate_rows].astype(np.float32, copy=True)
        ).reshape(len(candidate_rows), -1).to(device=device, dtype=key_dtype)
        actions = torch.from_numpy(actions_np).to(device)
        episodes = torch.from_numpy(episodes_np).to(device)
        action_std_t = torch.as_tensor(action_std, dtype=torch.float32, device=device)
        positive_parts = []
        hard_parts = []
        for start in range(0, len(candidate_rows), mining_batch_size):
            stop = min(start + mining_batch_size, len(candidate_rows))
            query_keys = keys[start:stop]
            scores = query_keys @ keys.T
            same_episode = episodes[start:stop, None] == episodes[None, :]
            scores.masked_fill_(same_episode, -torch.inf)
            distances = action_chunk_distance(
                actions[None],
                actions[start:stop, None],
                action_std_t,
                gripper_weight,
            )
            distances.masked_fill_(same_episode, torch.inf)

            positive_position = distances.topk(
                action_positives, dim=1, largest=False, sorted=True
            ).indices
            hard_pool_position = scores.topk(
                latent_hard_pool, dim=1, largest=True, sorted=True
            ).indices
            pool_distance = distances.gather(1, hard_pool_position)
            is_positive = (
                hard_pool_position[:, :, None] == positive_position[:, None, :]
            ).any(dim=2)
            pool_distance.masked_fill_(is_positive, -torch.inf)
            hard_choice = pool_distance.topk(
                hard_negatives, dim=1, largest=True, sorted=True
            ).indices
            hard_position = hard_pool_position.gather(1, hard_choice)
            if not torch.isfinite(
                distances.gather(1, positive_position)
            ).all() or not torch.isfinite(
                pool_distance.gather(1, hard_choice)
            ).all():
                raise RuntimeError("candidate mining produced an invalid row")
            positive_parts.append(candidate_rows[positive_position.cpu().numpy()])
            hard_parts.append(candidate_rows[hard_position.cpu().numpy()])

        positives = np.concatenate(positive_parts, axis=0)
        hard = np.concatenate(hard_parts, axis=0)
        row_to_query = np.full(len(corpus.oracle.keys), -1, dtype=np.int64)
        row_to_query[candidate_rows] = np.arange(len(candidate_rows), dtype=np.int64)
        return cls(candidate_rows, candidate_rows.copy(), positives, hard, row_to_query)

    def select(
        self,
        target_rows: np.ndarray,
        target_episode: np.ndarray,
        database_episode: np.ndarray,
        random_count: int,
        rng: np.random.RandomState,
    ) -> np.ndarray:
        """Return unique per-query [positive, hard, random] oracle rows."""

        target_rows = np.asarray(target_rows, dtype=np.int64)
        target_episode = np.asarray(target_episode, dtype=np.int64)
        query_position = self.row_to_query[target_rows]
        if np.any(query_position < 0):
            raise ValueError("a target row is missing from the mined candidate index")
        fixed = np.concatenate(
            [
                self.action_positive_rows[query_position],
                self.hard_negative_rows[query_position],
            ],
            axis=1,
        )
        selected = np.empty((len(target_rows), fixed.shape[1] + random_count), dtype=np.int64)
        selected[:, : fixed.shape[1]] = fixed
        candidate_episode = database_episode[self.candidate_rows]
        for item, episode in enumerate(target_episode):
            valid = self.candidate_rows[candidate_episode != episode]
            valid = valid[~np.isin(valid, fixed[item], assume_unique=False)]
            if len(valid) < random_count:
                raise ValueError("not enough unique cross-episode random candidates")
            selected[item, fixed.shape[1] :] = rng.choice(
                valid, size=random_count, replace=False
            )
        if any(len(np.unique(row)) != selected.shape[1] for row in selected):
            raise RuntimeError("candidate selection contains duplicates")
        if np.any(database_episode[selected] == target_episode[:, None]):
            raise RuntimeError("candidate selection leaked the query episode")
        return selected

    def save(self, root: Path, metadata: dict) -> None:
        root.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            root / "rows.npz",
            candidate_rows=self.candidate_rows,
            query_rows=self.query_rows,
            action_positive_rows=self.action_positive_rows,
            hard_negative_rows=self.hard_negative_rows,
        )
        atomic_write_json(root / "metadata.json", metadata)
