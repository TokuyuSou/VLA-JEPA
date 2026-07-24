"""Paired ``t -> t+7`` data built without modifying the exact oracle."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from examples.LIBERO.embodied_oracle import OracleDictionary


FEATURES_FILE = "visual_tokens.npy"
ROWS_FILE = "rows.npz"
FEATURE_METADATA_FILE = "metadata.json"
ANGLE = slice(3, 6)


def axis_angle_antipodal(rotation: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(rotation, axis=-1, keepdims=True)
    return np.where(
        norm > 1e-8,
        rotation * (1.0 - 2.0 * np.pi / np.maximum(norm, 1e-8)),
        rotation,
    )


def state_delta(after: np.ndarray, before: np.ndarray) -> np.ndarray:
    """State difference with a conservative axis-angle double-cover guard."""

    delta = (after - before).astype(np.float32)
    raw = delta[..., ANGLE]
    alternative = (axis_angle_antipodal(after[..., ANGLE]) - before[..., ANGLE]).astype(np.float32)
    use_alternative = np.linalg.norm(alternative, axis=-1) < np.linalg.norm(raw, axis=-1)
    delta[..., ANGLE] = np.where(use_alternative[..., None], alternative, raw)
    return delta


@dataclass(frozen=True)
class FeatureStore:
    root: Path
    metadata: dict
    source_rows: np.ndarray
    visual_tokens: np.ndarray

    @classmethod
    def load(cls, root: str | Path) -> "FeatureStore":
        root = Path(root).resolve()
        metadata = json.loads((root / FEATURE_METADATA_FILE).read_text(encoding="utf-8"))
        if metadata.get("purpose") != "vla_jepa_latent_predictor_visual_features":
            raise ValueError(f"unrecognized feature cache: {root}")
        if metadata.get("status") != "complete":
            raise ValueError(f"feature cache is not complete: {metadata.get('status')!r}")
        with np.load(root / ROWS_FILE, allow_pickle=False) as rows:
            source_rows = rows["source_rows"].astype(np.int64, copy=True)
        visual_tokens = np.load(root / FEATURES_FILE, mmap_mode="r", allow_pickle=False)
        expected = (
            len(source_rows),
            int(metadata["vision_tokens"]),
            int(metadata["vision_dim"]),
        )
        if visual_tokens.shape != expected or visual_tokens.dtype != np.float16:
            raise ValueError(
                f"visual feature array is {visual_tokens.shape}/{visual_tokens.dtype}, expected {expected}/float16"
            )
        if len(np.unique(source_rows)) != len(source_rows):
            raise ValueError("feature source_rows contain duplicates")
        return cls(root, metadata, source_rows, visual_tokens)


class TransitionCorpus:
    """Oracle arrays plus an independently stored, row-indexed visual cache."""

    def __init__(self, oracle_root: str | Path, feature_root: str | Path):
        self.oracle = OracleDictionary.load(oracle_root)
        self.features = FeatureStore.load(feature_root)
        self.oracle.validate_key_norms()
        metadata = self.features.metadata
        if int(metadata["action_horizon"]) != int(self.oracle.metadata["action_horizon"]):
            raise ValueError("feature/oracle action horizons differ")
        if list(metadata["latent_shape"]) != list(self.oracle.keys.shape[1:]):
            raise ValueError("feature/oracle latent shapes differ")
        if np.any(self.features.source_rows < 0) or np.any(self.features.source_rows >= len(self.oracle.keys)):
            raise ValueError("feature source row is outside the oracle")
        self.oracle_to_feature = {
            int(oracle_row): int(feature_row)
            for feature_row, oracle_row in enumerate(self.features.source_rows)
        }
        self.episode_frame_to_oracle = {
            (int(episode), int(frame)): int(row)
            for row, (episode, frame) in enumerate(
                zip(self.oracle.episode_index, self.oracle.frame_index)
            )
        }
        tasks = sorted({int(self.oracle.task_index[row]) for row in self.features.source_rows})
        self.task_to_local = {task: local for local, task in enumerate(tasks)}
        self.action_horizon = int(self.oracle.metadata["action_horizon"])

    @property
    def latent_shape(self) -> tuple[int, int]:
        return tuple(int(value) for value in self.oracle.keys.shape[1:])

    @property
    def vision_shape(self) -> tuple[int, int]:
        return tuple(int(value) for value in self.features.visual_tokens.shape[1:])

    def chain_rows(self, start_oracle_row: int, rollout_steps: int) -> list[int]:
        episode = int(self.oracle.episode_index[start_oracle_row])
        frame = int(self.oracle.frame_index[start_oracle_row])
        rows = []
        for offset in range(rollout_steps + 1):
            key = (episode, frame + offset * self.action_horizon)
            if key not in self.episode_frame_to_oracle:
                return []
            row = self.episode_frame_to_oracle[key]
            if row not in self.oracle_to_feature:
                return []
            rows.append(row)
        return rows

    def valid_starts(self, rollout_steps: int) -> np.ndarray:
        starts = [
            int(row)
            for row in self.features.source_rows
            if self.chain_rows(int(row), rollout_steps)
        ]
        if not starts:
            raise ValueError(f"no feature rows form a {rollout_steps}-step transition chain")
        return np.asarray(starts, dtype=np.int64)

    def split_starts(
        self,
        rollout_steps: int,
        seed: int,
        val_fraction: float = 0.15,
        test_fraction: float = 0.15,
    ) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
        starts = self.valid_starts(rollout_steps)
        episodes = np.unique(self.oracle.episode_index[starts]).astype(np.int64)
        if len(episodes) < 3:
            raise ValueError("episode-wise train/val/test splitting needs at least three episodes")
        rng = np.random.RandomState(seed)
        shuffled = episodes.copy()
        rng.shuffle(shuffled)
        n_test = max(1, int(round(len(shuffled) * test_fraction)))
        n_val = max(1, int(round(len(shuffled) * val_fraction)))
        if n_test + n_val >= len(shuffled):
            n_test = n_val = 1
        episode_split = {
            "test": sorted(int(value) for value in shuffled[:n_test]),
            "val": sorted(int(value) for value in shuffled[n_test : n_test + n_val]),
            "train": sorted(int(value) for value in shuffled[n_test + n_val :]),
        }
        split = {}
        start_episodes = self.oracle.episode_index[starts]
        for name, values in episode_split.items():
            split[name] = starts[np.isin(start_episodes, np.asarray(values))]
            if not len(split[name]):
                raise ValueError(f"split {name} has no transition chains")
        return split, episode_split

    def candidate_rows(self, starts: np.ndarray, rollout_steps: int) -> np.ndarray:
        rows = set()
        for start in starts:
            rows.update(self.chain_rows(int(start), rollout_steps)[1:])
        return np.asarray(sorted(rows), dtype=np.int64)

    def unit_tokens(self, oracle_rows: np.ndarray | list[int]) -> np.ndarray:
        # Oracle keys are unit per slot and then divided by sqrt(slot count).
        return (
            self.oracle.keys[np.asarray(oracle_rows)].astype(np.float32, copy=True)
            * np.sqrt(self.oracle.keys.shape[1])
        )

    def visual(self, oracle_rows: list[int] | np.ndarray) -> np.ndarray:
        feature_rows = [self.oracle_to_feature[int(row)] for row in oracle_rows]
        return self.features.visual_tokens[feature_rows].astype(np.float32, copy=True)

    def summary(
        self,
        rollout_steps: int,
        split: dict[str, np.ndarray],
        episode_split: dict[str, list[int]],
    ) -> dict:
        return {
            "oracle": str(self.oracle.root),
            "features": str(self.features.root),
            "anchors_with_visual_features": int(len(self.features.source_rows)),
            "rollout_steps": int(rollout_steps),
            "action_horizon": self.action_horizon,
            "latent_shape": list(self.latent_shape),
            "vision_shape": list(self.vision_shape),
            "tasks": self.task_to_local,
            "split_chains": {name: int(len(rows)) for name, rows in split.items()},
            "split_episodes": episode_split,
        }


class TransitionDataset(Dataset):
    """Return short chains so recurrent prediction is trained and evaluated explicitly."""

    def __init__(self, corpus: TransitionCorpus, starts: np.ndarray, rollout_steps: int):
        self.corpus = corpus
        self.starts = np.asarray(starts, dtype=np.int64)
        self.rollout_steps = int(rollout_steps)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rows = self.corpus.chain_rows(int(self.starts[index]), self.rollout_steps)
        states = self.corpus.oracle.states[rows].astype(np.float32, copy=True)
        deltas = state_delta(states[1:], states[:-1])
        task = int(self.corpus.oracle.task_index[rows[0]])
        return {
            "oracle_rows": torch.as_tensor(rows, dtype=torch.long),
            "tokens": torch.from_numpy(self.corpus.unit_tokens(rows)),
            "vision": torch.from_numpy(self.corpus.visual(rows)),
            "actions": torch.from_numpy(
                self.corpus.oracle.actions[rows[:-1]].astype(np.float32, copy=True)
            ),
            # The action chunk associated with each next-latent target. This is
            # distinct from ``actions``, which contains the chunk executed to
            # reach that target state.
            "target_actions": torch.from_numpy(
                self.corpus.oracle.actions[rows[1:]].astype(np.float32, copy=True)
            ),
            "states": torch.from_numpy(states),
            "delta_states": torch.from_numpy(deltas),
            "episode": torch.tensor(int(self.corpus.oracle.episode_index[rows[0]]), dtype=torch.long),
            "task_id": torch.tensor(self.corpus.task_to_local[task], dtype=torch.long),
        }


def normalization_statistics(
    corpus: TransitionCorpus,
    starts: np.ndarray,
    rollout_steps: int,
) -> dict[str, list[float]]:
    action_rows = []
    state_rows = []
    delta_rows = []
    for start in starts:
        rows = corpus.chain_rows(int(start), rollout_steps)
        action_rows.extend(rows[:-1])
        state_rows.extend(rows)
        states = corpus.oracle.states[rows].astype(np.float32)
        delta_rows.append(state_delta(states[1:], states[:-1]))
    actions = corpus.oracle.actions[np.asarray(action_rows)].reshape(-1, corpus.oracle.actions.shape[-1])
    states = corpus.oracle.states[np.asarray(state_rows)]
    deltas = np.concatenate(delta_rows, axis=0)

    def values(array: np.ndarray) -> tuple[list[float], list[float]]:
        mean = array.mean(axis=0).astype(np.float32)
        std = array.std(axis=0).astype(np.float32)
        std = np.maximum(std, 1e-6)
        return mean.tolist(), std.tolist()

    action_mean, action_std = values(actions)
    state_mean, state_std = values(states)
    delta_mean, delta_std = values(deltas)
    return {
        "action_mean": action_mean,
        "action_std": action_std,
        "state_mean": state_mean,
        "state_std": state_std,
        "delta_state_mean": delta_mean,
        "delta_state_std": delta_std,
    }
