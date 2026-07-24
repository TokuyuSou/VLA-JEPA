"""Manifest-backed, task-balanced views over existing transition caches."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset, Sampler

from examples.LIBERO.latent_predictor.data import (
    TransitionCorpus,
    TransitionDataset,
    state_delta,
)


@dataclass(frozen=True)
class TaskCorpus:
    task_id: int
    instruction: str
    corpus: TransitionCorpus
    oracle_path: Path
    features_path: Path


class CanonicalTaskDataset(Dataset):
    """A single-task chain dataset with a stable suite-level task id."""

    def __init__(self, task: TaskCorpus, starts: np.ndarray, rollout_steps: int):
        self.task = task
        self.dataset = TransitionDataset(task.corpus, starts, rollout_steps)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        result = self.dataset[index]
        result["task_id"] = torch.tensor(self.task.task_id, dtype=torch.long)
        return result


class TaskBalancedBatchSampler(Sampler):
    """Round-robin equal numbers of shuffled batches from every task."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int):
        if not lengths or min(lengths) <= 0 or batch_size <= 0:
            raise ValueError("task lengths and batch size must be positive")
        self.lengths = [int(value) for value in lengths]
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        self.offsets = np.cumsum([0, *self.lengths[:-1]]).astype(np.int64)
        self.batches_per_task = math.ceil(max(self.lengths) / self.batch_size)

    def __len__(self) -> int:
        return len(self.lengths) * self.batches_per_task

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        self.epoch += 1
        required = self.batches_per_task * self.batch_size
        task_indices = []
        for length, offset in zip(self.lengths, self.offsets):
            chunks = []
            while sum(len(chunk) for chunk in chunks) < required:
                chunks.append(rng.permutation(length))
            values = np.concatenate(chunks)[:required] + offset
            task_indices.append(values.reshape(self.batches_per_task, self.batch_size))
        for batch_index in range(self.batches_per_task):
            for task_index in rng.permutation(len(self.lengths)):
                yield task_indices[int(task_index)][batch_index].tolist()


class MultiTaskCorpora:
    """Validated collection of independent task caches without copying arrays."""

    def __init__(self, manifest_path: str | Path, data_root: str | Path):
        self.manifest_path = Path(manifest_path).resolve()
        self.data_root = Path(data_root).resolve()
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1:
            raise ValueError("unsupported multi-task manifest schema")
        entries = sorted(manifest["tasks"], key=lambda value: int(value["task_id"]))
        ids = [int(value["task_id"]) for value in entries]
        if ids != list(range(len(ids))):
            raise ValueError(f"task ids must be contiguous from zero: {ids}")
        self.tasks = []
        for entry in entries:
            oracle = (self.data_root / entry["oracle"]).resolve()
            features = (self.data_root / entry["features"]).resolve()
            corpus = TransitionCorpus(oracle, features)
            instruction = str(entry["instruction"])
            if corpus.oracle.metadata.get("instruction") != instruction:
                raise ValueError(f"oracle instruction mismatch for task {entry['task_id']}")
            expected_dataset_id = entry.get("dataset_task_index")
            if expected_dataset_id is not None and int(corpus.oracle.metadata["task_index"]) != int(expected_dataset_id):
                raise ValueError(f"dataset task index mismatch for task {entry['task_id']}")
            self.tasks.append(TaskCorpus(int(entry["task_id"]), instruction, corpus, oracle, features))
        first = self.tasks[0].corpus
        signature = (first.latent_shape, first.vision_shape, first.action_horizon,
                     first.oracle.actions.shape[-1], first.oracle.states.shape[-1])
        for task in self.tasks[1:]:
            other = task.corpus
            if (other.latent_shape, other.vision_shape, other.action_horizon,
                other.oracle.actions.shape[-1], other.oracle.states.shape[-1]) != signature:
                raise ValueError("multi-task cache shapes differ")
        self.latent_shape, self.vision_shape, self.action_horizon, self.action_dim, self.state_dim = signature
        self.manifest = manifest

    def splits(self, rollout_steps: int, seed: int):
        split_by_task = {}
        episodes = {}
        for task in self.tasks:
            split, episode_split = task.corpus.split_starts(rollout_steps, seed + 1009 * task.task_id)
            split_by_task[task.task_id] = split
            episodes[str(task.task_id)] = episode_split
        return split_by_task, episodes

    def datasets(self, split_by_task, name: str, rollout_steps: int):
        return [CanonicalTaskDataset(task, split_by_task[task.task_id][name], rollout_steps) for task in self.tasks]

    def normalization(self, split_by_task, rollout_steps: int) -> dict[str, list[float]]:
        action_values, state_values, delta_values = [], [], []
        for task in self.tasks:
            corpus = task.corpus
            action_rows, state_rows = [], []
            for start in split_by_task[task.task_id]["train"]:
                rows = corpus.chain_rows(int(start), rollout_steps)
                action_rows.extend(rows[:-1]); state_rows.extend(rows)
                states = corpus.oracle.states[rows].astype(np.float32)
                delta_values.append(state_delta(states[1:], states[:-1]))
            action_values.append(corpus.oracle.actions[np.asarray(action_rows)].reshape(-1, self.action_dim))
            state_values.append(corpus.oracle.states[np.asarray(state_rows)])
        def stats(parts):
            values = np.concatenate(parts).astype(np.float32)
            return values.mean(0).tolist(), np.maximum(values.std(0), 1e-6).tolist()
        action_mean, action_std = stats(action_values)
        state_mean, state_std = stats(state_values)
        delta_mean, delta_std = stats(delta_values)
        return {"action_mean": action_mean, "action_std": action_std,
                "state_mean": state_mean, "state_std": state_std,
                "delta_state_mean": delta_mean, "delta_state_std": delta_std}

    def summary(self, split_by_task, episode_splits, rollout_steps: int) -> dict:
        return {
            "manifest": str(self.manifest_path), "data_root": str(self.data_root),
            "rollout_steps": rollout_steps, "num_tasks": len(self.tasks),
            "tasks": [{"task_id": task.task_id, "instruction": task.instruction,
                       "oracle": str(task.oracle_path), "features": str(task.features_path),
                       "anchors": len(task.corpus.features.source_rows),
                       "split_chains": {name: len(split_by_task[task.task_id][name]) for name in ("train", "val", "test")},
                       "split_episodes": episode_splits[str(task.task_id)]} for task in self.tasks],
        }


def concat_task_datasets(datasets: list[Dataset]) -> ConcatDataset:
    return ConcatDataset(datasets)
