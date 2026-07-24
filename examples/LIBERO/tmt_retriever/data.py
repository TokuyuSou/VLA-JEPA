"""Read-only composition of the exact oracle, Theia g7 cache, and TMT g4 cache."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from examples.LIBERO.embodied_oracle import OracleDictionary
from examples.LIBERO.latent_compression import SlotPCAKeyStore, _unit_slots
from examples.LIBERO.latent_predictor.data import FeatureStore, state_delta


G4_FILE = "visual_g4.npy"
ROWS_FILE = "rows.npz"
METADATA_FILE = "metadata.json"
PURPOSE = "vla_jepa_tmt_h7_cache"


def episode_splits(
    episodes: np.ndarray,
    seed: int,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> tuple[np.ndarray, dict[str, list[int]]]:
    unique = np.unique(episodes).astype(np.int64)
    if len(unique) < 3:
        raise ValueError("episode split requires at least three episodes")
    rng = np.random.RandomState(seed)
    rng.shuffle(unique)
    n_test = max(1, int(round(len(unique) * test_fraction)))
    n_val = max(1, int(round(len(unique) * val_fraction)))
    if n_test + n_val >= len(unique):
        n_test = n_val = 1
    groups = {
        "test": sorted(int(x) for x in unique[:n_test]),
        "val": sorted(int(x) for x in unique[n_test : n_test + n_val]),
        "train": sorted(int(x) for x in unique[n_test + n_val :]),
    }
    split = np.empty(len(episodes), dtype=np.int8)
    for code, name in enumerate(("train", "val", "test")):
        split[np.isin(episodes, groups[name])] = code
    return split, groups


@dataclass(frozen=True)
class TMTCorpus:
    root: Path
    metadata: dict
    oracle: OracleDictionary
    features: FeatureStore
    g4: np.ndarray
    current_feature: np.ndarray
    previous_feature: np.ndarray
    post_feature: np.ndarray
    source_rows: np.ndarray
    previous_actions: np.ndarray
    target_actions: np.ndarray
    proprio: np.ndarray
    delta_proprio: np.ndarray
    episode: np.ndarray
    frame: np.ndarray
    task: np.ndarray

    @classmethod
    def load(cls, root: str | Path) -> "TMTCorpus":
        root = Path(root).resolve()
        metadata = json.loads((root / METADATA_FILE).read_text(encoding="utf-8"))
        if metadata.get("purpose") != PURPOSE or metadata.get("status") != "complete":
            raise ValueError(f"unrecognized or incomplete TMT cache: {root}")
        oracle = OracleDictionary.load(metadata["oracle"])
        features = FeatureStore.load(metadata["features"])
        g4 = np.load(root / G4_FILE, mmap_mode="r", allow_pickle=False)
        expected = (len(features.source_rows), 32, 192)
        if g4.shape != expected or g4.dtype != np.float16:
            raise ValueError(f"g4 cache is {g4.shape}/{g4.dtype}, expected {expected}/float16")
        with np.load(root / ROWS_FILE, allow_pickle=False) as rows:
            arrays = {name: rows[name] for name in rows.files}
        required = {
            "current_feature",
            "previous_feature",
            "post_feature",
            "source_rows",
            "previous_actions",
            "target_actions",
            "proprio",
            "delta_proprio",
            "episode",
            "frame",
            "task",
        }
        if required != arrays.keys():
            raise ValueError(f"TMT row fields differ: {sorted(arrays.keys())}")
        count = len(arrays["source_rows"])
        if any(len(value) != count for value in arrays.values()):
            raise ValueError("TMT row arrays have inconsistent lengths")
        if arrays["previous_actions"].shape[1:] != (7, 7):
            raise ValueError("TMT cache is not H=7")
        return cls(root, metadata, oracle, features, g4, **arrays)

    def split(self, seed: int) -> tuple[np.ndarray, dict[str, list[int]]]:
        return episode_splits(self.episode, seed)

    def with_row_stride(self, stride: int) -> "TMTCorpus":
        """Keep every ``stride``-th row per episode (frame-ordered, anchored at
        the episode's first row).

        Only the training-row grid thins -- the feature, g4, and oracle stores
        stay stride-1 and every kept row's d-7/d+7 references remain valid, so
        this mirrors the Isaac-GR00T reference's coarser row grid (stride 4 at
        H=16) at the H=7-compatible stride.
        """

        if stride <= 1:
            return self
        keep = np.zeros(len(self.source_rows), dtype=bool)
        for episode in np.unique(self.episode):
            rows = np.flatnonzero(self.episode == episode)
            keep[rows[np.argsort(self.frame[rows])][::stride]] = True
        index = np.flatnonzero(keep)
        per_row = (
            "current_feature",
            "previous_feature",
            "post_feature",
            "source_rows",
            "previous_actions",
            "target_actions",
            "proprio",
            "delta_proprio",
            "episode",
            "frame",
            "task",
        )
        return replace(self, **{name: getattr(self, name)[index] for name in per_row})

    def effect_scene(self, rows: np.ndarray) -> np.ndarray:
        return (
            self.g4[self.post_feature[rows]].astype(np.float32)
            - self.g4[self.current_feature[rows]].astype(np.float32)
        )

    def statistics(self, train_rows: np.ndarray) -> dict[str, np.ndarray]:
        actions = np.concatenate(
            [
                self.previous_actions[train_rows].reshape(-1, 7),
                self.target_actions[train_rows].reshape(-1, 7),
            ]
        )

        def mean_std(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return (
                value.mean(0).astype(np.float32),
                np.maximum(value.std(0), 1e-6).astype(np.float32),
            )

        action_mean, action_std = mean_std(actions)
        proprio_mean, proprio_std = mean_std(self.proprio[train_rows])
        delta_mean, delta_std = mean_std(self.delta_proprio[train_rows])
        scene = self.effect_scene(train_rows)
        scene_std = np.maximum(scene.reshape(-1, 192).std(0), 1e-6).astype(np.float32)
        return {
            "action_mean": action_mean,
            "action_std": action_std,
            "proprio_mean": proprio_mean,
            "proprio_std": proprio_std,
            "delta_proprio_mean": delta_mean,
            "delta_proprio_std": delta_std,
            "delta_scene_std": scene_std,
        }

    def latent_slot_targets(self, key_store: SlotPCAKeyStore) -> np.ndarray:
        """Unit-slot compressed current-frame latents for the Stage-A aux loss.

        ``key_store`` rows are the oracle anchors, so ``source_rows`` selects the
        compressed ``[slots, slot_dim]`` key of exactly the frame whose latent
        the trunk's latent-query tokens must predict.
        """

        key_store.validate_source(self.oracle)
        return key_store.unit_tokens(self.source_rows).astype(np.float16)

    def latent_slot_targets_raw(self, batch_size: int = 1024) -> np.ndarray:
        """Unit-slot raw current-frame latents for the raw Stage-A aux target.

        No compression artifact is involved: the linear latent head itself acts
        as a learned rank-``d_model`` decoder into the full latent space.
        """

        keys = self.oracle.keys
        result = np.empty(
            (len(self.source_rows), *keys.shape[1:]), dtype=np.float16
        )
        for start in range(0, len(self.source_rows), batch_size):
            rows = self.source_rows[start : start + batch_size]
            result[start : start + len(rows)] = _unit_slots(
                keys[rows].astype(np.float32)
            ).astype(np.float16)
        return result

    def initial_latent_slots(self) -> tuple[np.ndarray, np.ndarray]:
        """Unit-slot episode-initial latents plus each row's episode ordinal.

        The initial anchor is the episode's lowest-frame oracle row; deployment
        obtains the same latent from the rollout's first exact decision, so this
        conditioning input is free at inference time.
        """

        episodes, row_index = np.unique(self.episode, return_inverse=True)
        z0 = np.empty(
            (len(episodes), *self.oracle.keys.shape[1:]), dtype=np.float16
        )
        for position, episode in enumerate(episodes):
            anchors = np.flatnonzero(self.oracle.episode_index == episode)
            first = anchors[np.argmin(self.oracle.frame_index[anchors])]
            z0[position] = _unit_slots(
                self.oracle.keys[first : first + 1].astype(np.float32)
            )[0].astype(np.float16)
        return z0, row_index.astype(np.int64)

    def latent_projection(self, dim: int, seed: int) -> np.ndarray:
        """Unit-norm compact embedding of each row's current-frame JEPA latent.

        ``source_rows`` maps every TMT row to the oracle current frame whose
        per-slot-normalized ``oracle.keys`` latent is the exact key the
        latent-space (single-stage) predictor retrieves on. A seeded Gaussian
        projection to ``dim`` approximately preserves inner products
        (Johnson-Lindenstrauss), so cosine in the compact space tracks the
        oracle mean-slot cosine while staying cheap enough to hold on device for
        a whole task suite. The projection is data-independent, so it never
        leaks val/test information into training.
        """

        if dim <= 0:
            raise ValueError("latent projection dim must be positive")
        keys = self.oracle.keys
        flat_dim = int(np.prod(keys.shape[1:]))
        rng = np.random.RandomState(seed)
        projection = (rng.standard_normal((flat_dim, dim)) / np.sqrt(dim)).astype(np.float32)
        embedding = np.empty((len(self.source_rows), dim), dtype=np.float32)
        for start in range(0, len(self.source_rows), 512):
            rows = self.source_rows[start : start + 512]
            flat = keys[rows].astype(np.float32).reshape(len(rows), -1)
            embedding[start : start + 512] = flat @ projection
        embedding /= np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-8)
        return embedding


@dataclass(frozen=True)
class MergedFeatures:
    """Concatenated read-only view of the per-task Theia g7 caches."""

    visual_tokens: np.ndarray


@dataclass(frozen=True)
class TMTSuiteCorpus:
    """Task-partitioned union of per-task TMT corpora (Isaac-GR00T libero_tmt port).

    Row arrays match ``TMTCorpus`` field-for-field; identifier spaces are shifted so
    they stay globally unique: feature indices by the cumulative g7 row count,
    ``episode`` by the cumulative episode count, and ``source_rows`` by the cumulative
    oracle anchor count (indexing a suite-level SlotPCA key store built in the same
    cache order). ``task`` is the cache ordinal. Task separation itself lives outside
    the model, in candidate pools, retrieval masks, and per-task dictionaries.
    """

    parts: tuple[TMTCorpus, ...]
    metadata: dict
    features: MergedFeatures
    g4: np.ndarray
    current_feature: np.ndarray
    previous_feature: np.ndarray
    post_feature: np.ndarray
    source_rows: np.ndarray
    previous_actions: np.ndarray
    target_actions: np.ndarray
    proprio: np.ndarray
    delta_proprio: np.ndarray
    episode: np.ndarray
    frame: np.ndarray
    task: np.ndarray
    row_offsets: np.ndarray

    # Row-array math is identical to the single-task corpus by construction.
    effect_scene = TMTCorpus.effect_scene
    statistics = TMTCorpus.statistics

    @classmethod
    def load(
        cls, roots: Sequence[str | Path], row_stride: int = 1
    ) -> "TMTSuiteCorpus":
        parts = tuple(
            TMTCorpus.load(root).with_row_stride(row_stride) for root in roots
        )
        shapes = {
            (part.previous_actions.shape[1:], part.g4.shape[1:], part.features.visual_tokens.shape[1:])
            for part in parts
        }
        if len(shapes) != 1:
            raise ValueError(f"per-task caches have inconsistent shapes: {sorted(shapes)}")
        feature_offset = episode_offset = 0
        columns: dict[str, list[np.ndarray]] = {}
        row_offsets = []
        rows = 0
        for index, part in enumerate(parts):
            row_offsets.append(rows)
            rows += len(part.source_rows)
            columns.setdefault("current_feature", []).append(part.current_feature + feature_offset)
            columns.setdefault("previous_feature", []).append(part.previous_feature + feature_offset)
            columns.setdefault("post_feature", []).append(part.post_feature + feature_offset)
            columns.setdefault("episode", []).append(part.episode + episode_offset)
            columns.setdefault("task", []).append(
                np.full(len(part.source_rows), index, dtype=np.int64)
            )
            for name in (
                "source_rows",
                "previous_actions",
                "target_actions",
                "proprio",
                "delta_proprio",
                "frame",
            ):
                columns.setdefault(name, []).append(getattr(part, name))
            feature_offset += len(part.g4)
            episode_offset += int(part.episode.max()) + 1
        return cls(
            parts=parts,
            metadata={
                "purpose": parts[0].metadata["purpose"],
                "instruction": [part.metadata["instruction"] for part in parts],
                "caches": [str(part.root) for part in parts],
            },
            features=MergedFeatures(
                np.concatenate([np.asarray(part.features.visual_tokens) for part in parts])
            ),
            g4=np.concatenate([np.asarray(part.g4) for part in parts]),
            row_offsets=np.asarray(row_offsets, dtype=np.int64),
            **{name: np.concatenate(values) for name, values in columns.items()},
        )

    def split(self, seed: int) -> tuple[np.ndarray, dict[str, dict[str, list[int]]]]:
        """Per-task episode splits, unioned in row order (task keys are cache ordinals)."""

        codes = np.empty(len(self.source_rows), dtype=np.int8)
        groups: dict[str, dict[str, list[int]]] = {}
        for index, (part, offset) in enumerate(zip(self.parts, self.row_offsets)):
            part_codes, part_groups = episode_splits(part.episode, seed)
            codes[offset : offset + len(part.episode)] = part_codes
            groups[str(index)] = part_groups
        return codes, groups

    def latent_slot_targets(self, key_store) -> np.ndarray:
        """Suite-store lookup of each row's compressed current-frame latent."""

        per_task = key_store.metadata.get("per_task")
        if per_task is None or len(per_task) != len(self.parts):
            raise ValueError(
                "suite corpora need a suite-level SlotPCA key store covering the same "
                "per-task caches"
            )
        chunks = []
        anchor_offset = 0
        for part, entry in zip(self.parts, per_task):
            if int(entry["anchors"]) != len(part.oracle.keys) or Path(
                entry["oracle"]
            ).resolve() != Path(part.oracle.root).resolve():
                raise ValueError(
                    f"suite PCA entry {entry.get('oracle')} does not match cache {part.root}"
                )
            chunks.append(key_store.unit_tokens(part.source_rows + anchor_offset))
            anchor_offset += len(part.oracle.keys)
        return np.concatenate(chunks).astype(np.float16)

    def latent_slot_targets_raw(self, batch_size: int = 1024) -> np.ndarray:
        """Per-part unit-slot raw latents, concatenated in cache order."""

        return np.concatenate(
            [part.latent_slot_targets_raw(batch_size) for part in self.parts]
        )

    def initial_latent_slots(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-part episode-initial latents with globally shifted episode ordinals."""

        chunks, indices = [], []
        offset = 0
        for part in self.parts:
            z0, row_index = part.initial_latent_slots()
            chunks.append(z0)
            indices.append(row_index + offset)
            offset += len(z0)
        return np.concatenate(chunks), np.concatenate(indices)

    def latent_projection(self, dim: int, seed: int) -> np.ndarray:
        raise ValueError("the JEPA-latent retrieval teacher is single-task only")


def load_corpus(
    roots: Sequence[str | Path], row_stride: int = 1
) -> TMTCorpus | TMTSuiteCorpus:
    """One cache root -> the unchanged single-task corpus; several -> the suite union."""

    if not roots:
        raise ValueError("at least one cache root is required")
    if len(roots) == 1:
        return TMTCorpus.load(roots[0]).with_row_stride(row_stride)
    return TMTSuiteCorpus.load(roots, row_stride=row_stride)


def build_row_arrays(oracle: OracleDictionary, features: FeatureStore) -> dict[str, np.ndarray]:
    """Create exact d-7, d, d+7 relations using only existing stride-1 anchors."""

    source_to_feature = {
        int(source): position for position, source in enumerate(features.source_rows)
    }
    episode_frame = {
        (int(episode), int(frame)): row
        for row, (episode, frame) in enumerate(
            zip(oracle.episode_index, oracle.frame_index)
        )
        if row in source_to_feature
    }
    current_rows, previous_rows, post_rows = [], [], []
    for source in features.source_rows:
        source = int(source)
        episode = int(oracle.episode_index[source])
        frame = int(oracle.frame_index[source])
        previous = episode_frame.get((episode, frame - 7))
        post = episode_frame.get((episode, frame + 7))
        if previous is not None and post is not None:
            current_rows.append(source)
            previous_rows.append(previous)
            post_rows.append(post)
    current = np.asarray(current_rows, dtype=np.int64)
    previous = np.asarray(previous_rows, dtype=np.int64)
    post = np.asarray(post_rows, dtype=np.int64)
    if not len(current):
        raise ValueError("no d-7,d,d+7 TMT rows found")
    return {
        "current_feature": np.asarray([source_to_feature[int(x)] for x in current]),
        "previous_feature": np.asarray([source_to_feature[int(x)] for x in previous]),
        "post_feature": np.asarray([source_to_feature[int(x)] for x in post]),
        "source_rows": current,
        "previous_actions": oracle.actions[previous].astype(np.float32, copy=True),
        "target_actions": oracle.actions[current].astype(np.float32, copy=True),
        "proprio": oracle.states[current].astype(np.float32, copy=True),
        "delta_proprio": state_delta(oracle.states[post], oracle.states[current]),
        "episode": oracle.episode_index[current].astype(np.int64, copy=True),
        "frame": oracle.frame_index[current].astype(np.int64, copy=True),
        "task": oracle.task_index[current].astype(np.int64, copy=True),
    }
