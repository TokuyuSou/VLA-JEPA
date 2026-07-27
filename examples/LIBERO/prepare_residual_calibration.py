"""Measure the transition predictor's residual covariance for whitened keys.

The single-stage retrieval query is a predicted latent, not an exact one, so the
directions that matter are the ones the predictor gets right rather than the
ones the dictionary happens to vary along.  This script rolls the trained
predictor forward on its own training episodes and accumulates the second moment
of ``predicted - target`` in slot space.  Nothing is trained: the output is one
symmetric matrix consumed in closed form by ``prepare_slot_pca``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from examples.LIBERO.latent_compression import (
    METADATA_FILE,
    NUISANCE_FILE,
    NUISANCE_PURPOSE,
)
from examples.LIBERO.latent_predictor.data import TransitionCorpus, state_delta
from examples.LIBERO.observation_centric_predictor.config import ModelConfig
from examples.LIBERO.observation_centric_predictor.model import ObservationCentricPredictor
from examples.LIBERO.observation_centric_predictor.runtime import final_tokens

CHECKPOINT_PURPOSE = "vla_jepa_observation_centric_transition_predictor"


def _training_episodes(checkpoint: dict, task_id: int) -> np.ndarray:
    splits = checkpoint["run_config"].get("episode_splits") or {}
    if str(task_id) not in splits:
        raise ValueError(
            f"checkpoint has no episode split for task {task_id}; available: {sorted(splits)}"
        )
    episodes = splits[str(task_id)].get("train")
    if not episodes:
        raise ValueError(f"checkpoint records no training episodes for task {task_id}")
    return np.asarray(sorted(int(value) for value in episodes), dtype=np.int64)


def _chains(corpus: TransitionCorpus, episodes: np.ndarray, rollout: int, stride: int) -> np.ndarray:
    chains = []
    for row in corpus.features.source_rows:
        row = int(row)
        if int(corpus.oracle.episode_index[row]) not in set(episodes.tolist()):
            continue
        if int(corpus.oracle.frame_index[row]) % stride:
            continue
        chain = corpus.chain_rows(row, rollout)
        if chain:
            chains.append(chain)
    if not chains:
        raise ValueError("no training chain of the requested length exists")
    return np.asarray(chains, dtype=np.int64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-id", type=int, required=True, help="canonical suite task id")
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=4,
        help="local blocks per chain; 4 matches the drift seen at skip rate 0.8",
    )
    parser.add_argument(
        "--start-stride",
        type=int,
        default=3,
        help="frame stride between chain starts; smaller collects more residuals",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.rollout_steps, args.start_stride, args.batch_size) <= 0:
        raise ValueError("rollout-steps, start-stride, and batch-size must be positive")

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"calibration output already exists: {output}")
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(f"temporary calibration output already exists: {temporary}")
    started = time.time()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    if checkpoint.get("purpose") != CHECKPOINT_PURPOSE:
        raise ValueError("checkpoint is not an observation-centric predictor checkpoint")
    config = ModelConfig.from_dict(checkpoint["model_config"])
    if not 0 <= args.task_id < config.num_tasks:
        raise ValueError(f"task-id {args.task_id} is outside predictor range [0, {config.num_tasks})")

    corpus = TransitionCorpus(args.oracle, args.features)
    slots, source_dim = corpus.latent_shape
    if (slots, source_dim) != (config.latent_slots, config.latent_dim):
        raise ValueError(
            f"oracle latent shape {(slots, source_dim)} != predictor "
            f"{(config.latent_slots, config.latent_dim)}"
        )
    if config.action_horizon != corpus.action_horizon:
        raise ValueError("predictor and oracle action horizons differ")

    episodes = _training_episodes(checkpoint, args.task_id)
    chains = _chains(corpus, episodes, args.rollout_steps, args.start_stride)

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model = ObservationCentricPredictor(config)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.set_normalization(checkpoint["normalization"])
    model.to(device).eval()
    print(
        f"calibrating on {len(episodes)} training episodes, {len(chains)} chains "
        f"x {args.rollout_steps} steps, device={device}",
        flush=True,
    )

    scatter = torch.zeros(source_dim, source_dim, dtype=torch.float64, device=device)
    residual_slots = 0
    cosine_total = 0.0
    with torch.inference_mode():
        for begin in range(0, len(chains), args.batch_size):
            block = chains[begin : begin + args.batch_size]
            rows = block.reshape(-1)
            tokens = torch.from_numpy(corpus.unit_tokens(block[:, 0]).astype(np.float32)).to(device)
            visual = torch.from_numpy(
                corpus.visual(rows).reshape(len(block), args.rollout_steps + 1, *corpus.vision_shape)
            ).to(device)
            states_host = corpus.oracle.states[block].astype(np.float32)
            states = torch.from_numpy(states_host).to(device)
            deltas = torch.from_numpy(state_delta(states_host[:, 1:], states_host[:, :-1])).to(device)
            actions = torch.from_numpy(corpus.oracle.actions[block].astype(np.float32)).to(device)
            task_id = torch.full((len(block),), args.task_id, dtype=torch.long, device=device)
            for step in range(args.rollout_steps):
                tokens = final_tokens(
                    model(
                        previous_tokens=tokens,
                        actions=actions[:, step],
                        state_before=states[:, step],
                        state_after=states[:, step + 1],
                        vision_before=visual[:, step],
                        vision_after=visual[:, step + 1],
                        task_id=task_id,
                        delta_state=deltas[:, step],
                    )
                )
                target = torch.from_numpy(
                    corpus.unit_tokens(block[:, step + 1]).astype(np.float32)
                ).to(device)
                residual = (tokens - target).reshape(-1, source_dim).double()
                scatter += residual.T @ residual
                residual_slots += len(residual)
                cosine_total += float((tokens * target).sum(dim=-1).mean(dim=-1).sum())

    if residual_slots < 10 * source_dim:
        raise ValueError(
            f"only {residual_slots} residual slots for a {source_dim}-dimensional covariance; "
            "lower --start-stride or raise --rollout-steps"
        )
    scatter = (scatter / residual_slots).cpu().numpy()

    temporary.mkdir(parents=True)
    np.savez(temporary / NUISANCE_FILE, scatter=scatter)
    metadata = {
        "schema_version": 1,
        "purpose": NUISANCE_PURPOSE,
        "status": "complete",
        "source_oracle": str(corpus.oracle.root),
        "source_features": str(corpus.features.root),
        "predictor_checkpoint": str(args.checkpoint.resolve()),
        "predictor_epoch": int(checkpoint["epoch"]),
        "instruction": corpus.oracle.metadata.get("instruction"),
        "task_id": args.task_id,
        "source_latent_shape": [slots, source_dim],
        "source_latent_dim": source_dim,
        "rollout_steps": args.rollout_steps,
        "start_stride": args.start_stride,
        "chains": int(len(chains)),
        "residual_slots": residual_slots,
        "mean_predicted_cosine": cosine_total / max(residual_slots // slots, 1),
        "train_episodes": episodes.tolist(),
        "elapsed_seconds": time.time() - started,
    }
    (temporary / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(metadata, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
