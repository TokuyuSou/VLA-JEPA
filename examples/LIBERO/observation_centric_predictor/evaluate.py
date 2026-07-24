"""Offline recursive evaluation of the observation-centric predictor."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from examples.LIBERO.latent_predictor.data import TransitionCorpus, TransitionDataset
from examples.LIBERO.latent_predictor.losses import tokenwise_cosine
from examples.LIBERO.latent_predictor.utils import atomic_write_json, setup_logging, statistics
from examples.LIBERO.observation_centric_predictor.config import ModelConfig
from examples.LIBERO.observation_centric_predictor.model import ObservationCentricPredictor
from examples.LIBERO.observation_centric_predictor.runtime import final_tokens, predict_transition
from examples.LIBERO.exact_retrieval import load_database, retrieve


def stage_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    predicted_rows: np.ndarray,
    predicted_similarity: np.ndarray,
    teacher_top5: np.ndarray,
    target_rows: np.ndarray,
    corpus: TransitionCorpus,
    action_std: np.ndarray,
) -> dict[str, np.ndarray]:
    teacher_rows = teacher_top5[:, 0]
    predicted_actions = corpus.oracle.actions[predicted_rows]
    target_actions = corpus.oracle.actions[target_rows]
    teacher_actions = corpus.oracle.actions[teacher_rows]
    return {
        "tokenwise_cosine": tokenwise_cosine(prediction, target).cpu().numpy(),
        "retrieval_top1_agreement": (predicted_rows == teacher_rows).astype(np.float32),
        "retrieval_in_teacher_top5": np.asarray(
            [predicted_rows[index] in teacher_top5[index] for index in range(len(predicted_rows))],
            dtype=np.float32,
        ),
        "retrieved_similarity": predicted_similarity,
        "action_zscore_rmse": np.sqrt(
            np.mean(((predicted_actions - target_actions) / action_std) ** 2, axis=(1, 2))
        ),
        "action_vs_teacher_zscore_rmse": np.sqrt(
            np.mean(((predicted_actions - teacher_actions) / action_std) ** 2, axis=(1, 2))
        ),
        "gripper_agreement": (
            predicted_actions[..., 6] == target_actions[..., 6]
        ).mean(axis=1),
    }


def teacher_metrics(
    teacher_rows: np.ndarray,
    target_rows: np.ndarray,
    corpus: TransitionCorpus,
    action_std: np.ndarray,
) -> dict[str, np.ndarray]:
    teacher_actions = corpus.oracle.actions[teacher_rows]
    target_actions = corpus.oracle.actions[target_rows]
    return {
        "action_zscore_rmse": np.sqrt(
            np.mean(((teacher_actions - target_actions) / action_std) ** 2, axis=(1, 2))
        ),
        "gripper_agreement": (
            teacher_actions[..., 6] == target_actions[..., 6]
        ).mean(axis=1),
    }


def extend(store: dict[str, list[float]], values: dict[str, np.ndarray]) -> None:
    for name, value in values.items():
        store[name].extend(np.asarray(value).tolist())


def summarize_stage(values: dict[str, list[float]]) -> dict:
    return {
        "queries": len(values["tokenwise_cosine"]),
        "tokenwise_cosine": statistics(values["tokenwise_cosine"]),
        "retrieval_top1_agreement": float(np.mean(values["retrieval_top1_agreement"])),
        "retrieval_in_teacher_top5": float(np.mean(values["retrieval_in_teacher_top5"])),
        "retrieved_similarity": statistics(values["retrieved_similarity"]),
        "action_zscore_rmse": statistics(values["action_zscore_rmse"]),
        "action_vs_teacher_zscore_rmse": statistics(
            values["action_vs_teacher_zscore_rmse"]
        ),
        "gripper_agreement": float(np.mean(values["gripper_agreement"])),
    }


def summarize_teacher(values: dict[str, list[float]]) -> dict:
    return {
        "queries": len(values["action_zscore_rmse"]),
        "action_zscore_rmse": statistics(values["action_zscore_rmse"]),
        "gripper_agreement": float(np.mean(values["gripper_agreement"])),
    }


def summarize_improvement(
    candidate: dict[str, list[float]], baseline: dict[str, list[float]]
) -> dict:
    result = {}
    for name in (
        "tokenwise_cosine",
        "retrieval_top1_agreement",
        "retrieval_in_teacher_top5",
        "retrieved_similarity",
        "gripper_agreement",
    ):
        result[f"{name}_increase"] = statistics(
            np.asarray(candidate[name]) - np.asarray(baseline[name])
        )
    for name in ("action_zscore_rmse", "action_vs_teacher_zscore_rmse"):
        result[f"{name}_reduction"] = statistics(
            np.asarray(baseline[name]) - np.asarray(candidate[name])
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--query-batch", type=int, default=256)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"evaluation output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(output / "eval.log", args.verbose)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("purpose") != "vla_jepa_observation_centric_transition_predictor":
        raise ValueError("checkpoint is not an observation-centric predictor checkpoint")
    model = ObservationCentricPredictor(ModelConfig.from_dict(checkpoint["model_config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    rollout_steps = int(checkpoint["run_config"]["rollout_steps"])
    seed = int(checkpoint["run_config"]["seed"])

    corpus = TransitionCorpus(args.oracle, args.features)
    splits, episode_splits = corpus.split_starts(rollout_steps, seed)
    dataset = TransitionDataset(corpus, splits[args.split], rollout_steps)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    logger.info(
        "checkpoint_epoch=%d split=%s chains=%d rollout_steps=%d device=%s",
        checkpoint["epoch"],
        args.split,
        len(dataset),
        rollout_steps,
        device,
    )
    logger.info("loading exact retrieval database: %d rows", len(corpus.oracle.keys))
    database = load_database(corpus, device, args.query_batch)
    database_episode = torch.as_tensor(
        corpus.oracle.episode_index.astype(np.int64), device=device
    )
    action_std = np.asarray(checkpoint["normalization"]["action_std"], dtype=np.float32)
    stage_names = (
        "persistence_recursive",
        "persistence_teacher_forced",
        "single_stage",
    )
    stage_store = {name: defaultdict(list) for name in stage_names}
    step_store = {
        step: {name: defaultdict(list) for name in stage_names}
        for step in range(1, rollout_steps + 1)
    }
    teacher_store = defaultdict(list)
    update_norms: list[float] = []
    records_path = output / "predictions.jsonl"
    query_count = 0
    started = time.time()

    with records_path.open("w", encoding="utf-8") as records, torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            if args.max_batches and batch_index >= args.max_batches:
                break
            batch = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
            current = batch["tokens"][:, 0]
            persistence_current = batch["tokens"][:, 0]
            for step in range(rollout_steps):
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    prediction = predict_transition(model, batch, current, step)
                target = batch["tokens"][:, step + 1]
                episode = batch["episode"]
                teacher_top5, teacher_similarity = retrieve(
                    target, episode, database, database_episode, top_k=5
                )
                recursive_rows, recursive_similarity = retrieve(
                    persistence_current, episode, database, database_episode, top_k=1
                )
                teacher_forced_tokens = batch["tokens"][:, step]
                teacher_forced_rows, teacher_forced_similarity = retrieve(
                    teacher_forced_tokens, episode, database, database_episode, top_k=1
                )
                predicted_rows, predicted_similarity = retrieve(
                    final_tokens(prediction), episode, database, database_episode, top_k=1
                )

                target_rows = batch["oracle_rows"][:, step + 1].cpu().numpy()
                teacher_top5_np = teacher_top5.cpu().numpy()
                values = {
                    "persistence_recursive": stage_metrics(
                        persistence_current,
                        target,
                        recursive_rows[:, 0].cpu().numpy(),
                        recursive_similarity[:, 0].float().cpu().numpy(),
                        teacher_top5_np,
                        target_rows,
                        corpus,
                        action_std,
                    ),
                    "persistence_teacher_forced": stage_metrics(
                        teacher_forced_tokens,
                        target,
                        teacher_forced_rows[:, 0].cpu().numpy(),
                        teacher_forced_similarity[:, 0].float().cpu().numpy(),
                        teacher_top5_np,
                        target_rows,
                        corpus,
                        action_std,
                    ),
                    "single_stage": stage_metrics(
                        final_tokens(prediction),
                        target,
                        predicted_rows[:, 0].cpu().numpy(),
                        predicted_similarity[:, 0].float().cpu().numpy(),
                        teacher_top5_np,
                        target_rows,
                        corpus,
                        action_std,
                    ),
                }
                for name, item in values.items():
                    extend(stage_store[name], item)
                    extend(step_store[step + 1][name], item)
                exact_values = teacher_metrics(
                    teacher_top5_np[:, 0], target_rows, corpus, action_std
                )
                extend(teacher_store, exact_values)
                update_norms.extend(prediction["update_norm"].float().cpu().numpy().tolist())

                source_rows = batch["oracle_rows"][:, step].cpu().numpy()
                for item in range(len(target_rows)):
                    records.write(
                        json.dumps(
                            {
                                "chain_step": step + 1,
                                "source_row": int(source_rows[item]),
                                "target_row": int(target_rows[item]),
                                "episode": int(batch["episode"][item]),
                                "teacher_retrieval_row": int(teacher_top5_np[item, 0]),
                                "teacher_similarity": float(teacher_similarity[item, 0]),
                                "single_stage_retrieval_row": int(predicted_rows[item, 0]),
                                "single_stage_similarity": float(predicted_similarity[item, 0]),
                                "single_stage_token_cosine": float(
                                    values["single_stage"]["tokenwise_cosine"][item]
                                ),
                                "single_stage_action_zscore_rmse": float(
                                    values["single_stage"]["action_zscore_rmse"][item]
                                ),
                                "update_norm": float(prediction["update_norm"][item]),
                            }
                        )
                        + "\n"
                    )
                current = final_tokens(prediction)
                query_count += len(current)
            logger.info(
                "batches=%d/%d queries=%d elapsed=%.1fs",
                batch_index + 1,
                len(loader),
                query_count,
                time.time() - started,
            )

    summary = {
        "schema_version": 1,
        "status": "complete",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "oracle": str(corpus.oracle.root),
        "features": str(corpus.features.root),
        "split": args.split,
        "split_episodes": episode_splits[args.split],
        "chains": int(
            min(len(dataset), args.max_batches * args.batch_size)
            if args.max_batches
            else len(dataset)
        ),
        "rollout_steps": rollout_steps,
        "queries": query_count,
        "protocol": (
            "single-stage recursive correction from previous tokens using executed demo actions, "
            "latest Theia observation and post-action state; leave-one-episode-out retrieval"
        ),
        "persistence_recursive": summarize_stage(stage_store["persistence_recursive"]),
        "persistence_teacher_forced": summarize_stage(
            stage_store["persistence_teacher_forced"]
        ),
        "single_stage": summarize_stage(stage_store["single_stage"]),
        "exact_teacher": summarize_teacher(teacher_store),
        "by_rollout_step": {
            str(step): {
                name: summarize_stage(step_store[step][name]) for name in stage_names
            }
            for step in range(1, rollout_steps + 1)
        },
        "improvement_over_persistence_recursive": summarize_improvement(
            stage_store["single_stage"], stage_store["persistence_recursive"]
        ),
        "improvement_over_persistence_teacher_forced": summarize_improvement(
            stage_store["single_stage"], stage_store["persistence_teacher_forced"]
        ),
        "update_norm": statistics(update_norms),
        "elapsed_seconds": time.time() - started,
        "device": str(device),
    }
    atomic_write_json(output / "summary.json", summary)
    logger.info("evaluation complete: %s", json.dumps(summary["single_stage"]))
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
