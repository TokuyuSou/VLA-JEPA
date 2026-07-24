"""Train the observation-centric single-stage embodied-token predictor."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from examples.LIBERO.latent_predictor.data import (
    TransitionCorpus,
    TransitionDataset,
    normalization_statistics,
)
from examples.LIBERO.latent_predictor.utils import (
    atomic_torch_save,
    atomic_write_json,
    parameter_report,
    seed_everything,
    setup_logging,
)
from examples.LIBERO.observation_centric_predictor.action_rank import (
    ActionRankCandidateIndex,
)
from examples.LIBERO.observation_centric_predictor.config import ModelConfig
from examples.LIBERO.observation_centric_predictor.model import ObservationCentricPredictor
from examples.LIBERO.observation_centric_predictor.objective import prediction_loss
from examples.LIBERO.observation_centric_predictor.runtime import final_tokens, predict_transition
from examples.LIBERO.exact_retrieval import load_database, retrieve


def average(sums: dict[str, float], samples: int) -> dict[str, float]:
    return {name: value / max(samples, 1) for name, value in sums.items()}


def accumulate(sums: dict[str, float], values: dict[str, float], weight: int) -> None:
    for name, value in values.items():
        sums[name] = sums.get(name, 0.0) + float(value) * weight


@torch.inference_mode()
def validate(
    model: ObservationCentricPredictor,
    loader: DataLoader,
    corpus: TransitionCorpus,
    database: torch.Tensor,
    database_episode: torch.Tensor,
    action_std: np.ndarray,
    device: torch.device,
    max_batches: int,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    samples = 0
    for batch_index, batch in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        batch = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
        current = batch["tokens"][:, 0]
        batch_size = len(current)
        for step in range(batch["actions"].shape[1]):
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                output = predict_transition(model, batch, current, step)
                _, metrics = prediction_loss(
                    output,
                    batch["tokens"][:, step + 1],
                    current,
                    candidate_keys=None,
                    target_actions=None,
                    candidate_actions=None,
                    action_std=None,
                    rank_weight=0.0,
                )
            predicted_rows, _ = retrieve(
                final_tokens(output),
                batch["episode"],
                database,
                database_episode,
                top_k=1,
            )
            predicted_actions = corpus.oracle.actions[
                predicted_rows[:, 0].cpu().numpy()
            ]
            target_actions = batch["target_actions"][:, step].cpu().numpy()
            action_rmse = np.sqrt(
                np.mean(((predicted_actions - target_actions) / action_std) ** 2, axis=(1, 2))
            )
            gripper = (
                predicted_actions[..., 6] == target_actions[..., 6]
            ).mean(axis=1)
            metrics["retrieval_action_rmse"] = float(action_rmse.mean())
            metrics["retrieval_gripper_agreement"] = float(gripper.mean())
            accumulate(
                sums,
                {f"step{step + 1}_{name}": value for name, value in metrics.items()},
                batch_size,
            )
            accumulate(
                sums,
                {name: value / batch["actions"].shape[1] for name, value in metrics.items()},
                batch_size,
            )
            current = final_tokens(output)
        samples += batch_size
    return average(sums, samples)


def checkpoint_payload(
    model: ObservationCentricPredictor,
    model_config: ModelConfig,
    run_config: dict,
    normalization: dict,
    epoch: int,
    best_validation: dict[str, float],
    history: list[dict],
) -> dict:
    return {
        "schema_version": 1,
        "purpose": "vla_jepa_observation_centric_transition_predictor",
        "model_config": model_config.to_dict(),
        "run_config": run_config,
        "normalization": normalization,
        "epoch": int(epoch),
        "best_validation": best_validation,
        "history": history,
        "state_dict": {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="stop after this many epochs without validation improvement; 0 disables",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--scheduled-sampling", type=float, default=0.5)
    parser.add_argument("--action-positive-candidates", type=int, default=8)
    parser.add_argument("--hard-negative-candidates", type=int, default=24)
    parser.add_argument("--random-candidates", type=int, default=32)
    parser.add_argument("--latent-hard-pool", type=int, default=128)
    parser.add_argument("--mining-batch-size", type=int, default=32)
    parser.add_argument("--rank-temperature", type=float, default=0.07)
    parser.add_argument("--action-temperature", type=float, default=0.1)
    parser.add_argument("--gripper-weight", type=float, default=1.0)
    parser.add_argument("--rank-weight", type=float, default=0.5)
    parser.add_argument("--change-weight", type=float, default=0.25)
    parser.add_argument("--max-train-steps", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument(
        "--log-every",
        type=int,
        default=0,
        help="emit an additional step log every N updates; 0 keeps epoch-only logging",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.rollout_steps <= 0:
        raise ValueError("epochs, batch-size, and rollout-steps must be positive")
    if args.patience < 0:
        raise ValueError("patience must be non-negative")
    if args.num_workers < 0:
        raise ValueError("num-workers must be non-negative")
    candidate_counts = (
        args.action_positive_candidates
        + args.hard_negative_candidates
        + args.random_candidates
    )
    if min(
        args.action_positive_candidates,
        args.hard_negative_candidates,
        args.random_candidates,
        args.mining_batch_size,
    ) <= 0:
        raise ValueError("candidate counts and mining-batch-size must be positive")
    if args.latent_hard_pool < (
        args.action_positive_candidates + args.hard_negative_candidates
    ):
        raise ValueError("latent-hard-pool is too small")
    if args.rank_temperature <= 0.0 or args.action_temperature <= 0.0:
        raise ValueError("rank/action temperatures must be positive")
    if not 0.0 <= args.scheduled_sampling <= 1.0:
        raise ValueError("scheduled-sampling must be in [0, 1]")
    if args.rank_weight < 0.0 or args.change_weight < 0.0:
        raise ValueError("loss weights must be non-negative")

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"training output already exists: {output}")
    output.mkdir(parents=True)
    logger = setup_logging(output / "train.log", args.verbose)
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    logger.info(
        "device=%s torch=%s python=%s", device, torch.__version__, platform.python_version()
    )

    corpus = TransitionCorpus(args.oracle, args.features)
    splits, episode_splits = corpus.split_starts(args.rollout_steps, args.seed)
    normalization = normalization_statistics(corpus, splits["train"], args.rollout_steps)
    model_config = ModelConfig(
        latent_slots=corpus.latent_shape[0],
        latent_dim=corpus.latent_shape[1],
        vision_tokens=corpus.vision_shape[0],
        vision_dim=corpus.vision_shape[1],
        action_horizon=corpus.action_horizon,
        action_dim=corpus.oracle.actions.shape[-1],
        state_dim=corpus.oracle.states.shape[-1],
        num_tasks=len(corpus.task_to_local),
    )
    model = ObservationCentricPredictor(model_config)
    model.set_normalization(normalization)
    model.to(device)

    run_config = vars(args).copy()
    run_config.update(
        {
            "oracle": str(Path(args.oracle).resolve()),
            "features": str(Path(args.features).resolve()),
            "output": str(output),
            "model": model_config.to_dict(),
            "episode_splits": episode_splits,
            "action_rank_key_cache": {
                "enabled": bool(args.rank_weight),
                "location": ("gpu" if device.type == "cuda" else "cpu")
                if args.rank_weight
                else None,
                "dtype": ("bfloat16" if device.type == "cuda" else "float32")
                if args.rank_weight
                else None,
                "format": "unit_per_slot_exact_keys" if args.rank_weight else None,
            },
        }
    )
    report = parameter_report(model)
    dataset_summary = corpus.summary(args.rollout_steps, splits, episode_splits)
    atomic_write_json(output / "run_config.json", run_config)
    atomic_write_json(output / "normalization.json", normalization)
    atomic_write_json(output / "parameters.json", report)
    atomic_write_json(output / "dataset_summary.json", dataset_summary)
    logger.info(
        "model parameters=%s trainable=%s estimated_bf16=%.1f MiB",
        f"{report['parameters']:,}",
        f"{report['trainable_parameters']:,}",
        report["estimated_bf16_bytes"] / 2**20,
    )
    logger.info("split chains=%s episodes=%s", dataset_summary["split_chains"], episode_splits)
    logger.info(
        "objective weights: cosine=1.0 rank=%.3f change=%.3f",
        args.rank_weight,
        args.change_weight,
    )

    generator = torch.Generator().manual_seed(args.seed)
    worker_options = (
        {"persistent_workers": True, "prefetch_factor": 2}
        if args.num_workers
        else {}
    )
    train_loader = DataLoader(
        TransitionDataset(corpus, splits["train"], args.rollout_steps),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        generator=generator,
        **worker_options,
    )
    val_loader = DataLoader(
        TransitionDataset(corpus, splits["val"], args.rollout_steps),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        **worker_options,
    )
    candidate_rows = corpus.candidate_rows(splits["train"], args.rollout_steps)
    if len(np.unique(corpus.oracle.episode_index[candidate_rows])) < 2 and args.rank_weight:
        raise ValueError("rank distillation needs at least two candidate episodes")
    candidate_index = None
    if args.rank_weight:
        mining_started = time.time()
        logger.info(
            "mining action-rank candidates: queries=%d positives=%d hard=%d random=%d pool=%d",
            len(candidate_rows),
            args.action_positive_candidates,
            args.hard_negative_candidates,
            args.random_candidates,
            args.latent_hard_pool,
        )
        candidate_index = ActionRankCandidateIndex.build(
            corpus=corpus,
            candidate_rows=candidate_rows,
            action_std=np.asarray(normalization["action_std"], dtype=np.float32),
            device=device,
            action_positives=args.action_positive_candidates,
            hard_negatives=args.hard_negative_candidates,
            latent_hard_pool=args.latent_hard_pool,
            mining_batch_size=args.mining_batch_size,
            gripper_weight=args.gripper_weight,
        )
        candidate_index.save(
            output / "action_rank_candidates",
            {
                "schema_version": 1,
                "status": "complete",
                "candidate_rows": int(len(candidate_rows)),
                "candidates_per_query": int(candidate_counts),
                "action_positive_candidates": args.action_positive_candidates,
                "hard_negative_candidates": args.hard_negative_candidates,
                "random_candidates": args.random_candidates,
                "latent_hard_pool": args.latent_hard_pool,
                "action_temperature": args.action_temperature,
                "retrieval_temperature": args.rank_temperature,
                "gripper_weight": args.gripper_weight,
                "elapsed_seconds": time.time() - mining_started,
            },
        )
        logger.info("candidate mining complete: %.1fs", time.time() - mining_started)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    logger.info("loading exact validation retrieval database: %d rows", len(corpus.oracle.keys))
    database = load_database(corpus, device)
    rank_keys = None
    rank_actions = None
    if candidate_index is not None:
        rank_key_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        rank_keys = torch.nn.functional.normalize(
            database.view(
                len(corpus.oracle.keys), corpus.latent_shape[0], corpus.latent_shape[1]
            ),
            dim=-1,
        ).to(dtype=rank_key_dtype)
        rank_actions = torch.from_numpy(
            corpus.oracle.actions.astype(np.float32, copy=True)
        ).to(device)
        logger.info(
            "action-rank GPU cache: keys=%s/%s actions=%s/%s",
            tuple(rank_keys.shape),
            rank_keys.dtype,
            tuple(rank_actions.shape),
            rank_actions.dtype,
        )
    database_episode = torch.as_tensor(
        corpus.oracle.episode_index.astype(np.int64), device=device
    )
    action_std_np = np.asarray(normalization["action_std"], dtype=np.float32)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    steps_per_epoch = min(len(train_loader), args.max_train_steps or len(train_loader))
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = min(args.warmup_steps, max(0, total_steps // 4))

    def lr_multiplier(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    candidate_rng = np.random.RandomState(args.seed + 1)
    history: list[dict] = []
    best_score = (-float("inf"), -float("inf"), -float("inf"))
    best_validation: dict[str, float] = {}
    best_epoch = 0
    stale_epochs = 0
    global_step = 0
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_started = time.time()
        train_sums: dict[str, float] = {}
        train_samples = 0
        for batch_index, batch in enumerate(train_loader):
            if args.max_train_steps and batch_index >= args.max_train_steps:
                break
            batch = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            current = batch["tokens"][:, 0]
            total_loss = torch.zeros((), device=device)
            batch_metrics: dict[str, float] = {}
            for step in range(args.rollout_steps):
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    candidate_keys = None
                    candidate_actions = None
                    if candidate_index is not None:
                        if rank_keys is None or rank_actions is None:
                            raise RuntimeError("action-rank cache was not initialized")
                        chosen = candidate_index.select(
                            target_rows=batch["oracle_rows"][:, step + 1].cpu().numpy(),
                            target_episode=batch["episode"].cpu().numpy(),
                            database_episode=corpus.oracle.episode_index,
                            random_count=args.random_candidates,
                            rng=candidate_rng,
                        )
                        chosen_device = torch.as_tensor(
                            chosen, dtype=torch.long, device=device
                        )
                        candidate_keys = rank_keys[chosen_device]
                        candidate_actions = rank_actions[chosen_device]
                    output_value = predict_transition(model, batch, current, step)
                    step_loss, step_metrics = prediction_loss(
                        output=output_value,
                        target=batch["tokens"][:, step + 1],
                        previous=current,
                        candidate_keys=candidate_keys,
                        target_actions=batch["target_actions"][:, step],
                        candidate_actions=candidate_actions,
                        action_std=model.action_std,
                        retrieval_temperature=args.rank_temperature,
                        action_temperature=args.action_temperature,
                        gripper_weight=args.gripper_weight,
                        rank_weight=args.rank_weight,
                        change_weight=args.change_weight,
                    )
                total_loss = total_loss + step_loss / args.rollout_steps
                for name, value in step_metrics.items():
                    batch_metrics[name] = batch_metrics.get(name, 0.0) + value / args.rollout_steps
                    batch_metrics[f"step{step + 1}_{name}"] = value
                if step + 1 < args.rollout_steps:
                    use_prediction = (
                        torch.rand(len(current), device=device) < args.scheduled_sampling
                    )[:, None, None]
                    current = torch.where(
                        use_prediction,
                        final_tokens(output_value).detach(),
                        batch["tokens"][:, step + 1],
                    )
            if not torch.isfinite(total_loss):
                raise FloatingPointError(f"non-finite loss at epoch={epoch} batch={batch_index}")
            total_loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
            scheduler.step()
            global_step += 1
            batch_metrics["gradient_norm"] = float(gradient_norm)
            accumulate(train_sums, batch_metrics, len(current))
            train_samples += len(current)
            if args.log_every and (global_step == 1 or global_step % args.log_every == 0):
                logger.info(
                    "epoch=%d step=%d/%d global=%d loss=%.4f cos=%.4f "
                    "persist=%.4f gain=%+.4f change_cos=%.4f change_loss=%.4f "
                    "rank=%.4f action_dist=%.4f/%.4f entropy=%.3f update=%.3f "
                    "lr=%.2e grad=%.3f",
                    epoch,
                    batch_index + 1,
                    steps_per_epoch,
                    global_step,
                    batch_metrics["loss"],
                    batch_metrics["cosine"],
                    batch_metrics["persistence_cosine"],
                    batch_metrics["cosine_gain"],
                    batch_metrics["change_cosine"],
                    batch_metrics["change_loss"],
                    batch_metrics["rank_loss"],
                    batch_metrics["action_selected_distance"],
                    batch_metrics["action_best_distance"],
                    batch_metrics["action_teacher_entropy"],
                    batch_metrics["update_norm"],
                    scheduler.get_last_lr()[0],
                    float(gradient_norm),
                )

        train_metrics = average(train_sums, train_samples)
        validation = validate(
            model,
            val_loader,
            corpus,
            database,
            database_episode,
            action_std_np,
            device,
            args.max_val_batches,
        )
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "learning_rate": scheduler.get_last_lr()[0],
            "epoch_seconds": time.time() - epoch_started,
            "elapsed_seconds": time.time() - started,
            "train": train_metrics,
            "validation": validation,
        }
        history.append(record)
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        flat = {
            "epoch": epoch,
            "global_step": global_step,
            "learning_rate": record["learning_rate"],
            "train_loss": train_metrics["loss"],
            "train_cosine": train_metrics["cosine"],
            "train_cosine_gain": train_metrics["cosine_gain"],
            "val_loss": validation["loss"],
            "val_cosine": validation["cosine"],
            "val_persistence_cosine": validation["persistence_cosine"],
            "val_cosine_gain": validation["cosine_gain"],
            "val_change_cosine": validation["change_cosine"],
            "val_action_rmse": validation["retrieval_action_rmse"],
            "val_gripper_agreement": validation["retrieval_gripper_agreement"],
            "epoch_seconds": record["epoch_seconds"],
        }
        with (output / "history.csv").open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat))
            if epoch == 1:
                writer.writeheader()
            writer.writerow(flat)

        current_score = (
            -validation["retrieval_action_rmse"],
            validation["retrieval_gripper_agreement"],
            validation["cosine"],
        )
        is_best = current_score > best_score
        if is_best:
            best_score = current_score
            best_epoch = epoch
            stale_epochs = 0
            best_validation = {
                "action_zscore_rmse": validation["retrieval_action_rmse"],
                "gripper_agreement": validation["retrieval_gripper_agreement"],
                "cosine": validation["cosine"],
            }
        else:
            stale_epochs += 1
        payload = checkpoint_payload(
            model, model_config, run_config, normalization, epoch, best_validation, history
        )
        atomic_torch_save(output / "checkpoints" / "last.pt", payload)
        if is_best:
            atomic_torch_save(output / "checkpoints" / "best.pt", payload)
        logger.info(
            "epoch=%d done train_loss=%.4f val_cos=%.4f val_action=%.4f "
            "val_grip=%.4f val_gain=%+.4f best_action=%.4f seconds=%.1f%s",
            epoch,
            train_metrics["loss"],
            validation["cosine"],
            validation["retrieval_action_rmse"],
            validation["retrieval_gripper_agreement"],
            validation["cosine_gain"],
            best_validation["action_zscore_rmse"],
            record["epoch_seconds"],
            " [best]" if is_best else "",
        )
        if args.patience and stale_epochs >= args.patience:
            logger.info(
                "early stopping: no validation improvement for %d epochs "
                "(best_epoch=%d)",
                stale_epochs,
                best_epoch,
            )
            break

    summary = {
        "status": "complete",
        "epochs": args.epochs,
        "epochs_completed": len(history),
        "early_stopped": len(history) < args.epochs,
        "patience": args.patience,
        "global_steps": global_step,
        "best_epoch": best_epoch,
        "best_validation": best_validation,
        "best_checkpoint": str(output / "checkpoints" / "best.pt"),
        "last_checkpoint": str(output / "checkpoints" / "last.pt"),
        "elapsed_seconds": time.time() - started,
    }
    atomic_write_json(output / "summary.json", summary)
    logger.info("training complete: %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
