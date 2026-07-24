"""Cosine-only, task-balanced training over a manifest of transition caches."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from examples.LIBERO.latent_predictor.utils import (
    atomic_torch_save, atomic_write_json, parameter_report, seed_everything, setup_logging,
)
from examples.LIBERO.observation_centric_predictor.config import ModelConfig
from examples.LIBERO.observation_centric_predictor.model import ObservationCentricPredictor
from examples.LIBERO.observation_centric_predictor.multitask_data import (
    MultiTaskCorpora, TaskBalancedBatchSampler, concat_task_datasets,
)
from examples.LIBERO.observation_centric_predictor.objective import prediction_loss
from examples.LIBERO.observation_centric_predictor.runtime import final_tokens, predict_transition
from examples.LIBERO.exact_retrieval import load_database, retrieve


def accumulate(sums, values, weight):
    for name, value in values.items():
        sums[name] = sums.get(name, 0.0) + float(value) * weight


def average(sums, samples):
    return {name: value / max(samples, 1) for name, value in sums.items()}


@torch.inference_mode()
def validate_task(model, loader, task, device, max_batches):
    model.eval()
    database = load_database(task.corpus, device)
    database_episode = torch.as_tensor(task.corpus.oracle.episode_index.astype(np.int64), device=device)
    action_std = model.action_std.float().cpu().numpy()
    sums, samples = {}, 0
    try:
        for batch_index, batch in enumerate(loader):
            if max_batches and batch_index >= max_batches:
                break
            batch = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
            current = batch["tokens"][:, 0]
            batch_size = len(current)
            for step in range(batch["actions"].shape[1]):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    output = predict_transition(model, batch, current, step)
                    _, metrics = prediction_loss(output, batch["tokens"][:, step + 1], current,
                        None, None, None, None, rank_weight=0.0, change_weight=0.0)
                rows, _ = retrieve(final_tokens(output), batch["episode"], database, database_episode, top_k=1)
                predicted_actions = task.corpus.oracle.actions[rows[:, 0].cpu().numpy()]
                target_actions = batch["target_actions"][:, step].cpu().numpy()
                rmse = np.sqrt(np.mean(((predicted_actions - target_actions) / action_std) ** 2, axis=(1, 2)))
                gripper = (predicted_actions[..., 6] == target_actions[..., 6]).mean(axis=1)
                metrics["retrieval_action_rmse"] = float(rmse.mean())
                metrics["retrieval_gripper_agreement"] = float(gripper.mean())
                accumulate(sums, metrics, batch_size / batch["actions"].shape[1])
                current = final_tokens(output)
            samples += batch_size
    finally:
        del database, database_episode
        if device.type == "cuda": torch.cuda.empty_cache()
    return average(sums, samples)


def macro_average(per_task):
    names = next(iter(per_task.values())).keys()
    return {name: float(np.mean([metrics[name] for metrics in per_task.values()])) for name in names}


def checkpoint(model, config, run_config, normalization, epoch, best_validation, history):
    return {"schema_version": 1, "purpose": "vla_jepa_observation_centric_transition_predictor",
            "model_config": config.to_dict(), "run_config": run_config,
            "normalization": normalization, "epoch": epoch,
            "best_validation": best_validation, "history": history,
            "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--scheduled-sampling", type=float, default=0.5)
    parser.add_argument("--max-update-norm", type=float, default=1.25)
    parser.add_argument("--max-train-steps", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.rollout_steps, args.max_update_norm) <= 0:
        raise ValueError("epochs, patience, batch-size and rollout-steps must be positive")
    if not 0 <= args.scheduled_sampling <= 1 or args.num_workers < 0:
        raise ValueError("invalid scheduled-sampling or num-workers")
    output = args.output.resolve()
    if output.exists(): raise FileExistsError(f"training output already exists: {output}")
    output.mkdir(parents=True)
    logger = setup_logging(output / "train.log", args.verbose)
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda": torch.cuda.set_device(device)
    logger.info("device=%s torch=%s python=%s", device, torch.__version__, platform.python_version())

    corpora = MultiTaskCorpora(args.manifest, args.data_root)
    splits, episode_splits = corpora.splits(args.rollout_steps, args.seed)
    normalization = corpora.normalization(splits, args.rollout_steps)
    train_parts = corpora.datasets(splits, "train", args.rollout_steps)
    val_parts = corpora.datasets(splits, "val", args.rollout_steps)
    batch_sampler = TaskBalancedBatchSampler([len(value) for value in train_parts], args.batch_size, args.seed)
    worker_options = {"persistent_workers": True, "prefetch_factor": 2} if args.num_workers else {}
    train_loader = DataLoader(concat_task_datasets(train_parts), batch_sampler=batch_sampler,
        num_workers=args.num_workers, pin_memory=device.type == "cuda", **worker_options)
    val_loaders = [DataLoader(value, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda", **worker_options) for value in val_parts]

    config = ModelConfig(latent_slots=corpora.latent_shape[0], latent_dim=corpora.latent_shape[1],
        vision_tokens=corpora.vision_shape[0], vision_dim=corpora.vision_shape[1],
        action_horizon=corpora.action_horizon, action_dim=corpora.action_dim,
        state_dim=corpora.state_dim, num_tasks=len(corpora.tasks),
        max_update_norm=args.max_update_norm)
    model = ObservationCentricPredictor(config); model.set_normalization(normalization); model.to(device)
    report = parameter_report(model)
    summary = corpora.summary(splits, episode_splits, args.rollout_steps)
    run_config = vars(args).copy()
    run_config.update({"manifest": corpora.manifest, "model": config.to_dict(),
                       "episode_splits": episode_splits, "loss": {"cosine": 1.0, "rank": 0.0, "change": 0.0},
                       "sampling": "task_balanced_round_robin", "steps_per_epoch": len(batch_sampler)})
    for name, value in list(run_config.items()):
        if isinstance(value, Path): run_config[name] = str(value.resolve())
    atomic_write_json(output / "run_config.json", run_config)
    atomic_write_json(output / "normalization.json", normalization)
    atomic_write_json(output / "parameters.json", report)
    atomic_write_json(output / "dataset_summary.json", summary)
    logger.info("tasks=%d parameters=%s train_chains=%s batches=%d", len(corpora.tasks),
        f"{report['parameters']:,}", [len(value) for value in train_parts], len(batch_sampler))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    steps_per_epoch = min(len(train_loader), args.max_train_steps or len(train_loader))
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup = min(args.warmup_steps, total_steps // 4)
    def multiplier(step):
        if warmup and step < warmup: return (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return .5 * (1 + math.cos(math.pi * min(max(progress, 0), 1)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    history, best_validation, best_score = [], {}, (-float("inf"),) * 3
    stale = global_step = 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train(); epoch_started = time.time(); sums = {}; samples = 0
        for batch_index, batch in enumerate(train_loader):
            if args.max_train_steps and batch_index >= args.max_train_steps: break
            batch = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
            optimizer.zero_grad(set_to_none=True); current = batch["tokens"][:, 0]; total_loss = torch.zeros((), device=device); metrics = {}
            for step in range(args.rollout_steps):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    output_value = predict_transition(model, batch, current, step)
                    step_loss, step_metrics = prediction_loss(output_value, batch["tokens"][:, step + 1], current,
                        None, None, None, None, rank_weight=0.0, change_weight=0.0)
                total_loss += step_loss / args.rollout_steps
                for name, value in step_metrics.items(): metrics[name] = metrics.get(name, 0) + value / args.rollout_steps
                if step + 1 < args.rollout_steps:
                    use_prediction = (torch.rand(len(current), device=device) < args.scheduled_sampling)[:, None, None]
                    current = torch.where(use_prediction, final_tokens(output_value).detach(), batch["tokens"][:, step + 1])
            total_loss.backward(); grad = torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step(); scheduler.step(); global_step += 1
            metrics["gradient_norm"] = float(grad); accumulate(sums, metrics, len(current)); samples += len(current)
            if global_step == 1 or global_step % args.log_every == 0:
                logger.info("epoch=%d step=%d/%d global=%d loss=%.4f cos=%.4f persist=%.4f gain=%+.4f update=%.3f lr=%.2e grad=%.3f",
                    epoch, batch_index + 1, steps_per_epoch, global_step, metrics["loss"], metrics["cosine"],
                    metrics["persistence_cosine"], metrics["cosine_gain"], metrics["update_norm"], scheduler.get_last_lr()[0], float(grad))
        train_metrics = average(sums, samples)
        per_task = {str(task.task_id): validate_task(model, loader, task, device, args.max_val_batches)
                    for task, loader in zip(corpora.tasks, val_loaders)}
        macro = macro_average(per_task)
        record = {"epoch": epoch, "global_step": global_step, "learning_rate": scheduler.get_last_lr()[0],
                  "epoch_seconds": time.time() - epoch_started, "elapsed_seconds": time.time() - started,
                  "train": train_metrics, "validation_macro": macro, "validation_by_task": per_task}
        history.append(record)
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream: stream.write(json.dumps(record) + "\n")
        flat = {"epoch": epoch, "global_step": global_step, "learning_rate": record["learning_rate"],
                "train_loss": train_metrics["loss"], "train_cosine": train_metrics["cosine"],
                "val_macro_cosine": macro["cosine"], "val_macro_action_rmse": macro["retrieval_action_rmse"],
                "val_macro_gripper": macro["retrieval_gripper_agreement"], "epoch_seconds": record["epoch_seconds"]}
        with (output / "history.csv").open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat));
            if epoch == 1: writer.writeheader()
            writer.writerow(flat)
        score = (-macro["retrieval_action_rmse"], macro["retrieval_gripper_agreement"], macro["cosine"])
        is_best = score > best_score
        if is_best:
            best_score = score; stale = 0
            best_validation = {"macro": macro, "by_task": per_task, "epoch": epoch}
        else: stale += 1
        payload = checkpoint(model, config, run_config, normalization, epoch, best_validation, history)
        atomic_torch_save(output / "checkpoints" / "last.pt", payload)
        if is_best: atomic_torch_save(output / "checkpoints" / "best.pt", payload)
        logger.info("epoch=%d done val_macro_cos=%.4f action=%.4f grip=%.4f best_epoch=%d seconds=%.1f%s",
            epoch, macro["cosine"], macro["retrieval_action_rmse"], macro["retrieval_gripper_agreement"],
            best_validation["epoch"], record["epoch_seconds"], " BEST" if is_best else "")
        if stale >= args.patience:
            logger.info("early stopping after %d epochs without improvement", stale); break
    final = {"status": "complete", "epochs_completed": len(history), "global_steps": global_step,
             "elapsed_seconds": time.time() - started, "best_validation": best_validation,
             "best_checkpoint": str(output / "checkpoints" / "best.pt")}
    atomic_write_json(output / "summary.json", final); logger.info("training complete: %s", final)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
