"""Correction- and retrieval-aligned objective for the single-stage model."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from examples.LIBERO.latent_predictor.losses import tokenwise_cosine
from examples.LIBERO.observation_centric_predictor.action_rank import (
    action_rank_distillation,
)


def correction_direction_cosine(
    prediction: torch.Tensor,
    target: torch.Tensor,
    previous: torch.Tensor,
) -> torch.Tensor:
    predicted_change = prediction.float() - previous.float()
    target_change = target.float() - previous.float()
    return (
        F.normalize(predicted_change, dim=-1)
        * F.normalize(target_change, dim=-1)
    ).sum(dim=-1).mean(dim=-1)


def prediction_loss(
    output: dict[str, torch.Tensor],
    target: torch.Tensor,
    previous: torch.Tensor,
    candidate_keys: torch.Tensor | None,
    target_actions: torch.Tensor | None,
    candidate_actions: torch.Tensor | None,
    action_std: torch.Tensor | None,
    retrieval_temperature: float = 0.07,
    action_temperature: float = 0.1,
    gripper_weight: float = 1.0,
    rank_weight: float = 0.5,
    change_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    prediction = output["tokens"]
    cosine = tokenwise_cosine(prediction, target)
    persistence_cosine = tokenwise_cosine(previous, target)
    change_cosine = correction_direction_cosine(prediction, target, previous)
    cosine_loss = 1.0 - cosine.mean()
    # Sum over latent dimensions, then average slots and batch. This has a
    # bounded gradient even when the initial predicted update is nearly zero.
    change_loss = F.smooth_l1_loss(
        prediction.float() - previous.float(),
        target.float() - previous.float(),
        reduction="none",
    ).sum(dim=-1).mean()
    rank_loss = cosine_loss.new_zeros(())
    rank_metrics = {
        "action_teacher_entropy": cosine_loss.new_zeros(()),
        "action_best_distance": cosine_loss.new_zeros(()),
        "action_selected_distance": cosine_loss.new_zeros(()),
    }
    if candidate_keys is not None and rank_weight:
        if target_actions is None or candidate_actions is None or action_std is None:
            raise ValueError("action-rank loss needs target/candidate actions and action_std")
        rank_loss, rank_metrics = action_rank_distillation(
            prediction,
            target_actions,
            candidate_keys,
            candidate_actions,
            action_std,
            retrieval_temperature,
            action_temperature,
            gripper_weight,
        )
    loss = cosine_loss + rank_weight * rank_loss + change_weight * change_loss
    return loss, {
        "loss": float(loss.detach()),
        "cosine": float(cosine.mean().detach()),
        "persistence_cosine": float(persistence_cosine.mean().detach()),
        "cosine_gain": float((cosine - persistence_cosine).mean().detach()),
        "change_cosine": float(change_cosine.mean().detach()),
        "change_loss": float(change_loss.detach()),
        "rank_loss": float(rank_loss.detach()),
        "action_teacher_entropy": float(rank_metrics["action_teacher_entropy"].detach()),
        "action_best_distance": float(rank_metrics["action_best_distance"].detach()),
        "action_selected_distance": float(
            rank_metrics["action_selected_distance"].detach()
        ),
        "update_norm": float(output["update_norm"].mean().detach()),
    }
