"""Retrieval-aligned objectives for embodied latent prediction."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def tokenwise_cosine(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = F.normalize(prediction.float(), dim=-1)
    target = F.normalize(target.float(), dim=-1)
    return (prediction * target).sum(dim=-1).mean(dim=-1)


def listwise_rank_distillation(
    prediction: torch.Tensor,
    target: torch.Tensor,
    candidates: torch.Tensor,
    query_episode: torch.Tensor,
    candidate_episode: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, int]:
    """Match exact-token retrieval scores over cross-episode candidates."""

    prediction = F.normalize(prediction.float(), dim=-1)
    target = F.normalize(target.float(), dim=-1)
    candidates = F.normalize(candidates.float(), dim=-1)
    teacher = torch.einsum("bsd,csd->bc", target, candidates) / target.shape[1]
    student = torch.einsum("bsd,csd->bc", prediction, candidates) / prediction.shape[1]
    valid_candidate = query_episode[:, None] != candidate_episode[None, :]
    valid_row = valid_candidate.any(dim=1)
    if not valid_row.any():
        return prediction.sum() * 0.0, 0
    # A finite sentinel keeps log_softmax finite. Using -inf here makes the
    # otherwise valid KL contain an indeterminate 0 * -inf term on some PyTorch
    # versions.
    teacher = teacher[valid_row].masked_fill(~valid_candidate[valid_row], -1e9)
    student = student[valid_row].masked_fill(~valid_candidate[valid_row], -1e9)
    teacher_probability = F.softmax(teacher / temperature, dim=1).detach()
    student_log_probability = F.log_softmax(student / temperature, dim=1)
    loss = F.kl_div(student_log_probability, teacher_probability, reduction="batchmean")
    return loss, int(valid_row.sum())


def transition_loss(
    output: dict[str, torch.Tensor],
    target_tokens: torch.Tensor,
    target_delta_state_z: torch.Tensor,
    candidates: torch.Tensor | None,
    query_episode: torch.Tensor,
    candidate_episode: torch.Tensor | None,
    rank_temperature: float = 0.07,
    prior_weight: float = 0.25,
    rank_weight: float = 0.5,
    effect_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    prior_cosine = tokenwise_cosine(output["prior_tokens"], target_tokens)
    corrected_cosine = tokenwise_cosine(output["corrected_tokens"], target_tokens)
    cosine_loss = 1.0 - corrected_cosine.mean()
    prior_loss = 1.0 - prior_cosine.mean()
    effect_loss = F.smooth_l1_loss(output["delta_state_prediction"].float(), target_delta_state_z.float())
    rank_loss = cosine_loss.new_zeros(())
    valid_rank_rows = 0
    if candidates is not None and candidate_episode is not None and rank_weight:
        rank_loss, valid_rank_rows = listwise_rank_distillation(
            output["corrected_tokens"],
            target_tokens,
            candidates,
            query_episode,
            candidate_episode,
            rank_temperature,
        )
    loss = cosine_loss + prior_weight * prior_loss + rank_weight * rank_loss + effect_weight * effect_loss
    metrics = {
        "loss": float(loss.detach()),
        "corrected_cosine": float(corrected_cosine.mean().detach()),
        "prior_cosine": float(prior_cosine.mean().detach()),
        "rank_loss": float(rank_loss.detach()),
        "effect_loss": float(effect_loss.detach()),
        "valid_rank_rows": float(valid_rank_rows),
        "prior_gate": float(output["prior_gate"].mean().detach()),
        "correction_gate": float(output["correction_gate"].mean().detach()),
    }
    return loss, metrics
