"""Shared transition call used by training and offline evaluation."""

from __future__ import annotations

import torch

from .model import ObservationCentricPredictor


def final_tokens(output: dict[str, torch.Tensor]) -> torch.Tensor:
    """Read the common final-token key shared with the two-stage predictor."""

    return output["corrected_tokens"]


def predict_transition(
    model: ObservationCentricPredictor,
    batch: dict[str, torch.Tensor],
    previous_tokens: torch.Tensor,
    step: int,
) -> dict[str, torch.Tensor]:
    return model(
        previous_tokens=previous_tokens,
        actions=batch["actions"][:, step],
        state_before=batch["states"][:, step],
        state_after=batch["states"][:, step + 1],
        vision_before=batch["vision"][:, step],
        vision_after=batch["vision"][:, step + 1],
        task_id=batch["task_id"],
        delta_state=batch["delta_states"][:, step],
    )
