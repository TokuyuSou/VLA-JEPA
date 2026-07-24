"""Forward/backward and replacement-interface checks for the single-stage model."""

from __future__ import annotations

import json

import torch

from examples.LIBERO.latent_predictor.utils import parameter_report
from examples.LIBERO.observation_centric_predictor.action_rank import (
    action_chunk_distance,
    action_rank_distillation,
    retrieval_scores,
)
from examples.LIBERO.observation_centric_predictor.config import ModelConfig
from examples.LIBERO.observation_centric_predictor.model import ObservationCentricPredictor
from examples.LIBERO.observation_centric_predictor.objective import prediction_loss


def main() -> int:
    torch.manual_seed(0)
    config = ModelConfig(
        latent_slots=4,
        latent_dim=32,
        vision_tokens=6,
        vision_dim=8,
        action_horizon=3,
        action_dim=7,
        state_dim=4,
        d_model=16,
        heads=4,
        layers=2,
        ffn_dim=32,
        dropout=0.0,
        num_tasks=2,
    )
    model = ObservationCentricPredictor(config)
    batch = 3
    previous = torch.nn.functional.normalize(torch.randn(batch, 4, 32), dim=-1)
    target = torch.nn.functional.normalize(torch.randn(batch, 4, 32), dim=-1)
    arguments = {
        "previous_tokens": previous,
        "actions": torch.randn(batch, 3, 7),
        "state_before": torch.randn(batch, 4),
        "state_after": torch.randn(batch, 4),
        "vision_before": torch.randn(batch, 6, 8),
        "vision_after": torch.randn(batch, 6, 8),
        "task_id": torch.tensor([0, 1, 0]),
        "delta_state": torch.randn(batch, 4),
    }
    output = model(**arguments)
    unit_candidates = torch.nn.functional.normalize(
        torch.randn(batch, 5, 4, 32), dim=-1
    )
    candidate_keys = unit_candidates
    target_actions = torch.randn(batch, 3, 7)
    candidate_actions = torch.randn(batch, 5, 3, 7)
    loss, metrics = prediction_loss(
        output=output,
        target=target,
        previous=previous,
        candidate_keys=candidate_keys,
        target_actions=target_actions,
        candidate_actions=candidate_actions,
        action_std=torch.ones(7),
    )
    loss.backward()
    controlled_candidates = torch.zeros(1, 3, 2, 4)
    controlled_candidates[0, 0, :, 0] = 1.0
    controlled_candidates[0, 1, :, 1] = 1.0
    controlled_candidates[0, 2, :, 2] = 1.0
    controlled_target_actions = torch.zeros(1, 3, 7)
    controlled_target_actions[..., 6] = 1.0
    controlled_candidate_actions = controlled_target_actions[:, None].repeat(1, 3, 1, 1)
    controlled_candidate_actions[:, 1, :, :6] = 3.0
    controlled_candidate_actions[:, 1, :, 6] = -1.0
    controlled_candidate_actions[:, 2, :, :6] = 1.0
    controlled_distances = action_chunk_distance(
        controlled_candidate_actions,
        controlled_target_actions[:, None],
        torch.ones(7),
        gripper_weight=1.0,
    )
    aligned_rank, _ = action_rank_distillation(
        controlled_candidates[:, 0],
        controlled_target_actions,
        controlled_candidates,
        controlled_candidate_actions,
        torch.ones(7),
        retrieval_temperature=0.1,
        action_temperature=0.1,
        gripper_weight=1.0,
    )
    misaligned_rank, _ = action_rank_distillation(
        controlled_candidates[:, 1],
        controlled_target_actions,
        controlled_candidates,
        controlled_candidate_actions,
        torch.ones(7),
        retrieval_temperature=0.1,
        action_temperature=0.1,
        gripper_weight=1.0,
    )
    normalized_prediction = torch.nn.functional.normalize(previous, dim=-1)
    old_scores = torch.einsum(
        "bsd,bcsd->bc", normalized_prediction, unit_candidates
    ) / config.latent_slots
    gpu_cache_scores = retrieval_scores(normalized_prediction, candidate_keys)
    checks = {
        "finite_loss": bool(torch.isfinite(loss)),
        "tokens_shape": list(output["tokens"].shape),
        "update_shape": list(output["update"].shape),
        "final_output_alias": bool(
            output["tokens"].data_ptr() == output["corrected_tokens"].data_ptr()
        ),
        "token_norm_max_error": float(
            (output["tokens"].norm(dim=-1) - 1.0).abs().max()
        ),
        "finite_gradients": bool(
            all(
                parameter.grad is None or torch.isfinite(parameter.grad).all()
                for parameter in model.parameters()
            )
        ),
        "latest_observation_has_gradient": bool(
            model.vision_proj.weight.grad is not None
            and model.vision_proj.weight.grad.abs().sum() > 0
        ),
        "previous_latent_has_gradient": bool(
            model.latent_proj.weight.grad is not None
            and model.latent_proj.weight.grad.abs().sum() > 0
        ),
        "exact_action_has_zero_distance": bool(controlled_distances[0, 0] == 0),
        "far_action_has_larger_distance": bool(
            controlled_distances[0, 1] > controlled_distances[0, 2]
            > controlled_distances[0, 0]
        ),
        "aligned_retrieval_has_lower_rank_loss": bool(aligned_rank < misaligned_rank),
        "gpu_cache_score_max_error": float(
            (old_scores - gpu_cache_scores).abs().max()
        ),
        "gpu_cache_top1_match": bool(
            torch.equal(old_scores.argmax(dim=1), gpu_cache_scores.argmax(dim=1))
        ),
        "metrics": metrics,
        "small_model": parameter_report(model),
        "default_model": parameter_report(ObservationCentricPredictor(ModelConfig())),
    }
    if not all(
        checks[name]
        for name in (
            "finite_loss",
            "finite_gradients",
            "latest_observation_has_gradient",
            "previous_latent_has_gradient",
            "exact_action_has_zero_distance",
            "far_action_has_larger_distance",
            "aligned_retrieval_has_lower_rank_loss",
            "gpu_cache_top1_match",
            "final_output_alias",
        )
    ):
        raise AssertionError(checks)
    if checks["token_norm_max_error"] > 1e-5:
        raise AssertionError(checks)
    if checks["gpu_cache_score_max_error"] > 1e-6:
        raise AssertionError(checks)
    print(json.dumps(checks, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
