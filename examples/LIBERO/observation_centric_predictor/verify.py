"""Forward/backward and interface checks for the suite-wide single-stage model."""

from __future__ import annotations

import json

import torch

from examples.LIBERO.latent_predictor.utils import parameter_report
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
    loss, metrics = prediction_loss(
        output=output,
        target=target,
        previous=previous,
        candidate_keys=None,
        target_actions=None,
        candidate_actions=None,
        action_std=None,
        rank_weight=0.0,
        change_weight=0.0,
    )
    loss.backward()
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
            "final_output_alias",
        )
    ):
        raise AssertionError(checks)
    if checks["token_norm_max_error"] > 1e-5:
        raise AssertionError(checks)
    print(json.dumps(checks, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
