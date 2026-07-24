"""Single-stage correction of a previous latent from the latest observation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class ObservationCentricPredictor(nn.Module):
    """Predict ``z[t+1]`` as one observation-conditioned residual from ``z[t]``.

    The signature intentionally matches the two-stage latent predictor so the model
    can replace it at a transition call site. ``vision_before`` is validated but not
    encoded: the previous embodied tokens are the compact representation of the old
    observation, while the full visual memory is reserved for the latest observation.
    """

    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        c = config

        self.latent_norm = nn.LayerNorm(c.latent_dim)
        self.latent_proj = nn.Linear(c.latent_dim, c.d_model)
        self.vision_norm = nn.LayerNorm(c.vision_dim)
        self.vision_proj = nn.Linear(c.vision_dim, c.d_model)
        self.action_proj = nn.Linear(c.action_dim, c.d_model)
        self.transition_state_proj = nn.Sequential(
            nn.Linear(c.state_dim * 3, c.d_model),
            nn.GELU(),
            nn.Linear(c.d_model, c.d_model),
        )
        self.task_embedding = nn.Embedding(c.num_tasks, c.d_model)

        self.slot_position = nn.Parameter(torch.randn(1, c.latent_slots, c.d_model) * 0.02)
        self.vision_position = nn.Parameter(torch.randn(1, c.vision_tokens, c.d_model) * 0.02)
        self.action_position = nn.Parameter(torch.randn(1, c.action_horizon, c.d_model) * 0.02)
        self.query_type = nn.Parameter(torch.randn(1, 1, c.d_model) * 0.02)
        self.memory_types = nn.Parameter(torch.randn(4, 1, c.d_model) * 0.02)

        layer = nn.TransformerDecoderLayer(
            d_model=c.d_model,
            nhead=c.heads,
            dim_feedforward=c.ffn_dim,
            dropout=c.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            layer, num_layers=c.layers, norm=nn.LayerNorm(c.d_model)
        )
        self.latent_update = nn.Linear(c.d_model, c.latent_dim)

        self.register_buffer("action_mean", torch.zeros(c.action_dim))
        self.register_buffer("action_std", torch.ones(c.action_dim))
        self.register_buffer("state_mean", torch.zeros(c.state_dim))
        self.register_buffer("state_std", torch.ones(c.state_dim))
        self.register_buffer("delta_state_mean", torch.zeros(c.state_dim))
        self.register_buffer("delta_state_std", torch.ones(c.state_dim))

        # Start close to persistence without a gate that can collapse to zero.
        nn.init.normal_(self.latent_update.weight, std=1e-4)
        nn.init.zeros_(self.latent_update.bias)

    @torch.no_grad()
    def set_normalization(self, statistics: dict) -> None:
        for name in (
            "action_mean",
            "action_std",
            "state_mean",
            "state_std",
            "delta_state_mean",
            "delta_state_std",
        ):
            value = torch.as_tensor(statistics[name], dtype=getattr(self, name).dtype)
            if value.shape != getattr(self, name).shape:
                raise ValueError(f"normalization {name} has shape {value.shape}")
            getattr(self, name).copy_(value)

    def _validate_inputs(
        self,
        previous_tokens: torch.Tensor,
        actions: torch.Tensor,
        state_before: torch.Tensor,
        state_after: torch.Tensor,
        vision_before: torch.Tensor,
        vision_after: torch.Tensor,
        task_id: torch.Tensor,
        delta_state: torch.Tensor,
    ) -> None:
        c = self.config
        batch = len(previous_tokens)
        expected = {
            "previous_tokens": (batch, c.latent_slots, c.latent_dim),
            "actions": (batch, c.action_horizon, c.action_dim),
            "state_before": (batch, c.state_dim),
            "state_after": (batch, c.state_dim),
            "vision_before": (batch, c.vision_tokens, c.vision_dim),
            "vision_after": (batch, c.vision_tokens, c.vision_dim),
            "task_id": (batch,),
            "delta_state": (batch, c.state_dim),
        }
        values = {
            "previous_tokens": previous_tokens,
            "actions": actions,
            "state_before": state_before,
            "state_after": state_after,
            "vision_before": vision_before,
            "vision_after": vision_after,
            "task_id": task_id,
            "delta_state": delta_state,
        }
        for name, shape in expected.items():
            if tuple(values[name].shape) != shape:
                raise ValueError(f"{name} {tuple(values[name].shape)} != {shape}")

    def forward(
        self,
        previous_tokens: torch.Tensor,
        actions: torch.Tensor,
        state_before: torch.Tensor,
        state_after: torch.Tensor,
        vision_before: torch.Tensor,
        vision_after: torch.Tensor,
        task_id: torch.Tensor,
        delta_state: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        self._validate_inputs(
            previous_tokens,
            actions,
            state_before,
            state_after,
            vision_before,
            vision_after,
            task_id,
            delta_state,
        )
        del vision_before  # z[t] is the representation of the previous observation.
        c = self.config
        previous_tokens = F.normalize(previous_tokens, dim=-1)
        action_z = (actions - self.action_mean) / self.action_std
        state_before_z = (state_before - self.state_mean) / self.state_std
        state_after_z = (state_after - self.state_mean) / self.state_std
        delta_state_z = (delta_state - self.delta_state_mean) / self.delta_state_std

        query = (
            self.latent_proj(self.latent_norm(previous_tokens))
            + self.slot_position
            + self.query_type
        )
        latest_vision = (
            self.vision_proj(self.vision_norm(vision_after))
            + self.vision_position
            + self.memory_types[0]
        )
        action_memory = (
            self.action_proj(action_z)
            + self.action_position
            + self.memory_types[1]
        )
        transition_state = self.transition_state_proj(
            torch.cat([state_before_z, state_after_z, delta_state_z], dim=-1)
        )[:, None] + self.memory_types[2]
        task = self.task_embedding(task_id)[:, None] + self.memory_types[3]
        memory = torch.cat([latest_vision, action_memory, transition_state, task], dim=1)

        hidden = self.decoder(query, memory)
        raw_update = self.latent_update(hidden)
        raw_norm = raw_update.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        bounded_norm = c.max_update_norm * torch.tanh(raw_norm / c.max_update_norm)
        update_scale = (bounded_norm / raw_norm).to(raw_update.dtype)
        update = raw_update * update_scale
        tokens = F.normalize(previous_tokens + update, dim=-1)
        return {
            "tokens": tokens,
            # Compatibility alias for inference call sites that consume the
            # final output of the existing two-stage predictor.
            "corrected_tokens": tokens,
            "update": update,
            "update_norm": update.float().norm(dim=-1).mean(dim=-1),
        }
