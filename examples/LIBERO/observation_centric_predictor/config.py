"""Configuration for the observation-centric transition predictor."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class ModelConfig:
    latent_slots: int = 32
    latent_dim: int = 2048
    vision_tokens: int = 98
    vision_dim: int = 192
    action_horizon: int = 7
    action_dim: int = 7
    state_dim: int = 8
    d_model: int = 256
    heads: int = 8
    layers: int = 4
    ffn_dim: int = 1024
    dropout: float = 0.1
    num_tasks: int = 1
    max_update_norm: float = 1.25

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "ModelConfig":
        allowed = {field.name for field in fields(cls)}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"unknown ModelConfig fields: {sorted(unknown)}")
        return cls(**value)
