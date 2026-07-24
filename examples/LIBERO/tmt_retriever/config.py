"""Small, serializable configuration for the LIBERO TMT encoder."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class ModelConfig:
    feature_dim: int = 192
    image_tokens: int = 98
    effect_tokens: int = 32
    action_dim: int = 7
    horizon: int = 7
    proprio_dim: int = 8
    d_model: int = 192
    heads: int = 8
    layers: int = 3
    ffn_dim: int = 768
    dropout: float = 0.15
    half_dim: int = 128
    weight_init: float = 0.15
    # Stage-A latent auxiliary head: number of extra trunk query tokens and the
    # per-slot width of the SlotPCA-compressed JEPA latent they predict.
    # 0 tokens keeps the reference architecture unchanged.
    latent_tokens: int = 0
    latent_slot_dim: int = 128
    # Query-token source: "learned" keeps free parameters; "initial" adds a
    # projection of the episode-initial VLA latent (task conditioning that
    # deployment gets for free from the rollout's first exact decision).
    latent_input: str = "learned"
    latent_input_dim: int = 2048
    # Optional retrieval branch over the pre-decoder latent-query outputs.
    # Zero seeds is the compatibility default: no module/state-dict entries are
    # created and the original 256-D embedding is returned bit-for-bit.
    latent_pool_seeds: int = 0
    latent_pool_dim: int = 64
    latent_pool_heads: int = 4
    latent_pool_output_dim: int = 64
    latent_pool_max_weight: float = 0.2
    latent_pool_init_weight: float = 0.05
    # Optional factorized task conditioning. A positive count creates one
    # zero-initialized task vector per task; 0 preserves the original module
    # graph and state dict exactly.
    task_count: int = 0
    # Whether the trunk ingests the 7-step-old ("1 chunk ago") observation.
    # True is the reference behavior. False ablates that image-token block from
    # the trunk entirely (retrieval no longer needs the buffered frame) and,
    # because the IDM auxiliary is an inverse-dynamics task defined only across
    # the two frames, training_loss drops the IDM term as well. No parameter
    # shapes change either way, so checkpoints stay strict-load compatible.
    use_previous_observation: bool = True

    def __post_init__(self) -> None:
        if (
            self.latent_tokens < 0
            or self.latent_pool_seeds < 0
            or self.task_count < 0
        ):
            raise ValueError(
                "latent token, pooling seed, and task counts must be non-negative"
            )
        if self.latent_pool_seeds == 0:
            return
        if self.latent_tokens == 0:
            raise ValueError("latent pooling requires latent_tokens > 0")
        if self.latent_pool_dim <= 0 or self.latent_pool_output_dim <= 0:
            raise ValueError("latent pooling dimensions must be positive")
        if self.latent_pool_heads <= 0 or self.latent_pool_dim % self.latent_pool_heads:
            raise ValueError("latent_pool_dim must be divisible by latent_pool_heads")
        if not 0.0 < self.latent_pool_max_weight < 1.0:
            raise ValueError("latent_pool_max_weight must be in (0, 1)")
        if not 0.0 < self.latent_pool_init_weight < self.latent_pool_max_weight:
            raise ValueError(
                "latent_pool_init_weight must be in (0, latent_pool_max_weight)"
            )

    @property
    def embedding_dim(self) -> int:
        """Final unit-embedding width for this configuration."""

        return 2 * self.half_dim + (
            self.latent_pool_output_dim if self.latent_pool_seeds else 0
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "ModelConfig":
        allowed = {field.name for field in fields(cls)}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"unknown ModelConfig fields: {sorted(unknown)}")
        return cls(**value)
