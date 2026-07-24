"""Asymmetric TMT query/key encoder, adapted only from H=16 to H=7."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class LatentTokenPool(nn.Module):
    """Compress latent-query outputs with a small learned seed-attention pool.

    The seeds are queries only: they are deliberately not added back as a
    residual, which prevents a shared learned constant from dominating cosine
    retrieval.  The residual path below is entirely data-dependent.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        c = config
        self.seed = nn.Parameter(
            torch.randn(1, c.latent_pool_seeds, c.latent_pool_dim) * 0.02
        )
        self.input_norm = nn.LayerNorm(c.d_model)
        self.attention = nn.MultiheadAttention(
            embed_dim=c.latent_pool_dim,
            num_heads=c.latent_pool_heads,
            dropout=c.dropout,
            kdim=c.d_model,
            vdim=c.d_model,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(c.latent_pool_dim)
        self.ffn = nn.Sequential(
            nn.Linear(c.latent_pool_dim, 2 * c.latent_pool_dim),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(2 * c.latent_pool_dim, c.latent_pool_dim),
        )
        self.output_norm = nn.LayerNorm(c.latent_pool_dim)
        flattened = c.latent_pool_seeds * c.latent_pool_dim
        self.output = nn.Sequential(
            nn.LayerNorm(flattened),
            nn.Linear(flattened, 2 * c.latent_pool_output_dim),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(2 * c.latent_pool_output_dim, c.latent_pool_output_dim),
        )

    def forward(self, latent_hidden: torch.Tensor) -> torch.Tensor:
        source = self.input_norm(latent_hidden)
        seed = self.seed.expand(len(source), -1, -1)
        pooled, _ = self.attention(seed, source, source, need_weights=False)
        pooled = self.attention_norm(pooled)
        pooled = self.output_norm(pooled + self.ffn(pooled))
        return F.normalize(self.output(pooled.flatten(1)), dim=-1)


class TMTEncoder(nn.Module):
    """Reference TMT architecture with configurable context horizon."""

    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        c = config
        self.state_mlp = nn.Sequential(
            nn.Linear(c.horizon * c.action_dim + c.proprio_dim, 512),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, c.half_dim),
        )
        self.img_ln = nn.LayerNorm(c.feature_dim)
        self.img_proj = nn.Linear(c.feature_dim, c.d_model)
        self.action_proj = nn.Linear(c.action_dim, c.d_model)
        self.proprio_proj = nn.Linear(c.proprio_dim, c.d_model)
        self.effect_ln = nn.LayerNorm(c.feature_dim)
        self.effect_proj = nn.Linear(c.feature_dim, c.d_model)
        self.effect_proprio_proj = nn.Linear(c.proprio_dim, c.d_model)

        def parameter(*shape: int) -> nn.Parameter:
            return nn.Parameter(torch.randn(*shape) * 0.02)

        self.embedding_token = parameter(1, 1, c.d_model)
        self.image_position = parameter(1, c.image_tokens, c.d_model)
        self.time_embedding = parameter(2, 1, c.d_model)
        self.action_position = parameter(1, c.horizon, c.d_model)
        self.effect_position = parameter(1, c.effect_tokens, c.d_model)
        self.type_embedding = parameter(5, 1, c.d_model)
        # Stage A: latent-query tokens (one per slot) appended to the trunk
        # sequence, decoded by one shared linear head into unit-norm slots.
        # Disabled (None) when latent_tokens == 0. With latent_input="initial"
        # the tokens additionally carry a projection of the episode-initial VLA
        # latent, and latent_query acts as the slot embedding.
        self.latent_query = parameter(1, c.latent_tokens, c.d_model) if c.latent_tokens else None
        self.latent_head = nn.Linear(c.d_model, c.latent_slot_dim) if c.latent_tokens else None
        self.latent_input_proj = (
            nn.Linear(c.latent_input_dim, c.d_model)
            if c.latent_tokens and c.latent_input == "initial"
            else None
        )
        self.task_embedding = (
            nn.Embedding(c.task_count, c.d_model) if c.task_count else None
        )
        if self.task_embedding is not None:
            # An opt-in checkpoint starts from the unconditioned function. This
            # makes the new factorization a learnable specialization rather than
            # a random task-dependent perturbation on step zero.
            nn.init.zeros_(self.task_embedding.weight)
        self.latent_pool = LatentTokenPool(c) if c.latent_pool_seeds else None
        if self.latent_pool is not None:
            ratio = c.latent_pool_init_weight / c.latent_pool_max_weight
            self.latent_pool_logit = nn.Parameter(
                torch.tensor(float(math.log(ratio / (1.0 - ratio))))
            )
        else:
            # A None parameter is absent from state_dict, preserving strict
            # loading of checkpoints written before latent pooling existed.
            self.register_parameter("latent_pool_logit", None)
        layer = nn.TransformerEncoderLayer(
            c.d_model,
            c.heads,
            c.ffn_dim,
            c.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, c.layers, norm=nn.LayerNorm(c.d_model)
        )
        self.output_proj = nn.Linear(c.d_model, c.half_dim)
        self.idm_head = nn.Sequential(
            nn.Linear(c.d_model, 512),
            nn.GELU(),
            nn.Linear(512, c.horizon * c.action_dim),
        )
        self.effect_head = nn.Sequential(
            nn.Linear(c.d_model, 256), nn.GELU(), nn.Linear(256, c.proprio_dim)
        )
        self.weight_logit = nn.Parameter(
            torch.tensor(float(math.log(c.weight_init / (1.0 - c.weight_init))))
        )
        self.logit_scale = nn.Parameter(torch.tensor(float(np.log(10.0))))
        self.register_buffer("action_mean", torch.zeros(c.action_dim))
        self.register_buffer("action_std", torch.ones(c.action_dim))
        self.register_buffer("proprio_mean", torch.zeros(c.proprio_dim))
        self.register_buffer("proprio_std", torch.ones(c.proprio_dim))
        self.register_buffer("delta_proprio_mean", torch.zeros(c.proprio_dim))
        self.register_buffer("delta_proprio_std", torch.ones(c.proprio_dim))
        self.register_buffer("delta_scene_std", torch.ones(c.feature_dim))

    def set_normalization(self, stats: dict[str, np.ndarray]) -> None:
        for name in (
            "action_mean",
            "action_std",
            "proprio_mean",
            "proprio_std",
            "delta_proprio_mean",
            "delta_proprio_std",
            "delta_scene_std",
        ):
            getattr(self, name).copy_(torch.as_tensor(stats[name], dtype=torch.float32))

    def set_deployment_weight(self, weight: float) -> None:
        if not 0.0 < weight < 1.0:
            raise ValueError("deployment weight must be in (0, 1)")
        with torch.no_grad():
            self.weight_logit.fill_(math.log(weight / (1.0 - weight)))

    @property
    def embedding_dim(self) -> int:
        return self.config.embedding_dim

    def latent_pool_weight(self) -> torch.Tensor:
        """Bounded contribution of the pooled branch to cosine similarity."""

        if self.latent_pool_logit is None:
            return self.weight_logit.new_zeros(())
        return self.config.latent_pool_max_weight * torch.sigmoid(
            self.latent_pool_logit
        )

    def _task_condition(
        self, task_id: torch.Tensor | None, batch: int
    ) -> torch.Tensor | None:
        """Return one shared task offset for [EMB] and latent query tokens."""

        if self.task_embedding is None:
            return None
        if task_id is None:
            raise ValueError("task-conditioned TMT requires task_id")
        if task_id.ndim != 1 or len(task_id) != batch:
            raise ValueError(
                f"task_id must have shape [{batch}], got {tuple(task_id.shape)}"
            )
        if task_id.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"task_id must be an integer tensor, got {task_id.dtype}")
        if bool(torch.any((task_id < 0) | (task_id >= self.config.task_count))):
            raise ValueError(f"task_id must be in [0, {self.config.task_count})")
        return self.task_embedding(task_id.long())[:, None]

    def _trunk(
        self,
        image_current: torch.Tensor,
        image_previous: torch.Tensor | None = None,
        previous_actions: torch.Tensor | None = None,
        current_proprio: torch.Tensor | None = None,
        effect_scene: torch.Tensor | None = None,
        effect_proprio: torch.Tensor | None = None,
        initial_latent: torch.Tensor | None = None,
        task_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = len(image_current)
        task_condition = self._task_condition(task_id, batch)
        current = (
            self.img_proj(self.img_ln(image_current))
            + self.image_position
            + self.time_embedding[0]
            + self.type_embedding[0]
        )
        embedding_token = self.embedding_token.expand(batch, -1, -1)
        if task_condition is not None:
            embedding_token = embedding_token + task_condition
        tokens = [embedding_token, current]
        # The 7-step-old ("1 chunk ago") observation is an ablatable input. When
        # disabled the trunk never ingests it, so retrieval no longer depends on
        # the buffered frame; time_embedding[1] simply stays unused. All
        # parameter shapes are unchanged, keeping checkpoints strict-compatible.
        if self.config.use_previous_observation:
            if image_previous is None:
                raise ValueError(
                    "use_previous_observation=True requires image_previous"
                )
            previous = (
                self.img_proj(self.img_ln(image_previous))
                + self.image_position
                + self.time_embedding[1]
                + self.type_embedding[0]
            )
            tokens.append(previous)
        if previous_actions is not None:
            actions = (previous_actions - self.action_mean) / self.action_std
            tokens += [
                self.action_proj(actions) + self.action_position + self.type_embedding[1],
                (
                    self.proprio_proj(
                        (current_proprio - self.proprio_mean) / self.proprio_std
                    )[:, None]
                    + self.type_embedding[2]
                ),
            ]
        if effect_scene is not None:
            tokens += [
                self.effect_proj(self.effect_ln(effect_scene / self.delta_scene_std))
                + self.effect_position
                + self.type_embedding[3],
                self.effect_proprio_proj(
                    (effect_proprio - self.delta_proprio_mean)
                    / self.delta_proprio_std
                )[:, None]
                + self.type_embedding[4],
            ]
        if self.latent_query is not None:
            queries = self.latent_query.expand(batch, -1, -1)
            if task_condition is not None:
                queries = queries + task_condition
            if self.latent_input_proj is not None:
                if initial_latent is None:
                    raise ValueError("latent_input='initial' requires initial_latent")
                queries = queries + self.latent_input_proj(initial_latent)
            tokens.append(queries)
        return self.encoder(torch.cat(tokens, dim=1))

    def embed(
        self,
        image_current: torch.Tensor,
        image_previous: torch.Tensor,
        previous_actions: torch.Tensor,
        current_proprio: torch.Tensor,
        effect_scene: torch.Tensor | None = None,
        effect_proprio: torch.Tensor | None = None,
        initial_latent: torch.Tensor | None = None,
        task_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Retrieval does not need the wide decoded latent.  Pooling consumes the
        # pre-decoder tokens inside embed_with_latent_hidden, while the auxiliary
        # training path still calls embed_with_latent explicitly.
        embedding, hidden, _ = self.embed_with_latent_hidden(
            image_current,
            image_previous,
            previous_actions,
            current_proprio,
            effect_scene,
            effect_proprio,
            initial_latent,
            task_id,
        )
        return embedding, hidden

    def embed_with_latent(
        self,
        image_current: torch.Tensor,
        image_previous: torch.Tensor,
        previous_actions: torch.Tensor,
        current_proprio: torch.Tensor,
        effect_scene: torch.Tensor | None = None,
        effect_proprio: torch.Tensor | None = None,
        initial_latent: torch.Tensor | None = None,
        task_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Embed plus the unit-slot latent prediction (None without latent tokens)."""
        embedding, hidden, latent_hidden = self.embed_with_latent_hidden(
            image_current,
            image_previous,
            previous_actions,
            current_proprio,
            effect_scene,
            effect_proprio,
            initial_latent,
            task_id,
        )
        latent = None
        if latent_hidden is not None:
            latent = F.normalize(self.latent_head(latent_hidden), dim=-1)
        return embedding, hidden, latent

    def embed_with_latent_hidden(
        self,
        image_current: torch.Tensor,
        image_previous: torch.Tensor,
        previous_actions: torch.Tensor,
        current_proprio: torch.Tensor,
        effect_scene: torch.Tensor | None = None,
        effect_proprio: torch.Tensor | None = None,
        initial_latent: torch.Tensor | None = None,
        task_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Embed plus the pre-decoder latent-query outputs.

        The final item is ``[batch, latent_tokens, d_model]`` and is ``None``
        when latent-query tokens are disabled.  Keeping this readout separate
        lets retrieval diagnostics use the transformer's slot outputs without
        materializing the much wider decoded latent.  ``embed_with_latent``
        remains the unchanged decoded-latent API used by training.
        """
        encoded = self._trunk(
            image_current,
            image_previous,
            previous_actions,
            current_proprio,
            effect_scene,
            effect_proprio,
            initial_latent,
            task_id,
        )
        hidden = encoded[:, 0]
        transformer_half = F.normalize(self.output_proj(hidden), dim=-1)
        actions = (previous_actions - self.action_mean) / self.action_std
        state = torch.cat(
            [
                actions.flatten(1),
                (current_proprio - self.proprio_mean) / self.proprio_std,
            ],
            dim=-1,
        )
        state_half = F.normalize(self.state_mlp(state), dim=-1)
        weight = torch.sigmoid(self.weight_logit)
        base_embedding = torch.cat(
            [
                torch.sqrt(1.0 - weight) * state_half,
                torch.sqrt(weight) * transformer_half,
            ],
            dim=-1,
        )
        latent_hidden = (
            encoded[:, -self.config.latent_tokens :]
            if self.latent_query is not None
            else None
        )
        embedding = base_embedding
        if self.latent_pool is not None:
            # ModelConfig rejects this inconsistent state, but the explicit
            # guard keeps failures local if construction changes later.
            if latent_hidden is None:
                raise RuntimeError("latent pooling requires latent-query outputs")
            pooled = self.latent_pool(latent_hidden)
            pool_weight = self.latent_pool_weight()
            embedding = torch.cat(
                [
                    torch.sqrt(1.0 - pool_weight) * base_embedding,
                    torch.sqrt(pool_weight) * pooled,
                ],
                dim=-1,
            )
        return embedding, hidden, latent_hidden

    def idm(
        self,
        current: torch.Tensor,
        previous: torch.Tensor,
        initial_latent: torch.Tensor | None = None,
        task_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.idm_head(
            self._trunk(
                current,
                previous,
                initial_latent=initial_latent,
                task_id=task_id,
            )[:, 0]
        )

    def predict_effect(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.effect_head(hidden)

    def scores(self, query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        scale = self.logit_scale.clamp(max=float(np.log(100.0))).exp()
        return scale * (query[:, None] * keys).sum(-1)
