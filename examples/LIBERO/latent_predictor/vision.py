"""Frozen Theia-tiny feature extraction shared by preparation and deployment."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrozenTheia(nn.Module):
    """Expose the 5.52M-parameter DeiT backbone inside Theia-tiny.

    Input is BCHW uint8 or float in [0, 255]. The output omits the CLS token and
    has shape ``[B, 196, 192]`` for the reference checkpoint.
    """

    MODEL_NAME = "theaiinstitute/theia-tiny-patch16-224-cddsv"

    def __init__(self, model_name: str = MODEL_NAME, local_files_only: bool = False):
        super().__init__()
        from transformers import AutoModel

        theia = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        deit = theia.backbone
        self.vit = deit.model
        processor = deit.processor
        self.resolution = int(processor.size["height"])
        self.feature_dim = int(self.vit.config.hidden_size)
        self.register_buffer("mean", torch.tensor(processor.image_mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(processor.image_std).view(1, 3, 1, 1))
        for parameter in self.vit.parameters():
            parameter.requires_grad = False
        self.vit.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.vit.eval()
        return self

    @torch.inference_mode()
    def tokens(self, image: torch.Tensor) -> torch.Tensor:
        value = F.interpolate(
            image.float(),
            size=(self.resolution, self.resolution),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        value = (value / 255.0 - self.mean) / self.std
        return self.vit(pixel_values=value, interpolate_pos_encoding=False).last_hidden_state[:, 1:]


@torch.inference_mode()
def grid_tokens(
    backbone: FrozenTheia,
    primary_bchw: torch.Tensor,
    wrist_bchw: torch.Tensor,
    grid: int = 7,
) -> torch.Tensor:
    """Return primary-then-wrist pooled tokens with shape ``[B, 2*grid^2, C]``."""

    if primary_bchw.shape != wrist_bchw.shape:
        raise ValueError(f"camera tensor shapes differ: {primary_bchw.shape} / {wrist_bchw.shape}")
    batch = len(primary_bchw)
    all_tokens = backbone.tokens(torch.cat([primary_bchw, wrist_bchw], dim=0))
    output = []
    for tokens in (all_tokens[:batch], all_tokens[batch:]):
        b, count, channels = tokens.shape
        side = int(round(count**0.5))
        if side * side != count:
            raise ValueError(f"Theia spatial token count {count} is not square")
        spatial = tokens.transpose(1, 2).reshape(b, channels, side, side)
        pooled = F.adaptive_avg_pool2d(spatial, grid)
        output.append(pooled.reshape(b, channels, grid * grid).transpose(1, 2))
    return torch.cat(output, dim=1)

