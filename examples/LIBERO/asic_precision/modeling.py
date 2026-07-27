"""ASIC forwards for Theia, aux0 TMT, and the single-stage predictor."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .numeric import (
    BF16,
    AsicSimulator,
    bf16_gelu,
    bf16_layer_norm,
    bf16_mean,
    bf16_normalize,
    bf16_softmax,
    bf16_sum,
)


def _b(value: torch.Tensor) -> torch.Tensor:
    return value.to(BF16)


def _add(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return _b(_b(left) + _b(right))


def _layer_norm(value: torch.Tensor, module) -> torch.Tensor:
    return bf16_layer_norm(
        value, module.normalized_shape, module.weight, module.bias, module.eps
    )


def _attention(
    simulator: AsicSimulator,
    prefix: str,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    heads: int,
) -> torch.Tensor:
    batch, query_tokens, width = query.shape
    key_tokens = key.shape[1]
    head_dim = width // heads

    def split(tensor: torch.Tensor, tokens: int) -> torch.Tensor:
        return tensor.reshape(batch, tokens, heads, head_dim).transpose(1, 2)

    q = split(query, query_tokens)
    k = split(key, key_tokens).transpose(-2, -1)
    v = split(value, key_tokens)
    logits = simulator.matmul(f"{prefix}.qk", q, k)
    logits = _b(
        logits
        / torch.tensor(math.sqrt(head_dim), dtype=BF16, device=logits.device)
    )
    probability = bf16_softmax(logits, dim=-1)
    context = simulator.matmul(f"{prefix}.pv", probability, v)
    return context.transpose(1, 2).reshape(batch, query_tokens, width)


def theia_tokens(
    simulator: AsicSimulator, backbone, image: torch.Tensor
) -> torch.Tensor:
    """Theia-tiny/DeiT tokens with ASIC GEMMs and BF16 model state."""

    value = F.interpolate(
        image.float(),
        size=(backbone.resolution, backbone.resolution),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    value = _b((value / 255.0 - backbone.mean) / backbone.std)
    vit = backbone.vit
    projection = vit.embeddings.patch_embeddings.projection
    patches = simulator.patch_conv("theia.patch", value, projection)
    patches = patches.flatten(2).transpose(1, 2)
    cls = _b(vit.embeddings.cls_token.expand(len(patches), -1, -1))
    hidden = _add(
        torch.cat([cls, patches], dim=1), vit.embeddings.position_embeddings
    )

    heads = int(vit.config.num_attention_heads)
    for index, layer in enumerate(vit.encoder.layer):
        prefix = f"theia.layer{index}"
        normalized = _layer_norm(hidden, layer.layernorm_before)
        attention = layer.attention.attention
        q = simulator.linear(
            f"{prefix}.query",
            normalized,
            attention.query.weight,
            attention.query.bias,
        )
        k = simulator.linear(
            f"{prefix}.key",
            normalized,
            attention.key.weight,
            attention.key.bias,
        )
        v = simulator.linear(
            f"{prefix}.value",
            normalized,
            attention.value.weight,
            attention.value.bias,
        )
        attended = _attention(
            simulator, f"{prefix}.attention", q, k, v, heads
        )
        output = layer.attention.output.dense
        attended = simulator.linear(
            f"{prefix}.attention_output",
            attended,
            output.weight,
            output.bias,
        )
        hidden = _add(hidden, attended)
        normalized = _layer_norm(hidden, layer.layernorm_after)
        first = layer.intermediate.dense
        feedforward = simulator.linear(
            f"{prefix}.ffn1", normalized, first.weight, first.bias
        )
        second = layer.output.dense
        feedforward = simulator.linear(
            f"{prefix}.ffn2",
            bf16_gelu(feedforward),
            second.weight,
            second.bias,
        )
        hidden = _add(hidden, feedforward)
    return _layer_norm(hidden, vit.layernorm)[:, 1:]


def theia_grid_tokens(
    simulator: AsicSimulator,
    backbone,
    primary_bchw: torch.Tensor,
    wrist_bchw: torch.Tensor,
    grid: int = 7,
) -> torch.Tensor:
    if primary_bchw.shape != wrist_bchw.shape:
        raise ValueError("camera image shapes differ")
    batch = len(primary_bchw)
    tokens = theia_tokens(
        simulator, backbone, torch.cat([primary_bchw, wrist_bchw], dim=0)
    )
    output = []
    for camera in (tokens[:batch], tokens[batch:]):
        side = int(round(math.sqrt(camera.shape[1])))
        if side != 14 or grid != 7:
            raise NotImplementedError("ASIC runtime implements Theia 14x14 -> 7x7")
        spatial = camera.reshape(batch, side, side, camera.shape[-1])
        reshaped = spatial.reshape(
            batch, grid, 2, grid, 2, camera.shape[-1]
        )
        pooled = bf16_mean(
            bf16_mean(reshaped, dim=4), dim=2
        )
        output.append(pooled.reshape(batch, grid * grid, camera.shape[-1]))
    return torch.cat(output, dim=1)


def _mha_forward(
    simulator: AsicSimulator,
    prefix: str,
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    width = module.embed_dim
    weight, bias = module.in_proj_weight, module.in_proj_bias
    q = simulator.linear(
        f"{prefix}.q",
        query,
        weight[:width],
        None if bias is None else bias[:width],
    )
    k = simulator.linear(
        f"{prefix}.k",
        key,
        weight[width : 2 * width],
        None if bias is None else bias[width : 2 * width],
    )
    v = simulator.linear(
        f"{prefix}.v",
        value,
        weight[2 * width :],
        None if bias is None else bias[2 * width :],
    )
    attended = _attention(
        simulator, prefix, q, k, v, module.num_heads
    )
    return simulator.linear(
        f"{prefix}.out",
        attended,
        module.out_proj.weight,
        module.out_proj.bias,
    )


def _encoder(
    simulator: AsicSimulator, prefix: str, encoder, tokens: torch.Tensor
) -> torch.Tensor:
    hidden = _b(tokens)
    for index, layer in enumerate(encoder.layers):
        name = f"{prefix}.layer{index}"
        normalized = _layer_norm(hidden, layer.norm1)
        hidden = _add(
            hidden,
            _mha_forward(
                simulator,
                f"{name}.self",
                layer.self_attn,
                normalized,
                normalized,
                normalized,
            ),
        )
        normalized = _layer_norm(hidden, layer.norm2)
        feedforward = simulator.linear(
            f"{name}.ffn1",
            normalized,
            layer.linear1.weight,
            layer.linear1.bias,
        )
        feedforward = simulator.linear(
            f"{name}.ffn2",
            bf16_gelu(feedforward),
            layer.linear2.weight,
            layer.linear2.bias,
        )
        hidden = _add(hidden, feedforward)
    return (
        _layer_norm(hidden, encoder.norm)
        if encoder.norm is not None
        else hidden
    )


def tmt_embedding(
    simulator: AsicSimulator,
    model,
    *,
    image_current: torch.Tensor,
    image_previous: torch.Tensor,
    previous_actions: torch.Tensor,
    current_proprio: torch.Tensor,
) -> torch.Tensor:
    """Deployment query for the suite aux0 TMT checkpoint."""

    c = model.config
    if (
        c.latent_tokens
        or model.latent_pool is not None
        or model.task_embedding is not None
        or not c.use_previous_observation
    ):
        raise ValueError("ASIC runtime supports the reference aux0 TMT configuration")
    current = simulator.linear(
        "tmt.img_proj",
        _layer_norm(image_current, model.img_ln),
        model.img_proj.weight,
        model.img_proj.bias,
    )
    current = _add(
        _add(_add(current, model.image_position), model.time_embedding[0]),
        model.type_embedding[0],
    )
    previous = simulator.linear(
        "tmt.img_proj",
        _layer_norm(image_previous, model.img_ln),
        model.img_proj.weight,
        model.img_proj.bias,
    )
    previous = _add(
        _add(_add(previous, model.image_position), model.time_embedding[1]),
        model.type_embedding[0],
    )
    actions = _b(
        (_b(previous_actions) - _b(model.action_mean)) / _b(model.action_std)
    )
    action_token = simulator.linear(
        "tmt.action_proj",
        actions,
        model.action_proj.weight,
        model.action_proj.bias,
    )
    action_token = _add(
        _add(action_token, model.action_position), model.type_embedding[1]
    )
    proprio = _b(
        (_b(current_proprio) - _b(model.proprio_mean)) / _b(model.proprio_std)
    )
    proprio_token = simulator.linear(
        "tmt.proprio_proj",
        proprio,
        model.proprio_proj.weight,
        model.proprio_proj.bias,
    )[:, None]
    proprio_token = _add(proprio_token, model.type_embedding[2])
    embedding_token = _b(
        model.embedding_token.expand(len(current), -1, -1)
    )
    encoded = _encoder(
        simulator,
        "tmt.encoder",
        model.encoder,
        torch.cat(
            [
                embedding_token,
                current,
                previous,
                action_token,
                proprio_token,
            ],
            dim=1,
        ),
    )
    transformer = simulator.linear(
        "tmt.output_proj",
        encoded[:, 0],
        model.output_proj.weight,
        model.output_proj.bias,
    )
    transformer = bf16_normalize(transformer, dim=-1)
    state = torch.cat([actions.flatten(1), proprio], dim=-1)
    state_hidden = simulator.linear(
        "tmt.state0",
        state,
        model.state_mlp[0].weight,
        model.state_mlp[0].bias,
    )
    state_hidden = simulator.linear(
        "tmt.state1",
        bf16_gelu(state_hidden),
        model.state_mlp[3].weight,
        model.state_mlp[3].bias,
    )
    state_hidden = simulator.linear(
        "tmt.state2",
        bf16_gelu(state_hidden),
        model.state_mlp[5].weight,
        model.state_mlp[5].bias,
    )
    state_hidden = bf16_normalize(state_hidden, dim=-1)
    factor = torch.tensor(
        math.sqrt(0.5), dtype=BF16, device=state.device
    )
    return torch.cat(
        [_b(factor * state_hidden), _b(factor * transformer)], dim=-1
    )


def _decoder(
    simulator: AsicSimulator,
    prefix: str,
    decoder,
    query: torch.Tensor,
    memory: torch.Tensor,
) -> torch.Tensor:
    hidden = _b(query)
    for index, layer in enumerate(decoder.layers):
        name = f"{prefix}.layer{index}"
        normalized = _layer_norm(hidden, layer.norm1)
        hidden = _add(
            hidden,
            _mha_forward(
                simulator,
                f"{name}.self",
                layer.self_attn,
                normalized,
                normalized,
                normalized,
            ),
        )
        normalized = _layer_norm(hidden, layer.norm2)
        hidden = _add(
            hidden,
            _mha_forward(
                simulator,
                f"{name}.cross",
                layer.multihead_attn,
                normalized,
                memory,
                memory,
            ),
        )
        normalized = _layer_norm(hidden, layer.norm3)
        feedforward = simulator.linear(
            f"{name}.ffn1",
            normalized,
            layer.linear1.weight,
            layer.linear1.bias,
        )
        feedforward = simulator.linear(
            f"{name}.ffn2",
            bf16_gelu(feedforward),
            layer.linear2.weight,
            layer.linear2.bias,
        )
        hidden = _add(hidden, feedforward)
    return (
        _layer_norm(hidden, decoder.norm)
        if decoder.norm is not None
        else hidden
    )


def single_stage_prediction(
    simulator: AsicSimulator,
    model,
    *,
    previous_tokens: torch.Tensor,
    actions: torch.Tensor,
    state_before: torch.Tensor,
    state_after: torch.Tensor,
    vision_after: torch.Tensor,
    task_id: torch.Tensor,
    delta_state: torch.Tensor,
) -> dict[str, torch.Tensor]:
    previous = bf16_normalize(previous_tokens, dim=-1)
    action_z = _b(
        (_b(actions) - _b(model.action_mean)) / _b(model.action_std)
    )
    before_z = _b(
        (_b(state_before) - _b(model.state_mean)) / _b(model.state_std)
    )
    after_z = _b(
        (_b(state_after) - _b(model.state_mean)) / _b(model.state_std)
    )
    delta_z = _b(
        (_b(delta_state) - _b(model.delta_state_mean))
        / _b(model.delta_state_std)
    )

    query = simulator.linear(
        "single.latent_proj",
        _layer_norm(previous, model.latent_norm),
        model.latent_proj.weight,
        model.latent_proj.bias,
    )
    query = _add(_add(query, model.slot_position), model.query_type)
    vision = simulator.linear(
        "single.vision_proj",
        _layer_norm(vision_after, model.vision_norm),
        model.vision_proj.weight,
        model.vision_proj.bias,
    )
    vision = _add(
        _add(vision, model.vision_position), model.memory_types[0]
    )
    action_memory = simulator.linear(
        "single.action_proj",
        action_z,
        model.action_proj.weight,
        model.action_proj.bias,
    )
    action_memory = _add(
        _add(action_memory, model.action_position), model.memory_types[1]
    )
    transition = torch.cat([before_z, after_z, delta_z], dim=-1)
    transition = simulator.linear(
        "single.state0",
        transition,
        model.transition_state_proj[0].weight,
        model.transition_state_proj[0].bias,
    )
    transition = simulator.linear(
        "single.state1",
        bf16_gelu(transition),
        model.transition_state_proj[2].weight,
        model.transition_state_proj[2].bias,
    )[:, None]
    transition = _add(transition, model.memory_types[2])
    task = _add(
        _b(model.task_embedding(task_id))[:, None], model.memory_types[3]
    )
    memory = torch.cat(
        [vision, action_memory, transition, task], dim=1
    )
    hidden = _decoder(
        simulator, "single.decoder", model.decoder, query, memory
    )
    raw_update = simulator.linear(
        "single.latent_update",
        hidden,
        model.latent_update.weight,
        model.latent_update.bias,
    )
    raw_norm = _b(
        torch.sqrt(bf16_sum(_b(raw_update * raw_update), dim=-1))
    ).unsqueeze(-1)
    raw_norm = torch.maximum(
        raw_norm,
        torch.tensor(1e-6, dtype=BF16, device=raw_norm.device),
    )
    maximum = torch.tensor(
        model.config.max_update_norm, dtype=BF16, device=raw_norm.device
    )
    bounded = _b(maximum * _b(torch.tanh(_b(raw_norm / maximum))))
    update = _b(raw_update * _b(bounded / raw_norm))
    tokens = bf16_normalize(_add(previous, update), dim=-1)
    return {
        "tokens": tokens,
        "corrected_tokens": tokens,
        "update": update,
        "update_norm": bf16_mean(
            _b(torch.sqrt(bf16_sum(_b(update * update), dim=-1))),
            dim=-1,
        ),
    }


def pca_query(
    simulator: AsicSimulator,
    tokens: torch.Tensor,
    slot_mean: torch.Tensor,
    components: torch.Tensor,
    *,
    prefix: str,
) -> torch.Tensor:
    unit = bf16_normalize(tokens, dim=-1)
    centered = _b(unit - _b(slot_mean)[None])
    projected = simulator.matmul(
        f"{prefix}.project", centered, _b(components)
    )
    projected = bf16_normalize(projected, dim=-1)
    divisor = torch.tensor(
        math.sqrt(projected.shape[1]),
        dtype=BF16,
        device=projected.device,
    )
    return _b(projected / divisor).flatten(1)


def bf16_top1(
    simulator: AsicSimulator,
    query: torch.Tensor,
    dictionary_keys: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the first maximum, fixing BF16 score ties to the lowest row."""

    similarity = simulator.bf16_dictionary_matmul(
        query, dictionary_keys.transpose(0, 1)
    )
    return similarity.max(dim=1)
