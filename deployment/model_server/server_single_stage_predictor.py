"""Serve exact VLA-token queries and local single-stage latent prediction."""

from __future__ import annotations

import argparse
import logging
import socket
from pathlib import Path

import numpy as np
import torch

from deployment.model_server.server_embodied_oracle import EmbodiedOraclePolicy
from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
from examples.LIBERO.latent_predictor.data import state_delta
from examples.LIBERO.latent_predictor.vision import FrozenTheia, grid_tokens
from examples.LIBERO.observation_centric_predictor.config import ModelConfig
from examples.LIBERO.observation_centric_predictor.exact_backend import EXACT_BACKENDS
from examples.LIBERO.observation_centric_predictor.model import ObservationCentricPredictor
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.tools import read_mode_config


def _load_checkpoint(path: str | Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch before weights_only was added.
        return torch.load(path, map_location="cpu")


class SingleStageSkipPolicy:
    """One stateless endpoint for cloud/exact and local/predicted retrieval."""

    def __init__(
        self,
        vla,
        dictionary: str | Path,
        checkpoint_path: str | Path,
        device: torch.device,
        use_bf16: bool,
        theia_local_files_only: bool,
        task_id: int = 0,
        compressed_keys: str | Path | None = None,
        exact_backend: str = "vla_action_head",
        vla_checkpoint: str | Path | None = None,
        unnorm_key: str | None = None,
    ) -> None:
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        if exact_backend not in EXACT_BACKENDS:
            raise ValueError(
                f"exact_backend must be one of {EXACT_BACKENDS}, got {exact_backend!r}"
            )
        self.exact_backend = exact_backend
        self.vla = vla

        checkpoint = _load_checkpoint(checkpoint_path)
        if checkpoint.get("purpose") != "vla_jepa_observation_centric_transition_predictor":
            raise ValueError("checkpoint is not an observation-centric predictor checkpoint")
        config = ModelConfig.from_dict(checkpoint["model_config"])
        model_latent_shape = (config.latent_slots, config.latent_dim)
        self.model_latent_shape = model_latent_shape
        self.exact = EmbodiedOraclePolicy(
            vla,
            dictionary,
            device,
            compressed_keys,
            output_latent_shape=model_latent_shape,
        )
        if not 0 <= int(task_id) < config.num_tasks:
            raise ValueError(f"task_id {task_id} is outside predictor range [0, {config.num_tasks})")
        self.task_id = int(task_id)
        self.predictor = ObservationCentricPredictor(config)
        self.predictor.load_state_dict(checkpoint["state_dict"], strict=True)
        self.predictor.to(device).eval()
        self.vision = FrozenTheia(local_files_only=theia_local_files_only).to(device).eval()
        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        self.checkpoint_epoch = int(checkpoint["epoch"])
        self.action_stats = None
        self.unnorm_key = None
        if self.exact_backend == "vla_action_head":
            if vla_checkpoint is None:
                raise ValueError("vla_action_head exact backend requires vla_checkpoint")
            _, normalization = read_mode_config(Path(vla_checkpoint))
            if unnorm_key is None:
                if len(normalization) != 1:
                    raise ValueError(f"choose --unnorm-key from {sorted(normalization)}")
                unnorm_key = next(iter(normalization))
            if unnorm_key not in normalization:
                raise ValueError(f"unnorm key {unnorm_key!r} not found")
            self.action_stats = normalization[unnorm_key]["action"]
            self.unnorm_key = unnorm_key

        dictionary_horizon = int(self.exact.dictionary.metadata["action_horizon"])
        if config.action_horizon != dictionary_horizon:
            raise ValueError(
                f"predictor horizon {config.action_horizon} != dictionary horizon {dictionary_horizon}"
            )
        self.model_token_space = self.exact.retrieval.token_space(model_latent_shape)

    @property
    def metadata(self) -> dict:
        result = dict(self.exact.metadata)
        full_action_head = self.exact_backend == "vla_action_head"
        exact_backend = (
            "vla_jepa_full_action_head"
            if full_action_head
            else "exact_vla_embodied_tokens_top1"
        )
        result.update(
            {
                "policy_type": "single_stage_skip_oracle",
                # `cloud_backend` is retained for old result readers.
                "cloud_backend": exact_backend,
                "exact_backend": exact_backend,
                "exact_flow_matching_dit": "called" if full_action_head else "not_called",
                "exact_state_conditioning": full_action_head,
                "exact_retrieval": "none" if full_action_head else result["retrieval"],
                "local_backend": "observation_centric_single_stage_top1",
                "local_flow_matching_dit": "not_called",
                "local_retrieval": result["retrieval"],
                "flow_matching_dit": "exact_only" if full_action_head else "never_called",
                "unnorm_key": self.unnorm_key,
                "predictor_checkpoint": self.checkpoint_path,
                "predictor_epoch": self.checkpoint_epoch,
                "theia_model": FrozenTheia.MODEL_NAME,
                "local_task_id": self.task_id,
                "posthoc_retrieval_projection": (
                    self.model_token_space == "source"
                    and self.exact.retrieval.retrieval_key_space != "full_vla_tokens"
                ),
            }
        )
        return result

    def _unnormalize(self, normalized: np.ndarray) -> np.ndarray:
        if self.action_stats is None:
            raise RuntimeError("action normalization is unavailable for this exact backend")
        low = np.asarray(self.action_stats["min"], dtype=np.float32)
        high = np.asarray(self.action_stats["max"], dtype=np.float32)
        mask = np.asarray(
            self.action_stats.get("mask", np.ones_like(low, dtype=bool)), dtype=bool
        )
        value = np.clip(np.asarray(normalized, dtype=np.float32), -1.0, 1.0).copy()
        value[..., 6] = (value[..., 6] >= 0.5).astype(np.float32)
        return np.where(mask, 0.5 * (value + 1.0) * (high - low) + low, value)

    def _retrieve(self, tokens: np.ndarray) -> dict:
        result = self.exact.retrieval.response(tokens)
        # New mixed exact/local clients consume `actions`; retain the old field for
        # compatibility with existing token-retrieval result readers.
        result["actions"] = result["retrieved_actions"]
        return result

    def _exact_action_head(self, batch_images, instructions, **kwargs) -> dict:
        kwargs.pop("output_mode", None)
        result = self.vla.predict_action(
            batch_images=batch_images,
            instructions=instructions,
            output_mode="actions",
            **kwargs,
        )
        normalized = np.asarray(result["normalized_actions"], dtype=np.float32)
        actions = self._unnormalize(normalized)
        tokens = np.asarray(result["embodied_action_tokens"], dtype=np.float32)
        expected_actions = (len(batch_images), 7, 7)
        expected_tokens = (len(batch_images), *self.model_latent_shape)
        if actions.shape != expected_actions:
            raise ValueError(
                f"VLA-JEPA returned actions {actions.shape}, expected {expected_actions}"
            )
        if tokens.shape != expected_tokens:
            raise ValueError(
                f"VLA-JEPA returned tokens {tokens.shape}, expected {expected_tokens}"
            )
        return {
            "actions": actions,
            "normalized_actions": normalized,
            "embodied_action_tokens": tokens,
            "inference_mode": "exact",
        }

    def _exact_token_retrieval(self, batch_images, instructions, **kwargs) -> dict:
        result = self.exact.predict_action(batch_images, instructions, **kwargs)
        result["actions"] = result["retrieved_actions"]
        result["inference_mode"] = "exact"
        return result

    def _local(
        self,
        batch_images,
        previous_tokens,
        executed_actions,
        state_before,
        state_after,
    ) -> dict:
        if any(len(camera_pair) != 2 for camera_pair in batch_images):
            raise ValueError("each local query requires primary and wrist images")
        primary = np.stack([np.asarray(pair[0], dtype=np.uint8) for pair in batch_images])
        wrist = np.stack([np.asarray(pair[1], dtype=np.uint8) for pair in batch_images])
        primary_tensor = torch.from_numpy(primary).permute(0, 3, 1, 2).to(self.device)
        wrist_tensor = torch.from_numpy(wrist).permute(0, 3, 1, 2).to(self.device)

        # Arrays decoded by msgpack may be read-only. Copy once before handing
        # them to PyTorch so inference cannot rely on undefined aliasing behavior.
        previous_np = np.array(previous_tokens, dtype=np.float32, copy=True)
        actions_np = np.array(executed_actions, dtype=np.float32, copy=True)
        before_np = np.array(state_before, dtype=np.float32, copy=True)
        after_np = np.array(state_after, dtype=np.float32, copy=True)
        previous = torch.from_numpy(previous_np).to(self.device)
        actions = torch.from_numpy(actions_np).to(self.device)
        before = torch.from_numpy(before_np).to(self.device)
        after = torch.from_numpy(after_np).to(self.device)
        if not (len(previous) == len(actions) == len(before) == len(after) == len(batch_images)):
            raise ValueError("local query batch dimensions differ")
        delta = torch.as_tensor(
            state_delta(after_np, before_np),
            dtype=torch.float32,
            device=self.device,
        )

        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.use_bf16,
        ):
            latest_vision = grid_tokens(self.vision, primary_tensor, wrist_tensor)
            output = self.predictor(
                previous_tokens=previous,
                actions=actions,
                state_before=before,
                state_after=after,
                # The single-stage model validates but deliberately ignores this input.
                vision_before=torch.zeros_like(latest_vision),
                vision_after=latest_vision,
                task_id=torch.full(
                    (len(previous),), self.task_id, dtype=torch.long, device=self.device
                ),
                delta_state=delta,
            )
        tokens = output["corrected_tokens"].float().cpu().numpy()
        result = self._retrieve(tokens)
        result["update_norm"] = output["update_norm"].float().cpu().numpy()
        result["inference_mode"] = "local"
        return result

    def predict_action(self, batch_images, instructions, inference_mode="exact", **kwargs) -> dict:
        expected = self.exact.dictionary.metadata["instruction"]
        if any(instruction != expected for instruction in instructions):
            raise ValueError(f"dictionary expects instruction {expected!r}")
        if inference_mode == "exact":
            if self.exact_backend == "vla_action_head":
                return self._exact_action_head(batch_images, instructions, **kwargs)
            return self._exact_token_retrieval(batch_images, instructions, **kwargs)
        if inference_mode == "local":
            required = {
                name: kwargs.pop(name, None)
                for name in ("previous_tokens", "executed_actions", "state_before", "state_after")
            }
            missing = [name for name, value in required.items() if value is None]
            if missing:
                raise ValueError(f"local query is missing: {missing}")
            if kwargs:
                raise ValueError(f"unexpected local query arguments: {sorted(kwargs)}")
            return self._local(batch_images=batch_images, **required)
        raise ValueError(f"inference_mode must be 'exact' or 'local', got {inference_mode!r}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--dictionary", required=True)
    parser.add_argument("--predictor-checkpoint", required=True)
    parser.add_argument(
        "--retrieval-compressed-keys",
        "--compressed-keys",
        dest="compressed_keys",
        help="optional fixed slot-PCA dictionary used only at the retrieval interface",
    )
    parser.add_argument(
        "--exact-backend",
        choices=EXACT_BACKENDS,
        default="vla_action_head",
        help="exact decisions use the full VLA-JEPA DiT action head by default; "
        "token_retrieval preserves the previous exact-latent top-1 behavior",
    )
    parser.add_argument(
        "--unnorm-key",
        default=None,
        help="VLA checkpoint action-normalization key; inferred when the checkpoint has one",
    )
    parser.add_argument("--port", type=int, default=10094)
    parser.add_argument("--cuda", default=0)
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--theia-local-files-only", action="store_true")
    parser.add_argument("--task-id", type=int, default=0)
    return parser


def main(args: argparse.Namespace) -> None:
    device = torch.device(f"cuda:{args.cuda}")
    vla = baseframework.from_pretrained(args.ckpt_path)
    if args.use_bf16:
        vla = vla.to(torch.bfloat16)
    vla = vla.to(device).eval()
    policy = SingleStageSkipPolicy(
        vla=vla,
        dictionary=args.dictionary,
        checkpoint_path=args.predictor_checkpoint,
        device=device,
        use_bf16=args.use_bf16,
        theia_local_files_only=args.theia_local_files_only,
        task_id=args.task_id,
        compressed_keys=args.compressed_keys,
        exact_backend=args.exact_backend,
        vla_checkpoint=args.ckpt_path,
        unnorm_key=args.unnorm_key,
    )
    logging.info("Creating single-stage skip server (host: %s)", socket.gethostname())
    logging.info("Server metadata: %s", policy.metadata)
    WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy.metadata,
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(build_argparser().parse_args())
