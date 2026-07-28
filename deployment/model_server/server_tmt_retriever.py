"""Serve full VLA-JEPA actions for exact decisions and TMT retrieval for local ones."""

from __future__ import annotations

import argparse
import logging
import socket
from pathlib import Path

import numpy as np
import torch

from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
from examples.LIBERO.asic_precision import (
    LOCAL_PRECISIONS,
    AsicSimulator,
    ScaleTable,
)
from examples.LIBERO.asic_precision.modeling import (
    bf16_top1,
    theia_grid_tokens,
    tmt_embedding,
)
from examples.LIBERO.evaluation_targets import (
    validate_cache_routing_instructions,
)
from examples.LIBERO.latent_predictor.vision import FrozenTheia, grid_tokens
from examples.LIBERO.tmt_retriever.config import ModelConfig
from examples.LIBERO.tmt_retriever.model import TMTEncoder
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.tools import read_mode_config


def _load_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class TMTVLAJEPAService:
    """Stateless mixed policy; rollout history is explicit in every local request."""

    def __init__(
        self,
        vla,
        vla_checkpoint: Path,
        tmt_checkpoint: Path,
        dictionary_path: Path,
        device: torch.device,
        use_bf16: bool,
        theia_local_files_only: bool,
        unnorm_key: str | None,
        deployment_weight: str = "0.5",
        local_precision: str = "reference",
        asic_scales: Path | None = None,
        asic_output_chunk: int = 32,
    ) -> None:
        self.vla = vla
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        if local_precision not in LOCAL_PRECISIONS:
            raise ValueError(
                f"local_precision must be one of {LOCAL_PRECISIONS}, "
                f"got {local_precision!r}"
            )
        self.local_precision = local_precision
        _, normalization = read_mode_config(vla_checkpoint)
        if unnorm_key is None:
            if len(normalization) != 1:
                raise ValueError(f"choose --unnorm-key from {sorted(normalization)}")
            unnorm_key = next(iter(normalization))
        if unnorm_key not in normalization:
            raise ValueError(f"unnorm key {unnorm_key!r} not found")
        self.action_stats = normalization[unnorm_key]["action"]
        self.unnorm_key = unnorm_key

        checkpoint = _load_checkpoint(tmt_checkpoint)
        if checkpoint.get("purpose") != "vla_jepa_tmt_h7_retriever":
            raise ValueError("checkpoint is not an H=7 TMT retriever")
        config = ModelConfig.from_dict(checkpoint["model_config"])
        if config.horizon != 7:
            raise ValueError(f"TMT horizon must be 7, got {config.horizon}")
        self.tmt = TMTEncoder(config)
        self.tmt.load_state_dict(checkpoint["state_dict"], strict=True)
        # "trained" keeps the checkpoint's learned branch weight; a float (the
        # default 0.5 = reference deployment convention) overrides it.
        if deployment_weight != "trained":
            self.tmt.set_deployment_weight(float(deployment_weight))
        self.deployment_weight = float(torch.sigmoid(self.tmt.weight_logit.detach()))
        self.latent_pool_weight = float(self.tmt.latent_pool_weight().detach())
        self.tmt.to(device).eval()
        self.vision = FrozenTheia(local_files_only=theia_local_files_only).to(device).eval()

        with np.load(dictionary_path, allow_pickle=False) as data:
            self.keys = torch.from_numpy(data["keys"].astype(np.float32, copy=True)).to(device)
            self.values = data["values"].astype(np.float32, copy=True)
            self.episodes = data["episode"].astype(np.int64, copy=True)
            self.frames = data["frame"].astype(np.int64, copy=True)
            self.source_rows = data["source_rows"].astype(np.int64, copy=True)
            self.instruction = str(data["instruction"])
            dictionary_weight = float(data["deployment_weight"])
            dictionary_embedding_dim = (
                int(data["embedding_dim"]) if "embedding_dim" in data.files else None
            )
            dictionary_pool_weight = (
                float(data["latent_pool_weight"])
                if "latent_pool_weight" in data.files
                else None
            )
            dictionary_task_id = (
                int(data["task_id"]) if "task_id" in data.files else None
            )
        expected_dim = self.tmt.embedding_dim
        if self.keys.ndim != 2 or self.keys.shape[1] != expected_dim:
            raise ValueError(
                f"dictionary keys must be [N,{expected_dim}] for this checkpoint, "
                f"got {self.keys.shape}"
            )
        if (
            dictionary_embedding_dim is not None
            and dictionary_embedding_dim != expected_dim
        ):
            raise ValueError(
                f"dictionary embedding_dim {dictionary_embedding_dim} does not match "
                f"checkpoint embedding_dim {expected_dim}"
            )
        if self.values.shape != (len(self.keys), 7, 7):
            raise ValueError(f"dictionary values must be [N,7,7], got {self.values.shape}")
        if not np.isclose(dictionary_weight, self.deployment_weight, atol=1e-3):
            raise ValueError(
                f"dictionary weight {dictionary_weight:.4f} does not match the "
                f"server deployment weight {self.deployment_weight:.4f}"
            )
        if self.tmt.latent_pool is not None:
            if dictionary_pool_weight is None:
                raise ValueError(
                    "pooled checkpoint requires dictionary latent_pool_weight metadata"
                )
            if not np.isclose(
                dictionary_pool_weight, self.latent_pool_weight, atol=1e-5
            ):
                raise ValueError(
                    f"dictionary latent pool weight {dictionary_pool_weight:.6f} "
                    f"does not match checkpoint weight {self.latent_pool_weight:.6f}"
                )
        if self.tmt.task_embedding is not None:
            if dictionary_task_id is None:
                raise ValueError("task-conditioned checkpoint requires dictionary task_id")
            if not 0 <= dictionary_task_id < config.task_count:
                raise ValueError(
                    f"dictionary task_id {dictionary_task_id} is outside "
                    f"[0, {config.task_count})"
                )
            self.task_id = dictionary_task_id
            checkpoint_instructions = checkpoint.get("instruction")
            expected_instruction = (
                checkpoint_instructions[self.task_id]
                if isinstance(checkpoint_instructions, list)
                else checkpoint_instructions
            )
            if self.instruction != expected_instruction:
                raise ValueError(
                    f"dictionary instruction {self.instruction!r} does not match "
                    f"checkpoint task {self.task_id}: {expected_instruction!r}"
                )
        else:
            # Old dictionaries and checkpoints remain valid; task metadata has
            # no effect unless the model explicitly enables conditioning.
            self.task_id = None
        self.tmt_checkpoint = str(tmt_checkpoint.resolve())
        self.dictionary_path = str(dictionary_path.resolve())
        self.best_epoch = int(checkpoint["best_epoch"])
        self.asic = None
        self.asic_keys = None
        if self.local_precision == "asic_bf8_bf16":
            if asic_scales is None:
                raise ValueError("ASIC local precision requires --asic-scales")
            if (
                config.latent_tokens
                or config.latent_pool_seeds
                or config.task_count
                or not config.use_previous_observation
            ):
                raise ValueError(
                    "ASIC TMT runtime supports the reference suite_aux0 checkpoint"
                )
            scales = ScaleTable.load(asic_scales)
            required = (
                "theia.patch.activation",
                "theia.patch.weight",
                "tmt.img_proj.activation",
                "tmt.img_proj.weight",
                "tmt.output_proj.activation",
                "tmt.output_proj.weight",
            )
            missing = [name for name in required if name not in scales.scales]
            if missing:
                raise ValueError(f"ASIC scale table is incompatible: missing {missing}")
            self.asic = AsicSimulator(scales, output_chunk=asic_output_chunk)
            self.asic_keys = self.keys.to(torch.bfloat16)

    @property
    def metadata(self) -> dict:
        return {
            "policy_type": "tmt_skip_vla_action_head",
            "exact_backend": "vla_jepa_full_action_head",
            "exact_flow_matching_dit": "called",
            "exact_state_conditioning": True,
            "local_backend": "tmt_asymmetric_top1",
            "local_flow_matching_dit": "not_called",
            "action_horizon": 7,
            "context_horizon": 7,
            "instruction": self.instruction,
            "dictionary": self.dictionary_path,
            "dictionary_rows": len(self.values),
            "tmt_checkpoint": self.tmt_checkpoint,
            "tmt_epoch": self.best_epoch,
            "embedding_dim": self.tmt.embedding_dim,
            "deployment_weight": self.deployment_weight,
            "latent_pool_weight": self.latent_pool_weight,
            "latent_input": self.tmt.config.latent_input,
            "task_conditioning": self.tmt.task_embedding is not None,
            "task_id": self.task_id,
            "unnorm_key": self.unnorm_key,
            "theia_model": FrozenTheia.MODEL_NAME,
            "local_precision": self.local_precision,
            "local_numeric_contract": (
                {
                    **self.asic.scales.metadata,
                    "simulator_output_chunk": self.asic.output_chunk,
                }
                if self.asic is not None
                else None
            ),
            "local_dictionary_key_dtype": (
                "bfloat16" if self.asic is not None else str(self.keys.dtype)
            ),
            "local_retrieval_score": (
                "bf16_dot_product" if self.asic is not None else "reference_cdist"
            ),
        }

    def _unnormalize(self, normalized: np.ndarray) -> np.ndarray:
        stats = self.action_stats
        low = np.asarray(stats["min"], dtype=np.float32)
        high = np.asarray(stats["max"], dtype=np.float32)
        mask = np.asarray(stats.get("mask", np.ones_like(low, dtype=bool)), dtype=bool)
        value = np.clip(np.asarray(normalized, dtype=np.float32), -1.0, 1.0).copy()
        value[..., 6] = (value[..., 6] >= 0.5).astype(np.float32)
        return np.where(mask, 0.5 * (value + 1.0) * (high - low) + low, value)

    def _exact(self, batch_images, instructions, with_tokens=False, **kwargs) -> dict:
        inference_seed = kwargs.pop("inference_seed", None)
        if inference_seed is not None:
            torch.manual_seed(int(inference_seed))
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(int(inference_seed))
        result = self.vla.predict_action(
            batch_images=batch_images,
            instructions=instructions,
            output_mode="actions",
            **kwargs,
        )
        normalized = np.asarray(result["normalized_actions"], dtype=np.float32)
        actions = self._unnormalize(normalized)
        if actions.shape[1:] != (7, 7):
            raise ValueError(f"VLA-JEPA returned {actions.shape}, expected [B,7,7]")
        response = {
            "inference_mode": "exact",
            "actions": actions,
            "normalized_actions": normalized,
        }
        if with_tokens:
            # Episode-initial conditioning for latent_input="initial" checkpoints:
            # the client requests this once per episode, on its first exact call.
            tokens = self.vla.predict_action(
                batch_images=batch_images,
                instructions=instructions,
                output_mode="embodied_tokens",
            )["embodied_action_tokens"]
            response["embodied_tokens"] = np.asarray(tokens, dtype=np.float32)
        return response

    def _local(
        self,
        batch_images,
        previous_images,
        previous_actions,
        current_state,
        initial_latent=None,
    ) -> dict:
        if any(len(pair) != 2 for pair in batch_images) or any(
            len(pair) != 2 for pair in previous_images
        ):
            raise ValueError("current and previous image entries require two cameras")
        current_primary = np.stack([np.asarray(pair[0], dtype=np.uint8) for pair in batch_images])
        current_wrist = np.stack([np.asarray(pair[1], dtype=np.uint8) for pair in batch_images])
        previous_primary = np.stack(
            [np.asarray(pair[0], dtype=np.uint8) for pair in previous_images]
        )
        previous_wrist = np.stack(
            [np.asarray(pair[1], dtype=np.uint8) for pair in previous_images]
        )

        def bchw(value: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.array(value, copy=True)).permute(0, 3, 1, 2).to(self.device)

        primary = torch.cat([bchw(current_primary), bchw(previous_primary)])
        wrist = torch.cat([bchw(current_wrist), bchw(previous_wrist)])
        actions = torch.from_numpy(
            np.array(previous_actions, dtype=np.float32, copy=True)
        ).to(self.device)
        proprio = torch.from_numpy(
            np.array(current_state, dtype=np.float32, copy=True)
        ).to(self.device)
        batch = len(batch_images)
        if actions.shape != (batch, 7, 7) or proprio.shape != (batch, 8):
            raise ValueError(
                f"local context shapes must be actions [B,7,7], state [B,8]; "
                f"got {actions.shape}, {proprio.shape}"
            )
        if self.tmt.latent_input_proj is not None:
            if initial_latent is None:
                raise ValueError(
                    "this TMT checkpoint requires initial_latent "
                    "(episode-initial embodied tokens)"
                )
            z0 = torch.from_numpy(
                np.array(initial_latent, dtype=np.float32, copy=True)
            ).to(self.device)
            expected = (
                batch,
                self.tmt.config.latent_tokens,
                self.tmt.config.latent_input_dim,
            )
            if tuple(z0.shape) != expected:
                raise ValueError(
                    f"initial_latent must be {expected}, got {tuple(z0.shape)}"
                )
            # Unit slots, matching the training-side _unit_slots convention.
            z0 = torch.nn.functional.normalize(z0, dim=-1)
        else:
            z0 = None
        with torch.inference_mode():
            if self.asic is not None:
                visual = theia_grid_tokens(
                    self.asic, self.vision, primary, wrist, grid=7
                )
                query = tmt_embedding(
                    self.asic,
                    self.tmt,
                    image_current=visual[:batch],
                    image_previous=visual[batch:],
                    previous_actions=actions,
                    current_proprio=proprio,
                )
                if self.asic_keys is None:
                    raise RuntimeError("ASIC TMT dictionary is not initialized")
                best_similarity, best = bf16_top1(
                    self.asic, query, self.asic_keys
                )
                # Reporting only; selection above is the authoritative BF16 dot.
                best_distance = torch.sqrt(
                    torch.clamp(2.0 - 2.0 * best_similarity.float(), min=0.0)
                )
            else:
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.use_bf16,
                ):
                    visual = grid_tokens(self.vision, primary, wrist, grid=7)
                    query, _ = self.tmt.embed(
                        image_current=visual[:batch],
                        image_previous=visual[batch:],
                        previous_actions=actions,
                        current_proprio=proprio,
                        initial_latent=z0,
                        task_id=(
                            torch.full(
                                (batch,),
                                self.task_id,
                                dtype=torch.long,
                                device=self.device,
                            )
                            if self.task_id is not None
                            else None
                        ),
                    )
                distance = torch.cdist(query.float(), self.keys)
                best_distance, best = distance.min(dim=1)
                best_similarity = None
        rows = best.cpu().numpy()
        result = {
            "inference_mode": "local",
            "actions": self.values[rows].copy(),
            "retrieval_row": rows.astype(np.int64),
            "retrieval_distance": best_distance.float().cpu().numpy(),
            "retrieval_episode": self.episodes[rows].copy(),
            "retrieval_frame": self.frames[rows].copy(),
            "retrieval_source_row": self.source_rows[rows].copy(),
        }
        if best_similarity is not None:
            result["retrieval_similarity"] = (
                best_similarity.float().cpu().numpy()
            )
        return result

    def predict_action(
        self,
        batch_images,
        instructions,
        inference_mode="exact",
        canonical_instructions=None,
        **kwargs,
    ) -> dict:
        validate_cache_routing_instructions(
            expected=self.instruction,
            instructions=instructions,
            canonical_instructions=canonical_instructions,
        )
        if inference_mode == "exact":
            return self._exact(batch_images, instructions, **kwargs)
        if inference_mode == "local":
            required = {
                name: kwargs.pop(name, None)
                for name in ("previous_images", "previous_actions", "current_state")
            }
            initial_latent = kwargs.pop("initial_latent", None)
            missing = [name for name, value in required.items() if value is None]
            if missing:
                raise ValueError(f"local query is missing {missing}")
            if kwargs:
                raise ValueError(f"unexpected local arguments: {sorted(kwargs)}")
            return self._local(
                batch_images=batch_images, initial_latent=initial_latent, **required
            )
        raise ValueError(f"inference_mode must be exact or local, got {inference_mode!r}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt_path", type=Path, required=True)
    parser.add_argument("--tmt-checkpoint", type=Path, required=True)
    parser.add_argument("--dictionary", type=Path, required=True)
    parser.add_argument("--port", type=int, default=10094)
    parser.add_argument("--cuda", default=0)
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--theia-local-files-only", action="store_true")
    parser.add_argument("--unnorm-key", default=None)
    parser.add_argument(
        "--deployment-weight",
        default="0.5",
        help="'trained' keeps the checkpoint's learned branch weight; otherwise a "
        "float in (0,1) applied to live queries and validated against the dictionary",
    )
    parser.add_argument(
        "--local-precision",
        choices=LOCAL_PRECISIONS,
        default="reference",
        help="reference preserves the existing local path; asic_bf8_bf16 uses "
        "OCP-E5M2 operands and an explicit BF16 accumulator",
    )
    parser.add_argument(
        "--asic-scales",
        type=Path,
        help="frozen static per-tensor scale JSON; required for ASIC precision",
    )
    parser.add_argument("--asic-output-chunk", type=int, default=32)
    return parser


def main(args: argparse.Namespace) -> None:
    device = torch.device(f"cuda:{args.cuda}")
    vla = baseframework.from_pretrained(args.ckpt_path)
    if args.use_bf16:
        vla = vla.to(torch.bfloat16)
    vla = vla.to(device).eval()
    policy = TMTVLAJEPAService(
        vla,
        args.ckpt_path,
        args.tmt_checkpoint,
        args.dictionary,
        device,
        args.use_bf16,
        args.theia_local_files_only,
        args.unnorm_key,
        deployment_weight=args.deployment_weight,
        local_precision=args.local_precision,
        asic_scales=args.asic_scales,
        asic_output_chunk=args.asic_output_chunk,
    )
    logging.info("creating TMT/VLA-JEPA server on %s", socket.gethostname())
    logging.info("metadata=%s", policy.metadata)
    WebsocketPolicyServer(policy, "0.0.0.0", args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(build_argparser().parse_args())
