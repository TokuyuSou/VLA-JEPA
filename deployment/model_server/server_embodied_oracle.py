"""Serve VLA-JEPA exact-latent top-1 retrieval without its action head."""

from __future__ import annotations

import argparse
import logging
import socket
from pathlib import Path

import numpy as np
import torch

from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
from examples.LIBERO.latent_retrieval import LatentRetrievalIndex
from starVLA.model.framework.base_framework import baseframework


class EmbodiedOraclePolicy:
    """Use exact embodied-action tokens to retrieve demonstrated action chunks."""

    def __init__(
        self,
        policy,
        dictionary: str | Path,
        device: torch.device,
        compressed_keys: str | Path | None = None,
        output_latent_shape: tuple[int, int] | None = None,
    ) -> None:
        self.policy = policy
        self.device = device
        self.retrieval = LatentRetrievalIndex(dictionary, device, compressed_keys)
        # Compatibility aliases for existing server adapters.
        self.dictionary = self.retrieval.dictionary
        self.key_store = self.retrieval.key_store
        self.keys = self.retrieval.keys
        self.output_latent_shape = (
            self.retrieval.retrieval_latent_shape
            if output_latent_shape is None
            else tuple(int(value) for value in output_latent_shape)
        )
        self.output_token_space = self.retrieval.token_space(self.output_latent_shape)

        if self.dictionary.metadata.get("anchor_stride") != 1:
            raise ValueError("closed-loop oracle requires a stride-1 dictionary")
        if self.dictionary.actions.shape[1] != 7:
            raise ValueError(
                f"closed-loop oracle requires 7-step chunks, got {self.dictionary.actions.shape}"
            )

    @property
    def metadata(self) -> dict:
        return {
            "policy_type": "embodied_oracle",
            "retrieval": (
                "exact_token_fixed_pca_top1"
                if self.key_store is not None
                else "exact_token_top1"
            ),
            "reranker": "none",
            "dictionary": str(self.dictionary.root),
            "instruction": self.dictionary.metadata["instruction"],
            "anchors": len(self.dictionary.keys),
            "anchor_stride": self.dictionary.metadata["anchor_stride"],
            "action_horizon": self.dictionary.metadata["action_horizon"],
            "key_definition": (
                self.key_store.metadata["projection"]
                if self.key_store is not None
                else self.dictionary.metadata["key_definition"]
            ),
            "key_dtype": self.dictionary.metadata["key_dtype"],
            # `latent_shape` is the response/model contract, not necessarily the
            # dictionary key shape. This keeps full predictor state uncompressed.
            "latent_shape": list(self.output_latent_shape),
            "model_latent_shape": list(self.output_latent_shape),
            "model_token_space": self.output_token_space,
            "key_space": (
                "fixed_slot_pca" if self.key_store is not None else "full_vla_tokens"
            ),
            "compressed_keys": (
                str(self.key_store.root) if self.key_store is not None else None
            ),
            **self.retrieval.metadata,
        }

    def predict_action(self, batch_images, instructions, **kwargs) -> dict:
        expected_instruction = self.dictionary.metadata["instruction"]
        unexpected = [instruction for instruction in instructions if instruction != expected_instruction]
        if unexpected:
            raise ValueError(
                "oracle dictionary instruction mismatch: "
                f"expected {expected_instruction!r}, got {unexpected[0]!r}"
            )

        # Force the early-return path: the Flow-matching DiT is never invoked.
        kwargs.pop("output_mode", None)
        result = self.policy.predict_action(
            batch_images=batch_images,
            instructions=instructions,
            output_mode="embodied_tokens",
            **kwargs,
        )
        full_tokens = np.asarray(result["embodied_action_tokens"], dtype=np.float32)
        tokens = (
            self.retrieval.to_retrieval_space(full_tokens)
            if self.output_token_space == "retrieval"
            else full_tokens
        )
        # These are demonstrated physical LIBERO actions, not normalized
        # action-head outputs. Gripper remains 1=open, 0=close here.
        return self.retrieval.response(tokens)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--dictionary", required=True)
    parser.add_argument("--compressed-keys")
    parser.add_argument("--port", type=int, default=10094)
    parser.add_argument("--cuda", default=0)
    parser.add_argument("--use_bf16", action="store_true")
    return parser


def main(args: argparse.Namespace) -> None:
    device = torch.device(f"cuda:{args.cuda}")
    vla = baseframework.from_pretrained(args.ckpt_path)
    if args.use_bf16:
        vla = vla.to(torch.bfloat16)
    vla = vla.to(device).eval()

    oracle = EmbodiedOraclePolicy(vla, args.dictionary, device, args.compressed_keys)
    hostname = socket.gethostname()
    logging.info("Creating exact-latent oracle server (host: %s)", hostname)
    logging.info("Oracle metadata: %s", oracle.metadata)
    WebsocketPolicyServer(
        policy=oracle,
        host="0.0.0.0",
        port=args.port,
        metadata=oracle.metadata,
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(build_argparser().parse_args())
