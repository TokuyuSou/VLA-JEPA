"""Fast contract checks for selectable single-stage exact backends."""

from __future__ import annotations

import json

import numpy as np

from deployment.model_server.server_single_stage_predictor import (
    SingleStageSkipPolicy,
    build_argparser,
)
from examples.LIBERO.observation_centric_predictor.exact_backend import (
    validate_exact_backend_metadata,
)


class FakeVLA:
    def __init__(self) -> None:
        self.calls = []

    def predict_action(self, batch_images, instructions, output_mode="actions", **kwargs):
        self.calls.append(
            {
                "batch_images": batch_images,
                "instructions": instructions,
                "output_mode": output_mode,
                "kwargs": kwargs,
            }
        )
        batch = len(batch_images)
        normalized = np.zeros((batch, 7, 7), dtype=np.float32)
        normalized[..., :6] = 0.5
        normalized[..., 6] = 0.75
        return {
            "normalized_actions": normalized,
            "embodied_action_tokens": np.ones((batch, 2, 4), dtype=np.float32),
        }


class FakeExact:
    class Dictionary:
        metadata = {"instruction": "instruction"}

    dictionary = Dictionary()

    def __init__(self) -> None:
        self.calls = 0

    def predict_action(self, batch_images, instructions, **kwargs):
        self.calls += 1
        return {
            "retrieved_actions": np.zeros((len(batch_images), 7, 7), dtype=np.float32),
            "embodied_action_tokens": np.ones(
                (len(batch_images), 2, 4), dtype=np.float32
            ),
            "retrieval_row": np.zeros(len(batch_images), dtype=np.int64),
        }


def main() -> None:
    parser = build_argparser()
    parsed = parser.parse_args(
        [
            "--ckpt_path",
            "vla.pt",
            "--dictionary",
            "dictionary",
            "--predictor-checkpoint",
            "predictor.pt",
        ]
    )
    assert parsed.exact_backend == "vla_action_head"

    policy = SingleStageSkipPolicy.__new__(SingleStageSkipPolicy)
    policy.vla = FakeVLA()
    policy.exact = FakeExact()
    policy.exact_backend = "vla_action_head"
    policy.model_latent_shape = (2, 4)
    policy.action_stats = {
        "min": np.full(7, -2.0, dtype=np.float32),
        "max": np.full(7, 2.0, dtype=np.float32),
        "mask": np.ones(7, dtype=bool),
    }
    state = np.arange(8, dtype=np.float32)[None, None]
    result = policy.predict_action(
        batch_images=[["primary", "wrist"]],
        instructions=["instruction"],
        inference_mode="exact",
        state=state,
        do_sample=False,
        use_ddim=True,
        num_ddim_steps=10,
    )
    assert len(policy.vla.calls) == 1
    assert policy.vla.calls[0]["output_mode"] == "actions"
    assert policy.vla.calls[0]["kwargs"]["state"] is state
    assert result["actions"].shape == (1, 7, 7)
    assert result["embodied_action_tokens"].shape == (1, 2, 4)
    np.testing.assert_allclose(result["actions"][..., :6], 1.0)
    np.testing.assert_allclose(result["actions"][..., 6], 2.0)
    assert result["inference_mode"] == "exact"

    policy.exact_backend = "token_retrieval"
    token_result = policy.predict_action(
        batch_images=[["primary", "wrist"]],
        instructions=["instruction"],
        inference_mode="exact",
    )
    assert policy.exact.calls == 1
    assert token_result["actions"] is token_result["retrieved_actions"]
    assert token_result["inference_mode"] == "exact"

    assert (
        validate_exact_backend_metadata(
            {
                "exact_backend": "vla_jepa_full_action_head",
                "exact_flow_matching_dit": "called",
                "local_flow_matching_dit": "not_called",
            }
        )
        == "vla_jepa_full_action_head"
    )
    assert (
        validate_exact_backend_metadata(
            {
                "cloud_backend": "exact_vla_embodied_tokens_top1",
                "flow_matching_dit": "never_called",
            }
        )
        == "exact_vla_embodied_tokens_top1"
    )
    try:
        validate_exact_backend_metadata(
            {
                "exact_backend": "vla_jepa_full_action_head",
                "exact_flow_matching_dit": "not_called",
            }
        )
    except ValueError:
        pass
    else:
        raise AssertionError("inconsistent DiT metadata was accepted")

    print(
        json.dumps(
            {
                "status": "ok",
                "default_exact_backend": parsed.exact_backend,
                "vla_calls": len(policy.vla.calls),
                "action_shape": list(result["actions"].shape),
                "token_shape": list(result["embodied_action_tokens"].shape),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
