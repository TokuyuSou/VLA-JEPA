"""Measure the client-observed round trip of one decision against a live server.

This is the same quantity `eval_single_stage_closed_loop*.py` records as
`mean_exact_latency_seconds` / `mean_local_latency_seconds`, but with a single
client and no other worker competing for the GPU, so it isolates websocket and
msgpack transport from queueing.  It only sends requests; nothing is written to
an evaluation result directory.

Usage (inside any container that can reach the policy port):
  python -m examples.LIBERO.profile_roundtrip_latency \\
      --backend tmt --host 127.0.0.1 --port 10730 --iters 30
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy

ACTION_HORIZON = 7
STATE_DIM = 8
EXACT_RESOLUTION = 224
LOCAL_RESOLUTION = 256


def summarize(samples: list[float]) -> dict:
    values = sorted(samples)
    return {
        "count": len(values),
        "mean_ms": 1000.0 * statistics.fmean(values),
        "median_ms": 1000.0 * statistics.median(values),
        "p90_ms": 1000.0 * values[max(0, round(0.9 * len(values)) - 1)],
        "min_ms": 1000.0 * values[0],
        "max_ms": 1000.0 * values[-1],
        "stdev_ms": 1000.0 * (statistics.stdev(values) if len(values) > 1 else 0.0),
    }


def images(resolution: int, rng: np.random.Generator) -> list[list[np.ndarray]]:
    return [
        [
            rng.integers(0, 256, (resolution, resolution, 3), dtype=np.uint8),
            rng.integers(0, 256, (resolution, resolution, 3), dtype=np.uint8),
        ]
    ]


def call(client: WebsocketClientPolicy, payload: dict) -> dict:
    response = client.infer(payload)
    if not response.get("ok", False):
        raise RuntimeError(f"policy inference failed: {response.get('error', response)}")
    return response["data"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("single_stage", "tmt"), required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    rng = np.random.default_rng(7)
    client = WebsocketClientPolicy(args.host, args.port)
    metadata = client.get_server_metadata()
    instruction = metadata["instruction"]

    exact_payload = {
        "batch_images": images(EXACT_RESOLUTION, rng),
        "instructions": [instruction],
        "inference_mode": "exact",
        "state": [rng.standard_normal((1, STATE_DIM)).astype(np.float32)],
        "do_sample": False,
        "use_ddim": True,
        "num_ddim_steps": 10,
        "inference_seed": 7,
    }
    exact_probe = call(client, exact_payload)

    if args.backend == "single_stage":
        local_payload = {
            "batch_images": images(LOCAL_RESOLUTION, rng),
            "instructions": [instruction],
            "inference_mode": "local",
            "previous_tokens": np.asarray(
                exact_probe["embodied_action_tokens"], dtype=np.float32
            ),
            "executed_actions": rng.standard_normal((1, ACTION_HORIZON, 7)).astype(np.float32),
            "state_before": rng.standard_normal((1, STATE_DIM)).astype(np.float32),
            "state_after": rng.standard_normal((1, STATE_DIM)).astype(np.float32),
        }
    else:
        local_payload = {
            "batch_images": images(LOCAL_RESOLUTION, rng),
            "instructions": [instruction],
            "inference_mode": "local",
            "previous_images": images(LOCAL_RESOLUTION, rng),
            "previous_actions": rng.standard_normal((1, ACTION_HORIZON, 7)).astype(np.float32),
            "current_state": rng.standard_normal((1, STATE_DIM)).astype(np.float32),
        }
    call(client, local_payload)

    result = {
        "backend": args.backend,
        "host": args.host,
        "port": args.port,
        "iters": args.iters,
        "server_metadata": metadata,
        "roundtrip": {},
    }
    for mode, payload in (("exact", exact_payload), ("local", local_payload)):
        for _ in range(args.warmup):
            call(client, payload)
        samples = []
        for _ in range(args.iters):
            started = time.perf_counter()
            call(client, payload)
            samples.append(time.perf_counter() - started)
        result["roundtrip"][mode] = summarize(samples)

    client.close()
    print(json.dumps(result, indent=2, default=str))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
