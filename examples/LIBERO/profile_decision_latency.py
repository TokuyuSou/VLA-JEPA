"""Measure per-decision latency of the exact VLA-JEPA path and the local paths.

One decision is one seven-step action chunk: the server receives observations and
proprioception and returns ``[B, 7, 7]`` actions.  This loads exactly the service
object the closed-loop policy server serves, with the arguments
``scripts/run_full_skip_sweep_task_group.sh`` uses, and times its
``predict_action`` in both inference modes.  Nothing is written to any evaluation
result directory and no server code is modified.

Two passes are run per mode.  The reported latency comes from the uninstrumented
pass; the stage breakdown comes from a second pass that inserts
``torch.cuda.synchronize`` around each stage and is therefore slightly slower in
total.

Usage (inside the policy container):
  python -m examples.LIBERO.profile_decision_latency \\
      --method tmt --task-suite libero_10 --task-id 0 --iters 30
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

RUNTIME = Path("/persistent")
VLA_CHECKPOINT = RUNTIME / "models/VLA-JEPA-release/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt"
ACTION_HORIZON = 7
STATE_DIM = 8
# The evaluator resizes only the exact-path images; local queries carry the raw
# 256x256 renders and Theia rescales them itself.
EXACT_RESOLUTION = 224
LOCAL_RESOLUTION = 256


class StageTimer:
    """Wrap bound attributes so each call records its own synchronized time."""

    def __init__(self) -> None:
        self.records: dict[str, list[float]] = {}
        self._restore: list[tuple[object, str, object]] = []
        self.enabled = False

    def wrap(self, owner: object, name: str, label: str) -> None:
        original = getattr(owner, name)
        self._restore.append((owner, name, original))
        self.records.setdefault(label, [])

        def wrapped(*args, **kwargs):
            if not self.enabled:
                return original(*args, **kwargs)
            torch.cuda.synchronize()
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                torch.cuda.synchronize()
                self.records[label].append(time.perf_counter() - started)

        setattr(owner, name, wrapped)

    def reset(self) -> None:
        for label in self.records:
            self.records[label] = []

    def restore(self) -> None:
        for owner, name, original in self._restore:
            setattr(owner, name, original)
        self._restore = []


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


def time_call(call, iters: int, warmup: int, after_warmup=None) -> list[float]:
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    if after_warmup is not None:
        after_warmup()
    samples = []
    for _ in range(iters):
        torch.cuda.synchronize()
        started = time.perf_counter()
        call()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - started)
    return samples


def images(batch: int, resolution: int, rng: np.random.Generator) -> list[list[np.ndarray]]:
    return [
        [
            rng.integers(0, 256, (resolution, resolution, 3), dtype=np.uint8),
            rng.integers(0, 256, (resolution, resolution, 3), dtype=np.uint8),
        ]
        for _ in range(batch)
    ]


def build_single_stage(args, device: torch.device, vla):
    from deployment.model_server.server_single_stage_predictor import SingleStageSkipPolicy

    task_name = f"{args.task_suite}_task{args.task_id}"
    return SingleStageSkipPolicy(
        vla=vla,
        dictionary=RUNTIME / "oracles" / f"{task_name}_stride1",
        checkpoint_path=RUNTIME
        / "observation_centric_predictor"
        / f"{args.task_suite}_multitask/runs"
        / "d256_l4_cosine_only_balanced_rollout1_maxupd1.5_seed7/checkpoints/best.pt",
        device=device,
        use_bf16=True,
        theia_local_files_only=True,
        task_id=args.task_id,
        compressed_keys=RUNTIME
        / "anchored_predictor"
        / task_name
        / f"compression/pca{args.pca_dim}_seed7",
        exact_backend="vla_action_head",
        vla_checkpoint=VLA_CHECKPOINT,
        unnorm_key="franka",
    )


def build_tmt(args, device: torch.device, vla):
    from deployment.model_server.server_tmt_retriever import TMTVLAJEPAService

    run = RUNTIME / "tmt_retriever" / f"{args.task_suite}_suite/runs/d192_l3_seed7_suite_aux0"
    return TMTVLAJEPAService(
        vla,
        VLA_CHECKPOINT,
        run / "model_best.pt",
        run / f"dictionary_task{args.task_id:02d}.npz",
        device,
        use_bf16=True,
        theia_local_files_only=True,
        unnorm_key="franka",
        deployment_weight="0.5",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("single", "tmt"), required=True)
    parser.add_argument("--task-suite", default="libero_10")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--pca-dim", type=int, default=128)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--cuda", default=0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    from starVLA.model.framework.base_framework import baseframework

    device = torch.device(f"cuda:{args.cuda}")
    rng = np.random.default_rng(7)
    load_started = time.perf_counter()
    vla = baseframework.from_pretrained(VLA_CHECKPOINT).to(torch.bfloat16).to(device).eval()
    service = (
        build_single_stage(args, device, vla)
        if args.method == "single"
        else build_tmt(args, device, vla)
    )
    load_seconds = time.perf_counter() - load_started

    metadata = service.metadata
    instruction = metadata["instruction"]
    batch = args.batch

    timer = StageTimer()
    # Exact path: image/text preprocessing, the Qwen3-VL forward, and the
    # Flow-matching DiT action head.
    timer.wrap(vla.qwen_vl_interface, "build_qwenvl_inputs", "exact.preprocess")
    timer.wrap(vla.qwen_vl_interface, "forward", "exact.qwenvl")
    timer.wrap(vla.action_model, "predict_action", "exact.flow_matching_dit")
    timer.wrap(service.vision, "tokens", "local.theia")
    if args.method == "single":
        timer.wrap(service.predictor, "forward", "local.predictor")
        timer.wrap(service, "_retrieve", "local.retrieval")
    else:
        timer.wrap(service.tmt, "embed", "local.tmt_encoder")

    exact_payload = {
        "batch_images": images(batch, EXACT_RESOLUTION, rng),
        "instructions": [instruction] * batch,
        "inference_mode": "exact",
        "state": [rng.standard_normal((batch, STATE_DIM)).astype(np.float32)],
        "do_sample": False,
        "use_ddim": True,
        "num_ddim_steps": 10,
        "inference_seed": 7,
    }

    def exact_call():
        return service.predict_action(**exact_payload)

    exact_probe = exact_call()
    if args.method == "single":
        local_payload = {
            "batch_images": images(batch, LOCAL_RESOLUTION, rng),
            "instructions": [instruction] * batch,
            "inference_mode": "local",
            "previous_tokens": np.asarray(
                exact_probe["embodied_action_tokens"], dtype=np.float32
            ),
            "executed_actions": rng.standard_normal(
                (batch, ACTION_HORIZON, 7)
            ).astype(np.float32),
            "state_before": rng.standard_normal((batch, STATE_DIM)).astype(np.float32),
            "state_after": rng.standard_normal((batch, STATE_DIM)).astype(np.float32),
        }
    else:
        local_payload = {
            "batch_images": images(batch, LOCAL_RESOLUTION, rng),
            "instructions": [instruction] * batch,
            "inference_mode": "local",
            "previous_images": images(batch, LOCAL_RESOLUTION, rng),
            "previous_actions": rng.standard_normal(
                (batch, ACTION_HORIZON, 7)
            ).astype(np.float32),
            "current_state": rng.standard_normal((batch, STATE_DIM)).astype(np.float32),
        }
        if service.tmt.latent_input_proj is not None:
            local_payload["initial_latent"] = rng.standard_normal(
                (
                    batch,
                    service.tmt.config.latent_tokens,
                    service.tmt.config.latent_input_dim,
                )
            ).astype(np.float32)

    def local_call():
        return service.predict_action(**local_payload)

    local_probe = local_call()
    for name, probe in (("exact", exact_probe), ("local", local_probe)):
        actions = np.asarray(probe["actions"], dtype=np.float32)
        if actions.shape != (batch, ACTION_HORIZON, 7):
            raise RuntimeError(f"{name} returned actions {actions.shape}")

    result = {
        "method": args.method,
        "task_suite": args.task_suite,
        "task_id": args.task_id,
        "batch": batch,
        "iters": args.iters,
        "warmup": args.warmup,
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "model_load_seconds": load_seconds,
        "dictionary_rows": int(
            len(service.values)
            if args.method == "tmt"
            else len(service.exact.dictionary.actions)
        ),
        "server_metadata": metadata,
        "latency": {},
        "stages": {},
    }

    for mode, call in (("exact", exact_call), ("local", local_call)):
        timer.enabled = False
        result["latency"][mode] = summarize(time_call(call, args.iters, args.warmup))
        timer.enabled = True
        instrumented = time_call(call, args.iters, args.warmup, after_warmup=timer.reset)
        timer.enabled = False
        stages = {
            label: summarize(samples)
            for label, samples in timer.records.items()
            if samples
        }
        measured = sum(stage["mean_ms"] for stage in stages.values())
        total = summarize(instrumented)
        stages["_instrumented_total"] = total
        stages["_unattributed_ms"] = total["mean_ms"] - measured
        result["stages"][mode] = stages

    timer.restore()
    print(json.dumps(result, indent=2, default=str))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
