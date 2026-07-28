"""Closed-loop full VLA-JEPA exact calls with precharged H=7 TMT skips."""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import logging
import math
import os
import time
from pathlib import Path

import cv2 as cv
import imageio
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy
from examples.LIBERO.evaluation_targets import (
    exact_inference_seed,
    resolve_evaluation_targets,
)
from examples.LIBERO.observation_centric_predictor.closed_loop import (
    PrechargedStepWeightedSkipPolicy,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
DUMMY_ACTION = [0.0] * 6 + [-1.0]
HORIZON = 7
RESOLUTION = 256
COLORS = {"exact": np.array([40, 120, 255]), "local": np.array([255, 135, 35])}


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    temporary.replace(path)


def _axis_angle(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion).copy()
    quaternion[3] = np.clip(quaternion[3], -1.0, 1.0)
    denominator = np.sqrt(1.0 - quaternion[3] ** 2)
    if math.isclose(denominator, 0.0):
        return np.zeros(3)
    return quaternion[:3] * 2.0 * math.acos(quaternion[3]) / denominator


def _state(observation: dict) -> np.ndarray:
    return np.concatenate(
        [
            observation["robot0_eef_pos"],
            _axis_angle(observation["robot0_eef_quat"]),
            observation["robot0_gripper_qpos"],
        ]
    ).astype(np.float32)


def _images(observation: dict) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.ascontiguousarray(observation["agentview_image"][::-1, ::-1]),
        np.ascontiguousarray(observation["robot0_eye_in_hand_image"][::-1, ::-1]),
    )


def _video_frame(primary: np.ndarray, wrist: np.ndarray, source: str) -> np.ndarray:
    frame = np.concatenate([primary, wrist], axis=1).copy()
    color, width = COLORS[source], 5
    frame[:width] = color
    frame[-width:] = color
    frame[:, :width] = color
    frame[:, -width:] = color
    return frame


def _environment(task, seed: int):
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    environment = OffScreenRenderEnv(
        bddl_file_name=str(bddl),
        camera_heights=RESOLUTION,
        camera_widths=RESOLUTION,
    )
    environment.seed(seed)
    return environment


def _max_steps(suite: str) -> int:
    return {
        "libero_spatial": 250,
        "libero_object": 280,
        "libero_goal": 300,
        "libero_10": 520,
        "libero_90": 400,
    }[suite]


def _infer(client: WebsocketClientPolicy, payload: dict) -> dict:
    response = client.infer(payload)
    if not response.get("ok", False):
        raise RuntimeError(f"policy inference failed: {response.get('error', response)}")
    return response["data"]


def evaluate(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"evaluation output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "videos").mkdir()

    suite = benchmark.get_benchmark_dict()[args.task_suite]()
    target_set = resolve_evaluation_targets(
        suite=suite,
        task_suite=args.task_suite,
        canonical_task_id=args.task_id,
        start_trial=args.start_trial,
        trials=args.trials,
        libero_plus_manifest=args.libero_plus_manifest,
        libero_plus_category=args.libero_plus_category,
        libero_plus_subset=args.libero_plus_subset,
    )
    client = WebsocketClientPolicy(args.host, args.port)
    metadata = client.get_server_metadata()
    if metadata.get("policy_type") != "tmt_skip_vla_action_head":
        raise ValueError(f"wrong policy server: {metadata}")
    if (
        args.expected_local_precision is not None
        and metadata.get("local_precision") != args.expected_local_precision
    ):
        raise ValueError(
            "server local precision differs: "
            f"{metadata.get('local_precision')!r} != "
            f"{args.expected_local_precision!r}"
        )
    if metadata.get("exact_flow_matching_dit") != "called":
        raise ValueError("exact backend does not declare full VLA-JEPA inference")
    if metadata.get("instruction") != target_set.canonical_instruction:
        raise ValueError(
            "canonical task instruction and TMT dictionary differ"
        )
    if int(metadata.get("action_horizon", -1)) != HORIZON:
        raise ValueError("server horizon is not seven")
    # latent_input="initial" checkpoints condition local queries on the episode-
    # initial embodied tokens, fetched once from the first exact call per episode.
    needs_initial = metadata.get("latent_input") == "initial"

    max_steps = args.max_steps or _max_steps(args.task_suite)
    episodes, retrievals = [], []
    total_latency = {"exact": 0.0, "local": 0.0}
    for target in target_set.targets:
        trial = target.trial
        task = target.task
        environment = _environment(task, args.seed)
        environment.reset()
        observation = environment.set_init_state(target.initial_state)
        for _ in range(args.num_steps_wait):
            observation, _, _, _ = environment.step(DUMMY_ACTION)

        schedule = PrechargedStepWeightedSkipPolicy(
            args.skip_rate, HORIZON, HORIZON, precharge=True
        )
        queue: collections.deque[np.ndarray] = collections.deque()
        frames: collections.deque[tuple[np.ndarray, np.ndarray]] = collections.deque(
            maxlen=HORIZON
        )
        realized: list[np.ndarray] = []
        queries = {"exact": 0, "local": 0}
        steps = {"exact": 0, "local": 0}
        active_source = "exact"
        initial_tokens = None
        success = False
        retrieval_start = len(retrievals)
        video_path = output / "videos" / f"{target.video_stem}.mp4"
        writer = imageio.get_writer(
            video_path,
            fps=10,
            codec="libx264",
            quality=8,
            macro_block_size=None,
            ffmpeg_log_level="error",
        )
        try:
            for step in range(max_steps):
                primary, wrist = _images(observation)
                state = _state(observation)
                if not queue:
                    can_skip = len(realized) >= HORIZON and len(frames) == HORIZON
                    use_local = can_skip and schedule.decide()
                    mode = "local" if use_local else "exact"
                    payload = {
                        "batch_images": [[primary, wrist]],
                        "instructions": [target.instruction],
                        "inference_mode": mode,
                    }
                    if target.libero_plus is not None:
                        payload["canonical_instructions"] = [
                            target.canonical_instruction
                        ]
                    if use_local:
                        previous_primary, previous_wrist = frames[0]
                        payload.update(
                            {
                                "previous_images": [[previous_primary, previous_wrist]],
                                "previous_actions": [np.stack(realized[-HORIZON:])],
                                "current_state": [state],
                            }
                        )
                        if needs_initial:
                            if initial_tokens is None:
                                raise RuntimeError(
                                    "local query before the first exact call"
                                )
                            payload["initial_latent"] = [initial_tokens]
                    else:
                        payload["batch_images"] = [
                            [
                                cv.resize(primary, (224, 224), interpolation=cv.INTER_AREA),
                                cv.resize(wrist, (224, 224), interpolation=cv.INTER_AREA),
                            ]
                        ]
                        payload.update(
                            {
                                # Match the official evaluator: [B=1,T=1,state_dim=8].
                                "state": [state[None]],
                                "do_sample": False,
                                "use_ddim": True,
                                "num_ddim_steps": 10,
                                "inference_seed": exact_inference_seed(
                                    args.seed,
                                    args.task_suite,
                                    target,
                                    step,
                                ),
                            }
                        )
                        if needs_initial and initial_tokens is None:
                            payload["with_tokens"] = True
                    started = time.perf_counter()
                    result = _infer(client, payload)
                    latency = time.perf_counter() - started
                    if result.get("inference_mode") != mode:
                        raise RuntimeError("server returned a different inference mode")
                    chunk = np.asarray(result["actions"], dtype=np.float32)[0]
                    if chunk.shape != (HORIZON, 7):
                        raise ValueError(f"action chunk has shape {chunk.shape}")
                    if mode == "exact" and needs_initial and initial_tokens is None:
                        initial_tokens = np.asarray(
                            result["embodied_tokens"], dtype=np.float32
                        )[0]
                    queue.extend(chunk)
                    active_source = mode
                    queries[mode] += 1
                    total_latency[mode] += latency
                    record = {
                        "task_id": args.task_id,
                        "trial": trial,
                        "query_step": step,
                        "source": mode,
                        "inference_seed": (
                            exact_inference_seed(
                                args.seed,
                                args.task_suite,
                                target,
                                step,
                            )
                            if mode == "exact"
                            else None
                        ),
                        "latency_seconds": latency,
                    }
                    record.update(target.record_fields())
                    if mode == "local":
                        record.update(
                            {
                                "key_row": int(np.asarray(result["retrieval_row"])[0]),
                                "distance": float(np.asarray(result["retrieval_distance"])[0]),
                                "key_episode": int(np.asarray(result["retrieval_episode"])[0]),
                                "key_frame": int(np.asarray(result["retrieval_frame"])[0]),
                                "key_source_row": int(
                                    np.asarray(result["retrieval_source_row"])[0]
                                ),
                            }
                        )
                    retrievals.append(record)

                writer.append_data(_video_frame(primary, wrist, active_source))
                frames.append((primary.copy(), wrist.copy()))
                physical = np.asarray(queue.popleft(), dtype=np.float32)
                realized.append(physical.copy())
                steps[active_source] += 1
                environment_action = physical.copy()
                environment_action[6] = 1.0 - 2.0 * (physical[6] > 0.5)
                observation, _, done, _ = environment.step(environment_action.tolist())
                if done:
                    success = True
                    break
        finally:
            writer.close()
            environment.close()
        total_steps = steps["exact"] + steps["local"]
        episode = {
            "task_id": args.task_id,
            "instruction": target.instruction,
            "trial": trial,
            "initial_state_index": target.initial_state_index,
            "success": success,
            "steps": total_steps,
            "exact_queries": queries["exact"],
            "local_queries": queries["local"],
            "local_decision_rate": queries["local"]
            / max(sum(queries.values()), 1),
            "exact_steps": steps["exact"],
            "local_steps": steps["local"],
            "local_step_rate": steps["local"] / max(total_steps, 1),
            "video": str(video_path.relative_to(output)),
            "retrieval_records": len(retrievals) - retrieval_start,
        }
        episode.update(target.record_fields())
        episodes.append(episode)
        logging.info("episode=%s", episodes[-1])

    usage = {
        "exact_queries": sum(x["exact_queries"] for x in episodes),
        "local_queries": sum(x["local_queries"] for x in episodes),
        "exact_steps": sum(x["exact_steps"] for x in episodes),
        "local_steps": sum(x["local_steps"] for x in episodes),
    }
    usage.update(
        {
            "effective_local_decision_rate": usage["local_queries"]
            / max(usage["exact_queries"] + usage["local_queries"], 1),
            "effective_local_step_rate": usage["local_steps"]
            / max(usage["exact_steps"] + usage["local_steps"], 1),
            "mean_exact_latency_seconds": total_latency["exact"]
            / max(usage["exact_queries"], 1),
            "mean_local_latency_seconds": total_latency["local"]
            / max(usage["local_queries"], 1),
        }
    )
    successes = sum(x["success"] for x in episodes)
    summary = {
        "schema_version": 1,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "task_suite": args.task_suite,
        "task_id": args.task_id,
        "instruction": target_set.canonical_instruction,
        "seed": args.seed,
        "trials": len(episodes),
        "successes": successes,
        "success_rate": successes / len(episodes),
        "max_steps": max_steps,
        "num_steps_wait": args.num_steps_wait,
        "action_horizon": HORIZON,
        "schedule": {
            "name": "step_weighted_error_diffusion",
            "precharge": True,
            "requested_skip_rate": args.skip_rate,
        },
        "usage": usage,
        "server": {"host": args.host, "port": args.port, "metadata": metadata},
        "videos": "always_saved; blue border=full VLA-JEPA, orange border=TMT",
    }
    if target_set.libero_plus is not None:
        summary["libero_plus"] = target_set.libero_plus
    _write_jsonl(output / "episodes.jsonl", episodes)
    _write_jsonl(output / "retrievals.jsonl", retrievals)
    _atomic_json(output / "summary.json", summary)
    client.close()
    print(json.dumps(summary, indent=2), flush=True)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10094)
    parser.add_argument("--task-suite", default="libero_10")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="default: 50 for LIBERO, all selected variants for LIBERO-Plus",
    )
    parser.add_argument("--start-trial", type=int, default=0)
    parser.add_argument("--skip-rate", type=float, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument(
        "--expected-local-precision",
        choices=("reference", "asic_bf8_bf16"),
        default=None,
    )
    parser.add_argument(
        "--libero-plus-manifest",
        type=Path,
        default=None,
        help="task_classification.json; activates zero-shot LIBERO-Plus mode",
    )
    parser.add_argument(
        "--libero-plus-category",
        default=None,
        help="optional exact category name; default evaluates all seven",
    )
    parser.add_argument("--libero-plus-subset", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    return parser


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    evaluate(build_argparser().parse_args())
