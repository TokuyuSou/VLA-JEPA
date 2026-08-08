"""Closed-loop LIBERO evaluation with precharged exact/local skip scheduling."""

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
from examples.LIBERO.observation_centric_predictor.exact_backend import (
    validate_exact_backend_metadata,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
RESOLUTION = 256
ACTION_HORIZON = 7
SOURCE_COLORS = {"exact": np.array([40, 120, 255]), "local": np.array([255, 135, 35])}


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


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    denominator = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(denominator, 0.0):
        return np.zeros(3)
    return quat[:3] * 2.0 * math.acos(quat[3]) / denominator


def _state(obs: dict) -> np.ndarray:
    return np.concatenate(
        [
            obs["robot0_eef_pos"],
            _quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        ]
    ).astype(np.float32)


def _images(obs: dict) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
        np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
    )


def _video_frame(primary: np.ndarray, wrist: np.ndarray, source: str) -> np.ndarray:
    frame = np.concatenate([primary, wrist], axis=1).copy()
    color = SOURCE_COLORS[source]
    width = 5
    frame[:width] = color
    frame[-width:] = color
    frame[:, :width] = color
    frame[:, -width:] = color
    return frame


def _env(task, seed: int):
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl),
        camera_heights=RESOLUTION,
        camera_widths=RESOLUTION,
    )
    env.seed(seed)
    return env


def _max_steps(suite: str) -> int:
    return {
        "libero_spatial": 250,
        "libero_object": 280,
        "libero_goal": 300,
        "libero_10": 520,
        "libero_90": 400,
    }[suite]


def _server_data(client: WebsocketClientPolicy, payload: dict) -> dict:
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

    np.random.seed(args.seed)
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
    if metadata.get("policy_type") != "single_stage_skip_oracle":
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
    exact_backend = validate_exact_backend_metadata(metadata)
    if metadata.get("instruction") != target_set.canonical_instruction:
        raise ValueError(
            "canonical task/dictionary instruction mismatch: "
            f"{target_set.canonical_instruction!r} / "
            f"{metadata.get('instruction')!r}"
        )
    if int(metadata.get("action_horizon", -1)) != ACTION_HORIZON:
        raise ValueError("server action horizon is not 7")
    latent_shape = metadata.get("latent_shape")
    if (
        not isinstance(latent_shape, list)
        or len(latent_shape) != 2
        or int(latent_shape[0]) != 32
        or int(latent_shape[1]) <= 0
    ):
        raise ValueError(f"invalid server latent shape: {latent_shape!r}")
    expected_latent_shape = tuple(int(value) for value in latent_shape)

    max_steps = args.max_steps or _max_steps(args.task_suite)
    episodes: list[dict] = []
    retrievals: list[dict] = []
    total_exact_seconds = 0.0
    total_local_seconds = 0.0
    logging.info("server metadata=%s", metadata)

    for target in target_set.targets:
        trial = target.trial
        task = target.task
        env = _env(task, args.seed)
        env.reset()
        obs = env.set_init_state(target.initial_state)
        for _ in range(args.num_steps_wait):
            obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

        schedule = PrechargedStepWeightedSkipPolicy(
            args.skip_rate,
            cloud_horizon=ACTION_HORIZON,
            local_horizon=ACTION_HORIZON,
            precharge=True,
        )
        action_queue: collections.deque[np.ndarray] = collections.deque()
        active_source = "exact"
        previous_tokens = None
        previous_state = None
        previous_chunk = None
        exact_queries = local_queries = exact_steps = local_steps = 0
        episode_retrieval_start = len(retrievals)
        success = False
        video_path = (
            output / "videos" / f"{target.video_stem}.mp4"
            if args.save_videos
            else None
        )
        writer = (
            imageio.get_writer(
                video_path,
                fps=10,
                codec="libx264",
                quality=8,
                macro_block_size=None,
                ffmpeg_log_level="error",
            )
            if video_path is not None
            else None
        )

        try:
            for step in range(max_steps):
                primary, wrist = _images(obs)
                state = _state(obs)
                if not action_queue:
                    can_skip = (
                        previous_tokens is not None
                        and previous_state is not None
                        and previous_chunk is not None
                    )
                    use_local = schedule.decide() if can_skip else False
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
                        payload.update(
                            {
                                "previous_tokens": previous_tokens[None],
                                "executed_actions": previous_chunk[None],
                                "state_before": previous_state[None],
                                "state_after": state[None],
                            }
                        )
                    else:
                        payload["batch_images"] = [[
                            cv.resize(primary, (224, 224), interpolation=cv.INTER_AREA),
                            cv.resize(wrist, (224, 224), interpolation=cv.INTER_AREA),
                        ]]
                        payload.update(
                            {
                                # Required by the default full VLA-JEPA action head;
                                # harmless for the legacy embodied-token early return.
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

                    started = time.perf_counter()
                    result = _server_data(client, payload)
                    latency = time.perf_counter() - started
                    if result.get("inference_mode") != mode:
                        raise RuntimeError("server returned a different inference mode")
                    action_field = (
                        "actions" if "actions" in result else "retrieved_actions"
                    )
                    chunk = np.asarray(result[action_field], dtype=np.float32)[0]
                    tokens = np.asarray(result["embodied_action_tokens"], dtype=np.float32)[0]
                    if (
                        chunk.shape != (ACTION_HORIZON, 7)
                        or tokens.shape != expected_latent_shape
                    ):
                        raise ValueError(f"unexpected server output: actions={chunk.shape}, tokens={tokens.shape}")

                    action_queue.extend(chunk)
                    active_source = mode
                    previous_tokens = tokens.copy()
                    previous_state = state.copy()
                    previous_chunk = chunk.copy()
                    if mode == "exact":
                        exact_queries += 1
                        total_exact_seconds += latency
                    else:
                        local_queries += 1
                        total_local_seconds += latency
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
                        "exact_backend": exact_backend if mode == "exact" else None,
                        "latency_seconds": latency,
                        "key_row": None,
                        "similarity": None,
                        "key_episode": None,
                        "key_frame": None,
                        "update_norm": (
                            float(np.asarray(result["update_norm"])[0])
                            if mode == "local"
                            else None
                        ),
                    }
                    record.update(target.record_fields())
                    if "retrieval_row" in result:
                        record.update(
                            {
                                "key_row": int(np.asarray(result["retrieval_row"])[0]),
                                "similarity": float(
                                    np.asarray(result["retrieval_similarity"])[0]
                                ),
                                "key_episode": int(
                                    np.asarray(result["retrieval_episode"])[0]
                                ),
                                "key_frame": int(
                                    np.asarray(result["retrieval_frame"])[0]
                                ),
                            }
                        )
                    retrievals.append(record)

                if writer is not None:
                    writer.append_data(_video_frame(primary, wrist, active_source))
                physical_action = np.asarray(action_queue.popleft(), dtype=np.float32)
                env_action = physical_action.copy()
                env_action[6] = 1.0 - 2.0 * (physical_action[6] > 0.5)
                obs, _, done, _ = env.step(env_action.tolist())
                if active_source == "local":
                    local_steps += 1
                else:
                    exact_steps += 1
                if done:
                    success = True
                    break
        finally:
            if writer is not None:
                writer.close()
            env.close()

        executed_steps = exact_steps + local_steps
        episode = {
            "task_id": args.task_id,
            "instruction": target.instruction,
            "trial": trial,
            "initial_state_index": target.initial_state_index,
            "success": success,
            "steps": executed_steps,
            "exact_queries": exact_queries,
            "local_queries": local_queries,
            "local_decision_rate": local_queries / max(exact_queries + local_queries, 1),
            "exact_steps": exact_steps,
            "local_steps": local_steps,
            "local_step_rate": local_steps / max(executed_steps, 1),
            "video": (
                None if video_path is None else str(video_path.relative_to(output))
            ),
            "retrieval_records": len(retrievals) - episode_retrieval_start,
        }
        episode.update(target.record_fields())
        episodes.append(episode)
        logging.info("episode=%s", episode)

    successes = sum(item["success"] for item in episodes)
    exact_queries = sum(item["exact_queries"] for item in episodes)
    local_queries = sum(item["local_queries"] for item in episodes)
    exact_steps = sum(item["exact_steps"] for item in episodes)
    local_steps = sum(item["local_steps"] for item in episodes)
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
        "action_horizon": ACTION_HORIZON,
        "schedule": {
            "name": "step_weighted_error_diffusion",
            "precharge": True,
            "requested_skip_rate": float(args.skip_rate),
            "note": "the mandatory first exact block is charged to the skip budget",
        },
        "usage": {
            "exact_queries": exact_queries,
            "local_queries": local_queries,
            "effective_local_decision_rate": local_queries / max(exact_queries + local_queries, 1),
            "exact_steps": exact_steps,
            "local_steps": local_steps,
            "effective_local_step_rate": local_steps / max(exact_steps + local_steps, 1),
            "mean_exact_latency_seconds": total_exact_seconds / max(exact_queries, 1),
            "mean_local_latency_seconds": total_local_seconds / max(local_queries, 1),
        },
        "server": {"host": args.host, "port": args.port, "metadata": metadata},
        "videos": (
            "always_saved; blue border=exact, orange border=local"
            if args.save_videos
            else "disabled"
        ),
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
    parser.add_argument(
        "--save-videos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="save annotated MP4 files (default); --no-save-videos disables encoding",
    )
    parser.add_argument("--max-steps", type=int, default=0, help="0 uses the official suite limit")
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
