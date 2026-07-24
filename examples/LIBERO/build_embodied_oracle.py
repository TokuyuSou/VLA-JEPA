"""Build a stride-1 exact embodied-token/action dictionary from LeRobot LIBERO demos."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy
from examples.LIBERO.embodied_oracle import (
    ANCHORS_FILE,
    KEYS_FILE,
    METADATA_FILE,
    tokenwise_cosine_keys,
    write_json,
)


DEFAULT_INSTRUCTION = (
    "pick up the black bowl between the plate and the ramekin and place it on the plate"
)


@dataclass(frozen=True)
class Episode:
    episode_index: int
    length: int
    actions: np.ndarray
    states: np.ndarray
    primary_video: Path
    wrist_video: Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_task_index(dataset: Path, instruction: str) -> int:
    matches = []
    with (dataset / "meta" / "tasks.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["task"] == instruction:
                matches.append(int(row["task_index"]))
    if len(matches) != 1:
        raise ValueError(
            f"instruction must match exactly one task in tasks.jsonl; found {matches}: {instruction!r}"
        )
    return matches[0]


def load_episodes(dataset: Path, task_index: int) -> list[Episode]:
    data_dir = dataset / "data" / "chunk-000"
    video_dir = dataset / "videos" / "chunk-000"
    episodes = []
    for parquet in sorted(data_dir.glob("episode_*.parquet")):
        table = pq.read_table(parquet, columns=["action", "observation.state", "task_index"])
        task = table["task_index"].to_numpy()
        if not len(task) or int(task.min()) != int(task.max()):
            raise ValueError(f"task_index is empty or non-constant: {parquet}")
        if int(task[0]) != task_index:
            continue
        actions = np.stack(table["action"].to_numpy(zero_copy_only=False)).astype(np.float32)
        states = np.stack(table["observation.state"].to_numpy(zero_copy_only=False)).astype(np.float32)
        if actions.shape != (len(actions), 7) or states.shape != (len(actions), 8):
            raise ValueError(f"unexpected action/state shape in {parquet}: {actions.shape}/{states.shape}")
        episode_index = int(parquet.stem.split("_")[-1])
        stem = f"episode_{episode_index:06d}.mp4"
        primary = video_dir / "observation.images.image" / stem
        wrist = video_dir / "observation.images.wrist_image" / stem
        if not primary.is_file() or not wrist.is_file():
            raise FileNotFoundError(f"missing video for episode {episode_index}: {primary} / {wrist}")
        episodes.append(
            Episode(
                episode_index=episode_index,
                length=len(actions),
                actions=actions,
                states=states,
                primary_video=primary,
                wrist_video=wrist,
            )
        )
    if not episodes:
        raise ValueError(f"no episodes found for task_index={task_index}")
    return episodes


def decode_rgb(path: Path, expected: int, image_size: int) -> list[np.ndarray]:
    # The lightweight cache-builder image has PyAV but intentionally does not
    # install the ffmpeg command-line tools. Both paths use FFmpeg's decoder and
    # request rgb24; keep the original subprocess path when it is available.
    if shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None:
        import av

        decoded_frames = []
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            for frame in container.decode(stream):
                decoded_frames.append(frame.to_ndarray(format="rgb24"))
                if len(decoded_frames) == expected:
                    break  # keep the first `expected` frames; some LeRobot wrist
                    # videos carry extra trailing frames beyond the last parquet
                    # timestamp (verified: frames 0..expected-1 align exactly).
        if len(decoded_frames) < expected:
            raise ValueError(f"video {path} decoded {len(decoded_frames)} frames, expected {expected}")
        frames = []
        for rgb in decoded_frames:
            if rgb.shape[:2] != (image_size, image_size):
                rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
            frames.append(np.ascontiguousarray(rgb, dtype=np.uint8))
        return frames

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(probe.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected one video stream in {path}, got {streams}")
    width, height = int(streams[0]["width"]), int(streams[0]["height"])
    declared_frames = int(streams[0].get("nb_frames", expected))
    if declared_frames != expected:
        raise ValueError(f"video {path} declares {declared_frames} frames, expected {expected}")

    decoded = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
    ).stdout
    frame_bytes = width * height * 3
    if len(decoded) != expected * frame_bytes:
        raise ValueError(
            f"video {path} decoded {len(decoded)} bytes, expected {expected * frame_bytes}"
        )
    array = np.frombuffer(decoded, dtype=np.uint8).reshape(expected, height, width, 3)
    frames = []
    for rgb in array:
        if rgb.shape[:2] != (image_size, image_size):
            rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
        frames.append(np.ascontiguousarray(rgb, dtype=np.uint8))
    return frames


def infer_tokens(
    client: WebsocketClientPolicy,
    samples: list[list[np.ndarray]],
    instruction: str,
) -> np.ndarray:
    response = client.infer(
        {
            "batch_images": samples,
            "instructions": [instruction] * len(samples),
            "output_mode": "embodied_tokens",
        }
    )
    if not response.get("ok", False):
        raise RuntimeError(f"policy inference failed: {response.get('error', response)}")
    data = response.get("data", {})
    if set(data) != {"embodied_action_tokens"}:
        raise ValueError(f"token-only server returned unexpected fields: {sorted(data)}")
    tokens = np.asarray(data["embodied_action_tokens"], dtype=np.float32)
    if tokens.ndim != 3 or tokens.shape[0] != len(samples) or tokens.shape[1] != 32:
        raise ValueError(f"unexpected embodied token shape: {tokens.shape}")
    return tokens


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--action-horizon", type=int, default=7)
    parser.add_argument("--anchor-stride", type=int, default=1)
    parser.add_argument("--checkpoint-config", type=Path)
    parser.add_argument("--max-anchors", type=int, default=0, help="0 keeps every valid anchor")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.batch_size <= 0 or args.action_horizon <= 0 or args.anchor_stride <= 0:
        raise ValueError("batch-size, action-horizon, and anchor-stride must be positive")
    dataset = args.dataset.resolve()
    if not (dataset / "meta" / "tasks.jsonl").is_file():
        raise FileNotFoundError(f"not a LeRobot dataset directory: {dataset}")

    task_index = resolve_task_index(dataset, args.instruction)
    episodes = load_episodes(dataset, task_index)
    rows = []
    for episode in episodes:
        for frame in range(0, episode.length - args.action_horizon + 1, args.anchor_stride):
            rows.append((episode, frame))
    if args.max_anchors:
        rows = rows[: args.max_anchors]
    if not rows:
        raise ValueError("no complete action chunks satisfy the requested horizon and stride")

    estimated_bytes = len(rows) * 32 * 2048 * np.dtype(np.float16).itemsize
    print(
        f"task_index={task_index} episodes={len(episodes)} frames={sum(e.length for e in episodes)} "
        f"anchors={len(rows)} raw_key_estimate={estimated_bytes / 2**20:.1f} MiB",
        flush=True,
    )

    output = args.output.resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"output exists; pass --overwrite to replace it: {output}")
        if output == Path("/") or output == Path.home():
            raise ValueError(f"refusing unsafe output path: {output}")
        existing_metadata = output / METADATA_FILE
        if not existing_metadata.is_file():
            raise ValueError(
                f"refusing to overwrite a directory not created by this tool: {output}"
            )
        existing = json.loads(existing_metadata.read_text(encoding="utf-8"))
        if existing.get("schema_version") != 1 or "key_definition" not in existing:
            raise ValueError(f"refusing to overwrite an unrecognized dictionary: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    metadata = {
        "schema_version": 1,
        "status": "building",
        "dataset": str(dataset),
        "instruction": args.instruction,
        "task_index": task_index,
        "episodes": len(episodes),
        "source_frames": int(sum(e.length for e in episodes)),
        "anchors": len(rows),
        "anchor_stride": args.anchor_stride,
        "action_horizon": args.action_horizon,
        "image_size": args.image_size,
        "server": {"host": args.host, "port": args.port},
        "key_definition": "per-slot L2 normalization, flatten, divide by sqrt(num_slots)",
        "key_dtype": "float16",
    }
    if args.checkpoint_config is not None:
        config = args.checkpoint_config.resolve()
        metadata["checkpoint_config"] = str(config)
        metadata["checkpoint_config_sha256"] = sha256(config)
    write_json(output / METADATA_FILE, metadata)

    actions = np.stack([episode.actions[frame : frame + args.action_horizon] for episode, frame in rows])
    states = np.stack([episode.states[frame] for episode, frame in rows])
    episode_index = np.asarray([episode.episode_index for episode, _ in rows], dtype=np.int32)
    frame_index = np.asarray([frame for _, frame in rows], dtype=np.int32)
    episode_length = np.asarray([episode.length for episode, _ in rows], dtype=np.int32)
    task_indices = np.full(len(rows), task_index, dtype=np.int16)
    np.savez(
        output / ANCHORS_FILE,
        actions=actions.astype(np.float32),
        states=states.astype(np.float32),
        episode_index=episode_index,
        frame_index=frame_index,
        episode_length=episode_length,
        task_index=task_indices,
    )

    client = WebsocketClientPolicy(args.host, args.port)
    key_store = None
    cursor = 0
    started = time.time()
    try:
        for episode_number, episode in enumerate(episodes, start=1):
            episode_rows = [(i, frame) for i, (candidate, frame) in enumerate(rows) if candidate is episode]
            if not episode_rows:
                continue
            primary = decode_rgb(episode.primary_video, episode.length, args.image_size)
            wrist = decode_rgb(episode.wrist_video, episode.length, args.image_size)
            for batch_start in range(0, len(episode_rows), args.batch_size):
                batch_rows = episode_rows[batch_start : batch_start + args.batch_size]
                samples = [[primary[frame], wrist[frame]] for _, frame in batch_rows]
                tokens = infer_tokens(client, samples, args.instruction)
                keys = tokenwise_cosine_keys(tokens)
                if key_store is None:
                    key_store = np.lib.format.open_memmap(
                        output / KEYS_FILE,
                        mode="w+",
                        dtype=np.float16,
                        shape=(len(rows), keys.shape[1], keys.shape[2]),
                    )
                    metadata["token_shape"] = [int(keys.shape[1]), int(keys.shape[2])]
                    metadata["key_bytes"] = int(key_store.nbytes)
                    write_json(output / METADATA_FILE, metadata)
                indices = [index for index, _ in batch_rows]
                key_store[indices] = keys
                cursor += len(indices)
            key_store.flush()
            print(
                f"episode {episode_number:02d}/{len(episodes)} id={episode.episode_index:03d} "
                f"anchors={cursor}/{len(rows)} elapsed={time.time() - started:.1f}s",
                flush=True,
            )
    finally:
        client.close()

    if key_store is None or cursor != len(rows):
        raise RuntimeError(f"incomplete extraction: wrote {cursor}/{len(rows)} anchors")
    key_store.flush()
    metadata["status"] = "complete"
    metadata["elapsed_seconds"] = time.time() - started
    write_json(output / METADATA_FILE, metadata)
    print(f"saved complete dictionary: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
