"""Precompute frozen Theia tokens for rows in an exact embodied-token oracle."""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import time
from pathlib import Path

import av
import numpy as np
import torch

from examples.LIBERO.embodied_oracle import OracleDictionary
from examples.LIBERO.latent_predictor.data import (
    FEATURES_FILE,
    FEATURE_METADATA_FILE,
    ROWS_FILE,
)
from examples.LIBERO.latent_predictor.utils import atomic_write_json, parameter_report, setup_logging
from examples.LIBERO.latent_predictor.vision import FrozenTheia, grid_tokens


PURPOSE = "vla_jepa_latent_predictor_visual_features"


def decode_selected(path: Path, selected_frames: list[int]) -> np.ndarray:
    wanted = set(int(value) for value in selected_frames)
    decoded = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for index, frame in enumerate(container.decode(stream)):
            if index in wanted:
                decoded[index] = frame.to_ndarray(format="rgb24")
            if len(decoded) == len(wanted):
                break
    missing = wanted - decoded.keys()
    if missing:
        raise ValueError(f"video {path} is missing requested frames {sorted(missing)[:8]}")
    return np.stack([np.ascontiguousarray(decoded[index]) for index in selected_frames])


def recognized_feature_cache(path: Path) -> bool:
    metadata = path / FEATURE_METADATA_FILE
    if not metadata.is_file():
        return False
    try:
        value = json.loads(metadata.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return value.get("purpose") == PURPOSE and value.get("schema_version") == 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--theia-model", default=FrozenTheia.MODEL_NAME)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grid", type=int, default=7)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument(
        "--max-anchors-per-episode",
        type=int,
        default=0,
        help="Smoke-test limiter; 0 keeps every oracle row in each selected episode",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.grid <= 0:
        raise ValueError("batch-size and grid must be positive")

    oracle = OracleDictionary.load(args.oracle)
    oracle.validate_key_norms()
    episodes = sorted(int(value) for value in np.unique(oracle.episode_index))
    if args.max_episodes:
        episodes = episodes[: args.max_episodes]
    source_rows = []
    for episode in episodes:
        rows = np.flatnonzero(oracle.episode_index == episode)
        rows = rows[np.argsort(oracle.frame_index[rows])]
        if args.max_anchors_per_episode:
            rows = rows[: args.max_anchors_per_episode]
        source_rows.extend(int(row) for row in rows)
    source_rows = np.asarray(source_rows, dtype=np.int64)
    if not len(source_rows):
        raise ValueError("no oracle rows selected")

    output = args.output.resolve()
    partial = output.with_name(output.name + ".building")
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"output exists: {output}")
        if not recognized_feature_cache(output):
            raise ValueError(f"refusing to overwrite an unrecognized directory: {output}")
        shutil.rmtree(output)
    if partial.exists():
        raise FileExistsError(f"stale building directory exists; inspect it before removal: {partial}")
    partial.mkdir(parents=True)
    logger = setup_logging(partial / "prepare.log", args.verbose)
    logger.info(
        "selected %d anchors from %d episodes; feature estimate %.1f MiB",
        len(source_rows),
        len(episodes),
        len(source_rows) * 2 * args.grid * args.grid * 192 * 2 / 2**20,
    )

    metadata = {
        "schema_version": 1,
        "purpose": PURPOSE,
        "status": "building",
        "oracle": str(Path(args.oracle).resolve()),
        "dataset": oracle.metadata["dataset"],
        "task_index": int(oracle.metadata["task_index"]),
        "instruction": oracle.metadata["instruction"],
        "action_horizon": int(oracle.metadata["action_horizon"]),
        "latent_shape": list(oracle.keys.shape[1:]),
        "anchors": int(len(source_rows)),
        "episodes": int(len(episodes)),
        "episode_ids": episodes,
        "vision_tokens": int(2 * args.grid * args.grid),
        "vision_dim": 192,
        "dtype": "float16",
        "theia_model": args.theia_model,
        "grid": int(args.grid),
    }
    atomic_write_json(partial / FEATURE_METADATA_FILE, metadata)
    np.savez(partial / ROWS_FILE, source_rows=source_rows)

    device = torch.device(args.device)
    started = time.time()
    backbone = FrozenTheia(args.theia_model, local_files_only=args.local_files_only).to(device).eval()
    if backbone.feature_dim != metadata["vision_dim"]:
        raise ValueError(f"Theia feature dim is {backbone.feature_dim}, expected 192")
    metadata["theia_backbone"] = parameter_report(backbone.vit)
    store = np.lib.format.open_memmap(
        partial / FEATURES_FILE,
        mode="w+",
        dtype=np.float16,
        shape=(len(source_rows), metadata["vision_tokens"], metadata["vision_dim"]),
    )
    dataset = Path(oracle.metadata["dataset"])
    video_root = dataset / "videos" / "chunk-000"
    source_position = {int(row): position for position, row in enumerate(source_rows)}
    use_amp = device.type == "cuda"

    with torch.inference_mode():
        for episode_number, episode in enumerate(episodes, start=1):
            episode_rows = [int(row) for row in source_rows if int(oracle.episode_index[row]) == episode]
            frames = [int(oracle.frame_index[row]) for row in episode_rows]
            stem = f"episode_{episode:06d}.mp4"
            primary = decode_selected(video_root / "observation.images.image" / stem, frames)
            wrist = decode_selected(video_root / "observation.images.wrist_image" / stem, frames)
            for start in range(0, len(episode_rows), args.batch_size):
                stop = min(start + args.batch_size, len(episode_rows))
                primary_tensor = torch.from_numpy(primary[start:stop]).permute(0, 3, 1, 2).to(device)
                wrist_tensor = torch.from_numpy(wrist[start:stop]).permute(0, 3, 1, 2).to(device)
                autocast = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_amp
                    else contextlib.nullcontext()
                )
                with autocast:
                    tokens = grid_tokens(backbone, primary_tensor, wrist_tensor, grid=args.grid)
                positions = [source_position[row] for row in episode_rows[start:stop]]
                store[positions] = tokens.float().cpu().numpy().astype(np.float16)
            store.flush()
            logger.info(
                "episode %d/%d id=%d anchors=%d elapsed=%.1fs",
                episode_number,
                len(episodes),
                episode,
                len(episode_rows),
                time.time() - started,
            )

    if not np.isfinite(np.asarray(store)).all():
        raise ValueError("visual feature cache contains non-finite values")
    metadata.update(
        {
            "status": "complete",
            "elapsed_seconds": time.time() - started,
            "feature_bytes": int(store.nbytes),
            "device": str(device),
        }
    )
    del store
    atomic_write_json(partial / FEATURE_METADATA_FILE, metadata)
    partial.replace(output)
    logger.info("complete: %s", output)
    print(json.dumps(metadata, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
