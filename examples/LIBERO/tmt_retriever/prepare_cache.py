"""Add Theia g4 effect tokens and H=7 TMT rows to existing oracle/g7 caches."""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from examples.LIBERO.embodied_oracle import OracleDictionary
from examples.LIBERO.latent_predictor.data import FeatureStore
from examples.LIBERO.latent_predictor.prepare_features import decode_selected
from examples.LIBERO.latent_predictor.utils import atomic_write_json, setup_logging
from examples.LIBERO.latent_predictor.vision import FrozenTheia, grid_tokens

from .data import G4_FILE, METADATA_FILE, PURPOSE, ROWS_FILE, build_row_arrays


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")

    oracle = OracleDictionary.load(args.oracle)
    features = FeatureStore.load(args.features)
    if not np.array_equal(
        np.sort(features.source_rows), np.unique(features.source_rows)
    ):
        raise ValueError("feature rows must be unique and sorted")
    selected = features.source_rows
    episodes = sorted(np.unique(oracle.episode_index[selected]).astype(int).tolist())

    output = args.output.resolve()
    partial = output.with_name(output.name + ".building")
    if partial.exists():
        raise FileExistsError(f"stale partial cache exists: {partial}")
    partial.mkdir(parents=True)
    logger = setup_logging(partial / "prepare.log", False)
    started = time.time()
    metadata = {
        "schema_version": 1,
        "purpose": PURPOSE,
        "status": "building",
        "oracle": str(Path(args.oracle).resolve()),
        "features": str(Path(args.features).resolve()),
        "dataset": oracle.metadata["dataset"],
        "instruction": oracle.metadata["instruction"],
        "horizon": 7,
        "stride": 1,
        "theia_model": FrozenTheia.MODEL_NAME,
    }
    atomic_write_json(partial / METADATA_FILE, metadata)

    device = torch.device(args.device)
    backbone = FrozenTheia(local_files_only=args.local_files_only).to(device).eval()
    store = np.lib.format.open_memmap(
        partial / G4_FILE,
        mode="w+",
        dtype=np.float16,
        shape=(len(features.source_rows), 32, 192),
    )
    dataset = Path(oracle.metadata["dataset"])
    videos = dataset / "videos" / "chunk-000"
    selected_set = set(int(x) for x in selected)
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for number, episode in enumerate(episodes, start=1):
            source_rows = np.asarray(
                [
                    int(row)
                    for row in features.source_rows
                    if int(row) in selected_set
                    and int(oracle.episode_index[row]) == episode
                ]
            )
            frames = oracle.frame_index[source_rows].astype(int).tolist()
            stem = f"episode_{episode:06d}.mp4"
            primary = decode_selected(videos / "observation.images.image" / stem, frames)
            wrist = decode_selected(videos / "observation.images.wrist_image" / stem, frames)
            positions = np.searchsorted(features.source_rows, source_rows)
            for start in range(0, len(source_rows), args.batch_size):
                stop = min(start + args.batch_size, len(source_rows))
                p = torch.from_numpy(primary[start:stop]).permute(0, 3, 1, 2).to(device)
                w = torch.from_numpy(wrist[start:stop]).permute(0, 3, 1, 2).to(device)
                autocast = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if use_amp
                    else contextlib.nullcontext()
                )
                with autocast:
                    tokens = grid_tokens(backbone, p, w, grid=4)
                store[positions[start:stop]] = tokens.float().cpu().numpy().astype(np.float16)
            store.flush()
            logger.info("episode %d/%d id=%d", number, len(episodes), episode)

    rows = build_row_arrays(oracle, features)
    np.savez(partial / ROWS_FILE, **rows)
    metadata.update(
        {
            "status": "complete",
            "feature_rows": int(len(features.source_rows)),
            "decision_rows": int(len(rows["source_rows"])),
            "episodes": len(episodes),
            "elapsed_seconds": time.time() - started,
        }
    )
    atomic_write_json(partial / METADATA_FILE, metadata)
    partial.replace(output)
    logger.info("complete: %s", output)
    print(json.dumps(metadata, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
