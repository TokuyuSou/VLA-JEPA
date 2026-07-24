"""Fit train-only slot-preserving PCA and cache every compressed oracle key."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from examples.LIBERO.latent_compression import (
    METADATA_FILE,
    PCA_FILE,
    PURPOSE,
    SlotPCAKeyStore,
)
from examples.LIBERO.embodied_oracle import KEYS_FILE
from examples.LIBERO.latent_predictor.data import TransitionCorpus


def _training_rows(corpus: TransitionCorpus, seed: int) -> tuple[np.ndarray, dict[str, list[int]]]:
    _, episode_splits = corpus.split_starts(1, seed)
    episodes = np.asarray(episode_splits["train"], dtype=np.int64)
    rows = corpus.features.source_rows[
        np.isin(corpus.oracle.episode_index[corpus.features.source_rows], episodes)
    ].astype(np.int64)
    if not len(rows):
        raise ValueError("training split has no rows")
    return rows, episode_splits


def _slot_mean(corpus: TransitionCorpus, rows: np.ndarray, batch_size: int) -> np.ndarray:
    total = np.zeros(corpus.latent_shape, dtype=np.float64)
    for start in range(0, len(rows), batch_size):
        total += corpus.unit_tokens(rows[start : start + batch_size]).sum(axis=0, dtype=np.float64)
    return (total / len(rows)).astype(np.float32)


def _fit_components(
    corpus: TransitionCorpus,
    rows: np.ndarray,
    slot_mean: np.ndarray,
    output_dim: int,
    max_samples: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, float, int]:
    slots, source_dim = corpus.latent_shape
    total = len(rows) * slots
    sample_count = min(total, max_samples)
    if sample_count <= output_dim:
        raise ValueError("PCA needs more sampled slot vectors than output dimensions")
    rng = np.random.RandomState(seed)
    flat = np.sort(rng.choice(total, size=sample_count, replace=False))
    row_positions, slot_indices = np.divmod(flat, slots)
    unique_positions, inverse = np.unique(row_positions, return_inverse=True)
    sampled = corpus.unit_tokens(rows[unique_positions])[inverse, slot_indices]
    sampled -= slot_mean[slot_indices]
    matrix = torch.from_numpy(sampled).to(device=device, dtype=torch.float32)
    q = min(source_dim, sample_count, output_dim + 16)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    _, singular, right = torch.pca_lowrank(matrix, q=q, center=False, niter=4)
    components = right[:, :output_dim].contiguous().cpu().numpy().astype(np.float32)
    retained = float(singular[:output_dim].square().sum().cpu())
    total_energy = float(matrix.square().sum().cpu())
    return components, retained / max(total_energy, 1e-12), sample_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-dim", type=int, default=128)
    parser.add_argument("--max-fit-samples", type=int, default=32768)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.output_dim, args.max_fit_samples, args.batch_size) <= 0:
        raise ValueError("output-dim, max-fit-samples, and batch-size must be positive")

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"PCA output already exists: {output}")
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(f"temporary PCA output already exists: {temporary}")
    temporary.mkdir(parents=True)
    started = time.time()

    corpus = TransitionCorpus(args.oracle, args.features)
    slots, source_dim = corpus.latent_shape
    if args.output_dim > source_dim:
        raise ValueError("output-dim cannot exceed the source latent dimension")
    rows, episode_splits = _training_rows(corpus, args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    print(
        f"fitting slot PCA: train_rows={len(rows)} slots={slots} "
        f"{source_dim}->{args.output_dim} device={device}",
        flush=True,
    )
    slot_mean = _slot_mean(corpus, rows, args.batch_size)
    components, explained_ratio, fit_samples = _fit_components(
        corpus,
        rows,
        slot_mean,
        args.output_dim,
        args.max_fit_samples,
        args.seed,
        device,
    )
    np.savez(temporary / PCA_FILE, slot_mean=slot_mean, components=components)

    keys = np.lib.format.open_memmap(
        temporary / KEYS_FILE,
        mode="w+",
        dtype=np.float16,
        shape=(len(corpus.oracle.keys), slots, args.output_dim),
    )
    projector = SlotPCAKeyStore(
        root=temporary,
        metadata={"source_latent_shape": [slots, source_dim]},
        keys=keys,
        slot_mean=slot_mean,
        components=components,
    )
    scale = np.sqrt(slots)
    for start in range(0, len(keys), args.batch_size):
        source = corpus.unit_tokens(
            np.arange(start, min(start + args.batch_size, len(keys)), dtype=np.int64)
        )
        keys[start : start + len(source)] = (projector.transform(source) / scale).astype(
            np.float16
        )
    keys.flush()
    del keys

    metadata = {
        "schema_version": 1,
        "purpose": PURPOSE,
        "status": "complete",
        "source_oracle": str(corpus.oracle.root),
        "source_features": str(corpus.features.root),
        "instruction": corpus.oracle.metadata.get("instruction"),
        "anchors": len(corpus.oracle.keys),
        "source_latent_shape": [slots, source_dim],
        "latent_shape": [slots, args.output_dim],
        "key_dtype": "float16",
        "projection": "shared PCA basis applied independently per slot",
        "centering": "slot-specific mean fitted on training episodes only",
        "whitening": False,
        "normalization": "L2 per slot after projection; stored divided by sqrt(slot count)",
        "seed": args.seed,
        "train_rows": len(rows),
        "fit_slot_samples": fit_samples,
        "max_fit_samples": args.max_fit_samples,
        "estimated_explained_variance_ratio": explained_ratio,
        "split_episodes": episode_splits,
        "elapsed_seconds": time.time() - started,
    }
    (temporary / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    store = SlotPCAKeyStore.load(temporary)
    store.validate_source(corpus.oracle)
    store.validate_key_norms()
    temporary.replace(output)
    print(json.dumps(metadata, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
