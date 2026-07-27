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
    BINARY_QUANTIZATION,
    CODES_FILE,
    FLOAT16_QUANTIZATION,
    METADATA_FILE,
    PCA_FILE,
    PURPOSE,
    QUANTIZATIONS,
    HadamardRotation,
    NuisanceCovariance,
    SlotPCAKeyStore,
    encode_binary_codes,
    flatten_unit_slots,
    load_key_store,
    whitened_components,
)
from examples.LIBERO.embodied_oracle import KEYS_FILE
from examples.LIBERO.latent_predictor.data import TransitionCorpus


def _rows_for_episodes(corpus: TransitionCorpus, episodes) -> np.ndarray:
    source_rows = corpus.features.source_rows
    wanted = np.asarray(sorted(int(value) for value in episodes), dtype=np.int64)
    missing = np.setdiff1d(wanted, np.unique(corpus.oracle.episode_index))
    if len(missing):
        raise ValueError(f"episodes {missing.tolist()} are not in the oracle")
    rows = source_rows[
        np.isin(corpus.oracle.episode_index[source_rows], wanted)
    ].astype(np.int64)
    if not len(rows):
        raise ValueError("the requested fitting episodes have no feature rows")
    return rows


def _training_rows(corpus: TransitionCorpus, seed: int) -> tuple[np.ndarray, dict[str, list[int]]]:
    _, episode_splits = corpus.split_starts(1, seed)
    return _rows_for_episodes(corpus, episode_splits["train"]), episode_splits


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


def _signal_scatter(
    corpus: TransitionCorpus,
    rows: np.ndarray,
    slot_mean: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Second moment of the centered training slot vectors, accumulated in float64.

    Runs on the fitting device: this is a ``dim x dim`` gram over every training
    slot vector, which costs minutes on a CPU and seconds on a GPU.
    """

    source_dim = corpus.latent_shape[1]
    total = torch.zeros((source_dim, source_dim), dtype=torch.float64, device=device)
    center = torch.from_numpy(slot_mean).to(device)
    count = 0
    for start in range(0, len(rows), batch_size):
        block = torch.from_numpy(
            corpus.unit_tokens(rows[start : start + batch_size])
        ).to(device) - center
        flat = block.reshape(-1, source_dim).double()
        total += flat.T @ flat
        count += len(flat)
    return (total / count).cpu().numpy()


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
    parser.add_argument(
        "--nuisance",
        type=Path,
        default=None,
        help="residual calibration directory; enables predictor-error whitening",
    )
    parser.add_argument(
        "--shrinkage",
        type=float,
        default=1.0,
        help="identity weight in the nuisance covariance; 1.0 reproduces plain PCA",
    )
    parser.add_argument(
        "--quantization",
        choices=QUANTIZATIONS,
        default=FLOAT16_QUANTIZATION,
        help="float16 stores the projected keys; rabitq_1bit stores one sign bit per dimension",
    )
    parser.add_argument("--rotation-rounds", type=int, default=2)
    parser.add_argument("--rotation-seed", type=int, default=7)
    args = parser.parse_args()
    if min(args.output_dim, args.max_fit_samples, args.batch_size) <= 0:
        raise ValueError("output-dim, max-fit-samples, and batch-size must be positive")
    if not 0.0 <= args.shrinkage <= 1.0:
        raise ValueError(f"shrinkage must be in [0, 1], got {args.shrinkage}")
    whitening = args.nuisance is not None
    if whitening and args.shrinkage >= 1.0:
        raise ValueError("--shrinkage must be below 1.0 for --nuisance to have any effect")
    if not whitening and args.shrinkage < 1.0:
        raise ValueError("--shrinkage below 1.0 requires --nuisance")
    if args.quantization == BINARY_QUANTIZATION and args.rotation_rounds <= 0:
        raise ValueError("--rotation-rounds must be positive")

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"PCA output already exists: {output}")
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(f"temporary PCA output already exists: {temporary}")
    started = time.time()

    corpus = TransitionCorpus(args.oracle, args.features)
    slots, source_dim = corpus.latent_shape
    if args.output_dim > source_dim:
        raise ValueError("output-dim cannot exceed the source latent dimension")
    flat_dim = slots * args.output_dim
    if args.quantization == BINARY_QUANTIZATION and flat_dim & (flat_dim - 1):
        raise ValueError(
            f"1-bit codes need a power-of-two flat width; slots {slots} x "
            f"output-dim {args.output_dim} = {flat_dim}"
        )
    rows, episode_splits = _training_rows(corpus, args.seed)
    fit_episodes = list(episode_splits["train"])
    fit_episode_source = "seed_split"
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    nuisance = None
    if whitening:
        nuisance = NuisanceCovariance.load(args.nuisance)
        if int(nuisance.metadata["source_latent_dim"]) != source_dim:
            raise ValueError("residual calibration and oracle have different latent dimensions")
        if nuisance.metadata.get("source_oracle") != str(corpus.oracle.root):
            raise ValueError(
                "residual calibration was measured on a different oracle: "
                f"{nuisance.metadata.get('source_oracle')} != {corpus.oracle.root}"
            )
        # The basis solves a generalized eigenproblem between the anchor scatter
        # and the residual scatter.  Estimating the two on different episodes
        # makes the ratio describe that population gap instead of the predictor,
        # which measurably destroys the gain, so the fitting rows are taken from
        # the calibration rather than from the seed split.
        fit_episodes = [int(value) for value in nuisance.metadata["train_episodes"]]
        fit_episode_source = "residual_calibration"
        rows = _rows_for_episodes(corpus, fit_episodes)

    print(
        f"fitting slot PCA: train_rows={len(rows)} slots={slots} "
        f"{source_dim}->{args.output_dim} device={device} "
        f"fit_episodes={len(fit_episodes)} ({fit_episode_source})",
        flush=True,
    )
    slot_mean = _slot_mean(corpus, rows, args.batch_size)
    if whitening:
        print(
            f"whitening by {nuisance.metadata['residual_slots']} residual slots "
            f"at shrinkage {args.shrinkage}",
            flush=True,
        )
        components, explained_ratio = whitened_components(
            _signal_scatter(corpus, rows, slot_mean, args.batch_size, device),
            nuisance.scatter,
            args.output_dim,
            args.shrinkage,
        )
        fit_samples = len(rows) * slots
    else:
        components, explained_ratio, fit_samples = _fit_components(
            corpus,
            rows,
            slot_mean,
            args.output_dim,
            args.max_fit_samples,
            args.seed,
            device,
        )
    temporary.mkdir(parents=True)
    np.savez(temporary / PCA_FILE, slot_mean=slot_mean, components=components)

    anchors = len(corpus.oracle.keys)
    binary = args.quantization == BINARY_QUANTIZATION
    projector = SlotPCAKeyStore(
        root=temporary,
        metadata={
            "source_latent_shape": [slots, source_dim],
            "latent_shape": [slots, args.output_dim],
        },
        keys=np.empty((0, slots, args.output_dim), dtype=np.float16),
        slot_mean=slot_mean,
        components=components,
    )
    rotation = None
    if binary:
        rotation = HadamardRotation.create(flat_dim, args.rotation_rounds, args.rotation_seed)
        packed = np.empty((anchors, flat_dim // 8), dtype=np.uint8)
        inverse_correction = np.empty(anchors, dtype=np.float16)
    else:
        keys = np.lib.format.open_memmap(
            temporary / KEYS_FILE,
            mode="w+",
            dtype=np.float16,
            shape=(anchors, slots, args.output_dim),
        )

    scale = np.sqrt(slots)
    for start in range(0, anchors, args.batch_size):
        source = corpus.unit_tokens(
            np.arange(start, min(start + args.batch_size, anchors), dtype=np.int64)
        )
        projected = projector.transform(source)
        if binary:
            block, factors = encode_binary_codes(flatten_unit_slots(projected), rotation)
            packed[start : start + len(block)] = block
            inverse_correction[start : start + len(block)] = factors
        else:
            keys[start : start + len(projected)] = (projected / scale).astype(np.float16)
    if binary:
        np.savez(
            temporary / CODES_FILE,
            packed=packed,
            inverse_correction=inverse_correction,
            rotation_signs=rotation.as_array(),
        )
    else:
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
        "projection": (
            "predictor-error-whitened basis applied independently per slot"
            if whitening
            else "shared PCA basis applied independently per slot"
        ),
        "centering": "slot-specific mean fitted on training episodes only",
        "whitening": False,
        "normalization": "L2 per slot after projection; stored divided by sqrt(slot count)",
        "seed": args.seed,
        "train_rows": len(rows),
        "fit_slot_samples": fit_samples,
        "max_fit_samples": args.max_fit_samples,
        "estimated_explained_variance_ratio": explained_ratio,
        "explained_variance_space": "nuisance_whitened" if whitening else "source",
        "split_episodes": episode_splits,
        "fit_episodes": sorted(fit_episodes),
        "fit_episode_source": fit_episode_source,
        "elapsed_seconds": time.time() - started,
    }
    metadata["quantization"] = args.quantization
    metadata["nuisance_whitening"] = (
        None
        if not whitening
        else {
            "source": str(nuisance.root),
            "shrinkage": args.shrinkage,
            "residual_slots": int(nuisance.metadata["residual_slots"]),
            "predictor_checkpoint": nuisance.metadata["predictor_checkpoint"],
        }
    )
    metadata["rotation"] = (
        None
        if not binary
        else {
            "kind": "randomized_hadamard",
            "rounds": args.rotation_rounds,
            "seed": args.rotation_seed,
            "dim": flat_dim,
        }
    )
    metadata["bytes_per_anchor"] = (
        flat_dim // 8 + 2 if binary else flat_dim * 2
    )
    (temporary / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    store = load_key_store(temporary)
    store.validate_source(corpus.oracle)
    store.validate_key_norms()
    if binary:
        store.validate_estimator(corpus.oracle)
    temporary.replace(output)
    print(json.dumps(metadata, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
