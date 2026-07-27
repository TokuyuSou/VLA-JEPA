"""Interface and invariant checks for the slot-key compression artifacts.

Runs on synthetic data so it needs no oracle, no features, and no GPU.  It
covers the three ways the artifacts can silently go wrong: the legacy float16
path changing behaviour, the whitened basis not reducing to plain PCA at
shrinkage 1.0, and the 1-bit codes disagreeing with the rotation that produced
them.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from examples.LIBERO.embodied_oracle import KEYS_FILE, tokenwise_cosine_keys
from examples.LIBERO.latent_compression import (
    BINARY_QUANTIZATION,
    CODES_FILE,
    FLOAT16_QUANTIZATION,
    METADATA_FILE,
    PCA_FILE,
    PURPOSE,
    BinarySlotKeyStore,
    HadamardRotation,
    SlotPCAKeyStore,
    encode_binary_codes,
    flatten_unit_slots,
    load_key_store,
    shrunk_inverse_root,
    walsh_hadamard,
    whitened_components,
)

SLOTS = 4
SOURCE_DIM = 32
OUTPUT_DIM = 8
ANCHORS = 96


def _explicit_hadamard(size: int) -> torch.Tensor:
    matrix = torch.ones(1, 1)
    while len(matrix) < size:
        matrix = torch.cat(
            (torch.cat((matrix, matrix), 1), torch.cat((matrix, -matrix), 1)), 0
        )
    return matrix


def _unit_slots(value: np.ndarray) -> np.ndarray:
    return value / np.linalg.norm(value, axis=-1, keepdims=True)


def _write_store(
    root: Path,
    tokens: np.ndarray,
    slot_mean: np.ndarray,
    components: np.ndarray,
    quantization: str,
    rotation: HadamardRotation | None = None,
) -> None:
    root.mkdir(parents=True)
    np.savez(root / PCA_FILE, slot_mean=slot_mean, components=components)
    projector = SlotPCAKeyStore(
        root=root,
        metadata={
            "source_latent_shape": [SLOTS, SOURCE_DIM],
            "latent_shape": [SLOTS, OUTPUT_DIM],
        },
        keys=np.empty((0, SLOTS, OUTPUT_DIM), dtype=np.float16),
        slot_mean=slot_mean,
        components=components,
    )
    projected = projector.transform(tokens)
    metadata = {
        "schema_version": 1,
        "purpose": PURPOSE,
        "status": "complete",
        "anchors": len(tokens),
        "source_latent_shape": [SLOTS, SOURCE_DIM],
        "latent_shape": [SLOTS, OUTPUT_DIM],
        "key_dtype": "float16",
        "projection": "verification fixture",
        "quantization": quantization,
    }
    if quantization == BINARY_QUANTIZATION:
        packed, inverse_correction = encode_binary_codes(
            flatten_unit_slots(projected), rotation
        )
        np.savez(
            root / CODES_FILE,
            packed=packed,
            inverse_correction=inverse_correction,
            rotation_signs=rotation.as_array(),
        )
        metadata["rotation"] = {
            "kind": "randomized_hadamard",
            "rounds": rotation.rounds,
            "seed": 7,
            "dim": rotation.dim,
        }
    else:
        np.save(root / KEYS_FILE, (projected / np.sqrt(SLOTS)).astype(np.float16))
    (root / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def _legacy_store_without_quantization(root: Path) -> None:
    """Strip the new field so the fixture matches artifacts built before it existed."""

    metadata = json.loads((root / METADATA_FILE).read_text(encoding="utf-8"))
    metadata.pop("quantization", None)
    (root / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    rng = np.random.RandomState(0)
    torch.manual_seed(0)
    checks: dict[str, bool] = {}

    # The transform is a real orthogonal transform, not just a butterfly that
    # happens to preserve norms.
    for size in (2, 8, 64, 256):
        sample = torch.randn(3, size)
        expected = sample @ _explicit_hadamard(size).T / np.sqrt(size)
        checks[f"walsh_hadamard_matches_explicit_{size}"] = bool(
            torch.allclose(walsh_hadamard(sample), expected, atol=1e-5)
        )
    rotation = HadamardRotation.create(64, rounds=2, seed=7)
    sample = torch.randn(5, 64)
    checks["rotation_preserves_norm"] = bool(
        torch.allclose(rotation.apply(sample).norm(dim=1), sample.norm(dim=1), atol=1e-5)
    )
    checks["rotation_preserves_inner_products"] = bool(
        torch.allclose(
            rotation.apply(sample) @ rotation.apply(sample).T, sample @ sample.T, atol=1e-4
        )
    )
    checks["rotation_survives_serialization"] = bool(
        torch.equal(HadamardRotation.from_array(rotation.as_array()).signs, rotation.signs)
    )
    checks["rotation_is_not_identity"] = not bool(
        torch.allclose(rotation.apply(sample), sample, atol=1e-3)
    )

    # Shrinkage 1.0 must leave the space untouched, so the whitened basis has to
    # reproduce ordinary PCA exactly.  This is what lets the flag default to 1.0.
    tokens = _unit_slots(rng.randn(ANCHORS, SLOTS, SOURCE_DIM).astype(np.float32))
    slot_mean = tokens.mean(axis=0)
    centered = (tokens - slot_mean).reshape(-1, SOURCE_DIM).astype(np.float64)
    signal = centered.T @ centered / len(centered)
    nuisance = rng.randn(SOURCE_DIM, SOURCE_DIM)
    nuisance = nuisance.T @ nuisance / SOURCE_DIM + np.eye(SOURCE_DIM)

    identity_root = shrunk_inverse_root(nuisance, 1.0).numpy()
    scaled_identity = identity_root / identity_root[0, 0]
    checks["shrinkage_one_is_a_scaled_identity"] = bool(
        np.allclose(scaled_identity, np.eye(SOURCE_DIM), atol=1e-8)
    )

    plain, _, _ = np.linalg.svd(signal)
    unwhitened, _ = whitened_components(signal, nuisance, OUTPUT_DIM, 1.0)
    aligned = np.abs(
        np.einsum("dk,dk->k", unwhitened / np.linalg.norm(unwhitened, axis=0), plain[:, :OUTPUT_DIM])
    )
    checks["shrinkage_one_reproduces_pca_directions"] = bool(np.allclose(aligned, 1.0, atol=1e-5))

    whitened, ratio = whitened_components(signal, nuisance, OUTPUT_DIM, 0.7)
    checks["whitened_basis_has_expected_shape"] = whitened.shape == (SOURCE_DIM, OUTPUT_DIM)
    checks["whitened_ratio_in_unit_interval"] = bool(0.0 < ratio <= 1.0)
    checks["whitened_basis_differs_from_pca"] = not bool(
        np.allclose(
            np.abs(np.einsum("dk,dk->k", whitened / np.linalg.norm(whitened, axis=0),
                             plain[:, :OUTPUT_DIM])),
            1.0,
            atol=1e-3,
        )
    )
    checks["whitening_rejects_out_of_range_shrinkage"] = False
    try:
        shrunk_inverse_root(nuisance, 1.5)
    except ValueError:
        checks["whitening_rejects_out_of_range_shrinkage"] = True

    components = plain[:, :OUTPUT_DIM].astype(np.float32).copy()
    device = torch.device("cpu")

    with tempfile.TemporaryDirectory() as workspace:
        workspace = Path(workspace)
        float_root = workspace / "float16"
        binary_root = workspace / "binary"
        rotation = HadamardRotation.create(SLOTS * OUTPUT_DIM, rounds=2, seed=7)
        _write_store(float_root, tokens, slot_mean, components, FLOAT16_QUANTIZATION)
        _write_store(binary_root, tokens, slot_mean, components, BINARY_QUANTIZATION, rotation)

        float_store = load_key_store(float_root)
        binary_store = load_key_store(binary_root)
        checks["float16_dispatch"] = isinstance(float_store, SlotPCAKeyStore)
        checks["binary_dispatch"] = isinstance(binary_store, BinarySlotKeyStore)

        # An artifact written before `quantization` existed must still load as float16.
        _legacy_store_without_quantization(float_root)
        legacy_store = load_key_store(float_root)
        checks["legacy_metadata_loads_as_float16"] = isinstance(legacy_store, SlotPCAKeyStore)
        checks["legacy_keys_are_untouched"] = bool(
            np.array_equal(np.asarray(legacy_store.keys), np.asarray(float_store.keys))
        )

        # The old strict loader must refuse a binary artifact instead of guessing,
        # because the TMT latent-aux target needs real float16 keys.
        checks["strict_loader_rejects_binary"] = False
        try:
            SlotPCAKeyStore.load(binary_root)
        except ValueError as error:
            checks["strict_loader_rejects_binary"] = "float16" in str(error)

        checks["stores_agree_on_projection"] = bool(
            np.allclose(float_store.transform(tokens), binary_store.transform(tokens), atol=1e-6)
        )
        checks["stores_agree_on_flat_dim"] = (
            float_store.flat_dim == binary_store.flat_dim == SLOTS * OUTPUT_DIM
        )

        # Scoring path: float16 keys must behave exactly as a plain matmul, and the
        # binary codes must estimate that same quantity without a systematic offset.
        queries = _unit_slots(rng.randn(24, SLOTS, SOURCE_DIM).astype(np.float32))
        flat_query = torch.from_numpy(
            tokenwise_cosine_keys(float_store.transform(queries))
            .astype(np.float32)
            .reshape(len(queries), -1)
        )
        float_database = float_store.build_database(device)
        binary_database = binary_store.build_database(device)
        exact = (
            flat_query
            @ torch.from_numpy(
                np.asarray(float_store.keys, dtype=np.float32).reshape(ANCHORS, -1)
            ).T
        )
        checks["float16_database_matches_stored_keys"] = bool(
            torch.allclose(flat_query @ float_database.T, exact, atol=1e-6)
        )
        checks["float16_query_encoding_is_identity"] = bool(
            torch.equal(float_store.encode_query(flat_query), flat_query)
        )

        estimate = (
            binary_store.encode_query(flat_query).to(binary_database.dtype) @ binary_database.T
        ).float()
        bias = float((estimate - exact).mean())
        spread = float((estimate - exact).std())
        checks["binary_estimate_is_unbiased"] = abs(bias) < 0.02
        checks["binary_estimate_tracks_exact"] = spread < 0.15
        checks["binary_estimate_is_not_degenerate"] = float(estimate.std()) > 1e-3

        # The defining identity: a code has inner product one with its own key.
        own = (
            binary_store.encode_query(
                torch.from_numpy(flatten_unit_slots(binary_store.transform(tokens)))
            )
            * torch.from_numpy(binary_store.codes())
        ).sum(dim=1)
        checks["binary_self_estimate_is_one"] = bool(
            torch.allclose(own, torch.ones_like(own), atol=2e-2)
        )

        packed_bytes = binary_store.packed.nbytes + binary_store.inverse_correction.nbytes
        float_bytes = np.asarray(float_store.keys).nbytes
        checks["binary_artifact_is_smaller"] = packed_bytes * 8 < float_bytes

        binary_store.validate_key_norms()
        binary_store.validate_key_norms(batch_size=7)
        checks["binary_validation_passes"] = True

        corrupted = workspace / "corrupted"
        _write_store(corrupted, tokens, slot_mean, components, BINARY_QUANTIZATION, rotation)
        with np.load(corrupted / CODES_FILE, allow_pickle=False) as values:
            payload = {name: values[name] for name in values.files}
        payload["rotation_signs"] = HadamardRotation.create(
            SLOTS * OUTPUT_DIM, rounds=2, seed=11
        ).as_array()
        np.savez(corrupted / CODES_FILE, **payload)
        mismatched = load_key_store(corrupted)
        drift = float(
            (
                mismatched.encode_query(
                    torch.from_numpy(flatten_unit_slots(mismatched.transform(tokens)))
                )
                * torch.from_numpy(mismatched.codes())
            )
            .sum(dim=1)
            .sub(1.0)
            .abs()
            .max()
        )
        checks["rotation_mismatch_is_detectable"] = drift > 2e-2

    report = {name: bool(value) for name, value in checks.items()}
    print(json.dumps(report, indent=2), flush=True)
    failed = sorted(name for name, value in report.items() if not value)
    if failed:
        print(f"FAILED: {failed}", flush=True)
        return 1
    print(f"all {len(report)} checks passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
