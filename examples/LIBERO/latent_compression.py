"""Fixed, slot-preserving PCA artifacts shared by LIBERO latent policies."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from examples.LIBERO.embodied_oracle import KEYS_FILE, OracleDictionary


PCA_FILE = "pca.npz"
CODES_FILE = "codes.npz"
METADATA_FILE = "metadata.json"
PURPOSE = "vla_jepa_slot_preserving_pca_keys"

FLOAT16_QUANTIZATION = "float16"
BINARY_QUANTIZATION = "rabitq_1bit"
QUANTIZATIONS = (FLOAT16_QUANTIZATION, BINARY_QUANTIZATION)


def _unit_slots(tokens: np.ndarray) -> np.ndarray:
    value = np.asarray(tokens, dtype=np.float32)
    if value.ndim != 3:
        raise ValueError(f"tokens must be [batch, slots, dim], got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("tokens contain non-finite values")
    norm = np.linalg.norm(value, axis=-1, keepdims=True)
    if np.any(norm <= 1e-12):
        raise ValueError("tokens contain a zero-norm slot")
    return value / norm


def flatten_unit_slots(slots: np.ndarray | torch.Tensor):
    """Flatten unit slots into the unit-norm vector whose dot is mean slot cosine."""

    if isinstance(slots, torch.Tensor):
        unit = slots / slots.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return (unit / np.sqrt(slots.shape[1])).reshape(len(slots), -1)
    unit = _unit_slots(slots)
    return (unit / np.sqrt(unit.shape[1])).reshape(len(unit), -1)


def walsh_hadamard(value: torch.Tensor) -> torch.Tensor:
    """Normalized fast Walsh-Hadamard transform over the last axis."""

    dim = value.shape[-1]
    if dim <= 0 or dim & (dim - 1):
        raise ValueError(f"Walsh-Hadamard length must be a power of two, got {dim}")
    result = value
    step = 1
    while step < dim:
        block = result.reshape(*value.shape[:-1], dim // (2 * step), 2, step)
        result = torch.stack(
            (block[..., 0, :] + block[..., 1, :], block[..., 0, :] - block[..., 1, :]),
            dim=-2,
        ).reshape(*value.shape[:-1], dim)
        step *= 2
    return result / np.sqrt(dim)


@dataclass(frozen=True)
class HadamardRotation:
    """Orthogonal mixing stored as sign vectors instead of a dense matrix.

    A dense rotation for the flattened key would be ``dim * dim`` floats, far
    larger than the codes it exists to serve.  Alternating sign flips with a
    Walsh-Hadamard transform is orthogonal, costs ``O(dim log dim)``, and needs
    only ``rounds * dim`` bytes on disk.
    """

    signs: torch.Tensor

    @classmethod
    def create(cls, dim: int, rounds: int, seed: int) -> "HadamardRotation":
        if rounds <= 0:
            raise ValueError(f"rotation rounds must be positive, got {rounds}")
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        draw = torch.rand(rounds, dim, generator=generator)
        return cls(torch.where(draw < 0.5, -1.0, 1.0))

    @classmethod
    def from_array(cls, signs: np.ndarray) -> "HadamardRotation":
        value = np.asarray(signs)
        if value.ndim != 2 or not np.isin(value, (-1, 1)).all():
            raise ValueError("rotation signs must be a 2-D array of -1 and 1")
        return cls(torch.from_numpy(value.astype(np.float32)))

    @property
    def dim(self) -> int:
        return int(self.signs.shape[1])

    @property
    def rounds(self) -> int:
        return int(self.signs.shape[0])

    def to(self, device: torch.device) -> "HadamardRotation":
        return HadamardRotation(self.signs.to(device))

    def apply(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[-1] != self.dim:
            raise ValueError(f"rotation expects width {self.dim}, got {value.shape[-1]}")
        result = value.to(self.signs.dtype)
        for sign in self.signs:
            result = walsh_hadamard(result * sign)
        return result

    def as_array(self) -> np.ndarray:
        return self.signs.cpu().numpy().astype(np.int8)


def _read_metadata(root: Path) -> dict:
    metadata = json.loads((root / METADATA_FILE).read_text(encoding="utf-8"))
    if metadata.get("purpose") != PURPOSE or metadata.get("status") != "complete":
        raise ValueError(f"unrecognized or incomplete PCA key store: {root}")
    quantization = metadata.get("quantization", FLOAT16_QUANTIZATION)
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"unrecognized key quantization {quantization!r} in {root}")
    return metadata


def _read_projection(root: Path, metadata: dict) -> tuple[np.ndarray, np.ndarray]:
    with np.load(root / PCA_FILE, allow_pickle=False) as values:
        slot_mean = values["slot_mean"].astype(np.float32, copy=True)
        components = values["components"].astype(np.float32, copy=True)
    source_shape = tuple(int(value) for value in metadata["source_latent_shape"])
    output_shape = tuple(int(value) for value in metadata["latent_shape"])
    if slot_mean.shape != source_shape:
        raise ValueError(f"slot_mean is {slot_mean.shape}, expected {source_shape}")
    if components.shape != (source_shape[1], output_shape[1]):
        raise ValueError(
            f"components are {components.shape}, expected "
            f"{(source_shape[1], output_shape[1])}"
        )
    if output_shape[0] != source_shape[0]:
        raise ValueError("PCA key store changed the number of latent slots")
    return slot_mean, components


class _SlotProjection:
    """Projection behaviour shared by every key quantization."""

    metadata: dict
    slot_mean: np.ndarray
    components: np.ndarray

    @property
    def latent_shape(self) -> tuple[int, int]:
        return tuple(int(value) for value in self.metadata["latent_shape"])

    @property
    def flat_dim(self) -> int:
        slots, dim = self.latent_shape
        return slots * dim

    @property
    def quantization(self) -> str:
        return str(self.metadata.get("quantization", FLOAT16_QUANTIZATION))

    def transform(self, tokens: np.ndarray) -> np.ndarray:
        """Project full VLA tokens and return unit-normalized compressed slots."""

        value = _unit_slots(tokens)
        expected = tuple(int(item) for item in self.metadata["source_latent_shape"])
        if tuple(value.shape[1:]) != expected:
            raise ValueError(f"source tokens are {value.shape[1:]}, expected {expected}")
        projected = np.einsum(
            "bsd,dk->bsk", value - self.slot_mean[None], self.components, optimize=True
        )
        return _unit_slots(projected)

    def validate_source(self, dictionary: OracleDictionary) -> None:
        expected_shape = tuple(int(value) for value in self.metadata["source_latent_shape"])
        if len(dictionary.keys) != int(self.metadata["anchors"]):
            raise ValueError("PCA key store and dictionary have different anchor counts")
        if tuple(dictionary.keys.shape[1:]) != expected_shape:
            raise ValueError("PCA key store and dictionary have different source latent shapes")
        expected_instruction = self.metadata.get("instruction")
        if expected_instruction and dictionary.metadata.get("instruction") != expected_instruction:
            raise ValueError("PCA key store and dictionary have different instructions")


@dataclass(frozen=True)
class SlotPCAKeyStore(_SlotProjection):
    """Disk-backed compressed keys and their fixed slotwise projection."""

    root: Path
    metadata: dict
    keys: np.ndarray
    slot_mean: np.ndarray
    components: np.ndarray

    @classmethod
    def load(cls, root: str | Path) -> "SlotPCAKeyStore":
        root = Path(root).resolve()
        metadata = _read_metadata(root)
        quantization = metadata.get("quantization", FLOAT16_QUANTIZATION)
        if quantization != FLOAT16_QUANTIZATION:
            raise ValueError(
                f"{root} stores {quantization} keys, which have no float16 key matrix; "
                "load it with load_key_store() or rebuild the artifact with "
                f"--quantization {FLOAT16_QUANTIZATION}"
            )
        keys = np.load(root / KEYS_FILE, mmap_mode="r", allow_pickle=False)
        slot_mean, components = _read_projection(root, metadata)
        expected = (int(metadata["anchors"]), *(int(v) for v in metadata["latent_shape"]))
        if keys.shape != expected or keys.dtype != np.float16:
            raise ValueError(
                f"compressed keys are {keys.shape}/{keys.dtype}, expected {expected}/float16"
            )
        return cls(root, metadata, keys, slot_mean, components)

    def build_database(self, device: torch.device, batch_size: int = 1024) -> torch.Tensor:
        """Materialize the float32 key matrix the retrieval index scores against."""

        return load_key_database(self, device, batch_size)

    def encode_query(self, query: torch.Tensor) -> torch.Tensor:
        """Flattened queries are already in the scoring space for float16 keys."""

        return query

    def unit_tokens(self, rows: np.ndarray | list[int]) -> np.ndarray:
        return (
            self.keys[np.asarray(rows)].astype(np.float32, copy=True)
            * np.sqrt(self.keys.shape[1])
        )

    def validate_key_norms(self, batch_size: int = 512, tolerance: float = 3e-3) -> None:
        for start in range(0, len(self.keys), batch_size):
            value = self.keys[start : start + batch_size].astype(np.float32)
            norm = np.linalg.norm(value.reshape(len(value), -1), axis=1)
            if not np.isfinite(norm).all() or np.max(np.abs(norm - 1.0)) > tolerance:
                raise ValueError(
                    f"invalid compressed key norms at rows {start}:{start + len(value)}; "
                    f"range={norm.min():.6f}..{norm.max():.6f}"
                )


NUISANCE_FILE = "nuisance.npz"
NUISANCE_PURPOSE = "vla_jepa_predictor_residual_covariance"


@dataclass(frozen=True)
class NuisanceCovariance:
    """Second moment of the transition predictor's own slot-space residuals."""

    root: Path
    metadata: dict
    scatter: np.ndarray

    @classmethod
    def load(cls, root: str | Path) -> "NuisanceCovariance":
        root = Path(root).resolve()
        metadata = json.loads((root / METADATA_FILE).read_text(encoding="utf-8"))
        if metadata.get("purpose") != NUISANCE_PURPOSE or metadata.get("status") != "complete":
            raise ValueError(f"unrecognized or incomplete residual calibration: {root}")
        with np.load(root / NUISANCE_FILE, allow_pickle=False) as values:
            scatter = values["scatter"].astype(np.float64, copy=True)
        dim = int(metadata["source_latent_dim"])
        if scatter.shape != (dim, dim):
            raise ValueError(f"scatter is {scatter.shape}, expected {(dim, dim)}")
        if not np.isfinite(scatter).all():
            raise ValueError("scatter contains non-finite values")
        if int(metadata["residual_slots"]) <= 0:
            raise ValueError("calibration recorded no residual slots")
        return cls(root, metadata, scatter)


def shrunk_inverse_root(scatter: np.ndarray, shrinkage: float) -> torch.Tensor:
    """Inverse square root of a covariance blended toward a scaled identity.

    ``shrinkage`` is the weight on the identity: 1.0 leaves the space untouched
    and reproduces ordinary PCA, 0.0 whitens by the raw estimate.  Anything in
    between trades the bias of ignoring the nuisance against the variance of a
    covariance estimated from finitely many residuals.
    """

    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError(f"shrinkage must be in [0, 1], got {shrinkage}")
    matrix = torch.as_tensor(np.asarray(scatter, dtype=np.float64))
    scale = torch.diagonal(matrix).mean()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("nuisance scatter has a non-positive trace")
    identity = torch.eye(matrix.shape[0], dtype=matrix.dtype)
    blended = (1.0 - shrinkage) * matrix + shrinkage * scale * identity
    values, vectors = torch.linalg.eigh(blended)
    if float(values.min()) <= 0:
        raise ValueError("blended nuisance covariance is not positive definite")
    return vectors @ torch.diag(values.pow(-0.5)) @ vectors.T


def whitened_components(
    signal_scatter: np.ndarray,
    nuisance_scatter: np.ndarray,
    output_dim: int,
    shrinkage: float,
) -> tuple[np.ndarray, float]:
    """Directions maximizing anchor spread per unit predictor error.

    Ordinary PCA ranks directions by anchor variance alone, which keeps
    directions the predictor is also badly wrong about.  Whitening by the
    residual covariance first turns the ranking into a signal-to-noise ranking;
    the returned basis is the closed-form solution, with no training involved.
    """

    root = shrunk_inverse_root(nuisance_scatter, shrinkage)
    signal = torch.as_tensor(np.asarray(signal_scatter, dtype=np.float64))
    if signal.shape != root.shape:
        raise ValueError(f"signal scatter is {tuple(signal.shape)}, expected {tuple(root.shape)}")
    values, vectors = torch.linalg.eigh(root @ signal @ root)
    if output_dim <= 0 or output_dim > len(values):
        raise ValueError(f"output_dim must be in [1, {len(values)}], got {output_dim}")
    top = vectors[:, -output_dim:].flip(-1)
    retained = float(values[-output_dim:].clamp_min(0).sum())
    total = float(values.clamp_min(0).sum())
    components = (root @ top).to(torch.float32).contiguous().numpy()
    return components, retained / max(total, 1e-12)


def encode_binary_codes(
    flat_keys: np.ndarray, rotation: HadamardRotation
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize unit-norm flattened keys to one sign bit per dimension.

    Follows RaBitQ: rotate so no coordinate dominates, keep the sign bits, and
    store the per-anchor factor that makes the query-side inner product an
    unbiased estimate of the uncompressed one.
    """

    value = torch.as_tensor(np.asarray(flat_keys, dtype=np.float32))
    if value.ndim != 2 or value.shape[1] != rotation.dim:
        raise ValueError(f"flat keys must be [anchors, {rotation.dim}], got {value.shape}")
    rotated = rotation.apply(value / value.norm(dim=1, keepdim=True).clamp_min(1e-12))
    bits = rotated >= 0
    signs = torch.where(bits, 1.0, -1.0) / np.sqrt(rotation.dim)
    correction = (signs * rotated).sum(dim=1)
    if not torch.isfinite(correction).all() or float(correction.min()) <= 1e-6:
        raise ValueError("binary code correction factor is non-positive or non-finite")
    packed = np.packbits(bits.numpy(), axis=-1)
    return packed, (1.0 / correction).numpy().astype(np.float16)


@dataclass(frozen=True)
class BinarySlotKeyStore(_SlotProjection):
    """One sign bit per projected dimension, scored against float queries.

    The stored bits are never expanded on disk: an anchor costs
    ``slots * dim / 8`` bytes plus one float16 factor, against ``slots * dim * 2``
    bytes for the float16 store of the same width.
    """

    root: Path
    metadata: dict
    packed: np.ndarray
    inverse_correction: np.ndarray
    rotation: HadamardRotation
    slot_mean: np.ndarray
    components: np.ndarray

    @classmethod
    def load(cls, root: str | Path) -> "BinarySlotKeyStore":
        root = Path(root).resolve()
        metadata = _read_metadata(root)
        quantization = metadata.get("quantization")
        if quantization != BINARY_QUANTIZATION:
            raise ValueError(f"{root} is not a {BINARY_QUANTIZATION} key store")
        slot_mean, components = _read_projection(root, metadata)
        with np.load(root / CODES_FILE, allow_pickle=False) as values:
            packed = values["packed"]
            inverse_correction = values["inverse_correction"].astype(np.float16, copy=True)
            rotation = HadamardRotation.from_array(values["rotation_signs"])
        anchors = int(metadata["anchors"])
        slots, dim = (int(value) for value in metadata["latent_shape"])
        if packed.shape != (anchors, slots * dim // 8) or packed.dtype != np.uint8:
            raise ValueError(
                f"packed codes are {packed.shape}/{packed.dtype}, expected "
                f"{(anchors, slots * dim // 8)}/uint8"
            )
        if inverse_correction.shape != (anchors,):
            raise ValueError(f"inverse_correction is {inverse_correction.shape}, expected {(anchors,)}")
        if rotation.dim != slots * dim:
            raise ValueError(f"rotation width {rotation.dim} != flat key width {slots * dim}")
        recorded = metadata.get("rotation") or {}
        if int(recorded.get("rounds", rotation.rounds)) != rotation.rounds:
            raise ValueError("rotation rounds disagree with the recorded metadata")
        return cls(root, metadata, packed, inverse_correction, rotation, slot_mean, components)

    def codes(self, rows: np.ndarray | slice | None = None) -> np.ndarray:
        """Unpack sign bits into the scaled float32 codes used for scoring."""

        selection = slice(None) if rows is None else rows
        packed = np.asarray(self.packed[selection])
        if packed.ndim == 1:
            packed = packed[None]
        bits = np.unpackbits(packed, axis=-1, count=self.flat_dim)
        signs = bits.astype(np.float32) * 2.0 - 1.0
        scale = np.asarray(self.inverse_correction[selection], dtype=np.float32).reshape(-1, 1)
        return signs * (scale / np.sqrt(self.flat_dim))

    def build_database(self, device: torch.device, batch_size: int = 1024) -> torch.Tensor:
        """Materialize the codes on the retrieval device in float16."""

        database = torch.empty(
            (len(self.packed), self.flat_dim), dtype=torch.float16, device=device
        )
        for start in range(0, len(self.packed), batch_size):
            block = self.codes(slice(start, start + batch_size))
            database[start : start + len(block)].copy_(torch.from_numpy(block).to(device))
        return database

    def encode_query(self, query: torch.Tensor) -> torch.Tensor:
        """Rotate the query; it stays in float, so the estimate is asymmetric."""

        return self.rotation.to(query.device).apply(query)

    def validate_key_norms(self, batch_size: int = 512, tolerance: float = 1e-2) -> None:
        for start in range(0, len(self.packed), batch_size):
            scale = np.asarray(
                self.inverse_correction[start : start + batch_size], dtype=np.float32
            )
            if not np.isfinite(scale).all() or scale.min() < 1.0 - tolerance:
                raise ValueError(
                    f"invalid binary code scale at rows {start}:{start + len(scale)}; "
                    f"range={scale.min():.6f}..{scale.max():.6f}"
                )
            bits = np.unpackbits(
                np.asarray(self.packed[start : start + batch_size]), axis=-1, count=self.flat_dim
            )
            degenerate = (bits.sum(axis=1) == 0) | (bits.sum(axis=1) == self.flat_dim)
            if degenerate.any():
                raise ValueError(
                    f"binary code with no sign variation at row {start + int(degenerate.argmax())}"
                )

    def validate_estimator(
        self, dictionary: OracleDictionary, sample: int = 64, tolerance: float = 2e-2
    ) -> None:
        """Check the defining identity of the codes on real dictionary anchors.

        By construction the code of an anchor has inner product exactly one with
        that anchor's own rotated key, so any drift between the stored rotation,
        the stored projection, and the stored bits shows up here.
        """

        self.validate_source(dictionary)
        rows = np.linspace(0, len(self.packed) - 1, num=min(sample, len(self.packed)))
        rows = np.unique(rows.astype(np.int64))
        tokens = dictionary.keys[rows].astype(np.float32) * np.sqrt(dictionary.keys.shape[1])
        flat = flatten_unit_slots(self.transform(tokens))
        rotated = self.rotation.apply(torch.from_numpy(flat)).numpy()
        estimate = (rotated * self.codes(rows)).sum(axis=1)
        error = np.abs(estimate - 1.0).max()
        if not np.isfinite(error) or error > tolerance:
            raise ValueError(f"binary code self-estimate deviates from 1.0 by {error:.4f}")


def load_key_store(root: str | Path) -> SlotPCAKeyStore | BinarySlotKeyStore:
    """Load whichever key quantization the artifact at ``root`` was built with."""

    root = Path(root).resolve()
    metadata = _read_metadata(root)
    if metadata.get("quantization", FLOAT16_QUANTIZATION) == BINARY_QUANTIZATION:
        return BinarySlotKeyStore.load(root)
    return SlotPCAKeyStore.load(root)


def load_key_database(
    key_store: SlotPCAKeyStore, device: torch.device, batch_size: int = 1024
) -> torch.Tensor:
    """Materialize flattened compressed keys on the retrieval device in float32."""

    shape = (len(key_store.keys), int(np.prod(key_store.keys.shape[1:])))
    database = torch.empty(shape, dtype=torch.float32, device=device)
    for start in range(0, len(key_store.keys), batch_size):
        value = np.array(
            key_store.keys[start : start + batch_size], dtype=np.float32, copy=True
        ).reshape(-1, shape[1])
        database[start : start + len(value)].copy_(torch.from_numpy(value).to(device))
    return database
