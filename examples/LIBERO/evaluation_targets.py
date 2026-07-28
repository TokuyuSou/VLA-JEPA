"""Resolve ordinary LIBERO trials or LIBERO-Plus zero-shot variants."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from examples.LIBERO.libero_plus_manifest import (
    LiberoPlusVariant,
    load_libero_plus_manifest,
    select_libero_plus_variants,
)


@dataclass(frozen=True)
class EvaluationTarget:
    trial: int
    task: Any
    initial_state: Any
    instruction: str
    canonical_instruction: str
    initial_state_index: int
    video_stem: str
    libero_plus: LiberoPlusVariant | None = None
    libero_plus_sampling: dict | None = None

    def record_fields(self) -> dict:
        if self.libero_plus is None:
            return {}
        result = {
            "libero_plus_official_id": self.libero_plus.official_id,
            "libero_plus_variant_index": self.libero_plus.variant_index,
            "libero_plus_variant_name": self.libero_plus.name,
            "libero_plus_category": self.libero_plus.category,
            "libero_plus_difficulty_level": self.libero_plus.difficulty_level,
            "canonical_instruction": self.canonical_instruction,
        }
        if self.libero_plus_sampling is not None:
            result.update(
                {
                    "libero_plus_inclusion_probability": float(
                        self.libero_plus_sampling["inclusion_probability"]
                    ),
                    "libero_plus_sampling_weight": float(
                        self.libero_plus_sampling["sampling_weight"]
                    ),
                    "libero_plus_cell_population": int(
                        self.libero_plus_sampling["cell_population"]
                    ),
                    "libero_plus_cell_sample_size": int(
                        self.libero_plus_sampling["cell_sample_size"]
                    ),
                }
            )
        return result


@dataclass(frozen=True)
class EvaluationTargetSet:
    canonical_instruction: str
    targets: tuple[EvaluationTarget, ...]
    libero_plus: dict | None


def validate_cache_routing_instructions(
    *,
    expected: str,
    instructions: list[str],
    canonical_instructions: list[str] | None,
) -> None:
    """Validate task-local routing without replacing the VLA instruction."""

    routing = (
        instructions
        if canonical_instructions is None
        else canonical_instructions
    )
    if len(routing) != len(instructions):
        raise ValueError(
            "canonical_instructions and instructions have different lengths"
        )
    if any(instruction != expected for instruction in routing):
        raise ValueError(f"task-local dictionary expects {expected!r}")


def exact_inference_seed(
    base_seed: int,
    task_suite: str,
    target: EvaluationTarget,
    query_step: int,
) -> int:
    """Condition-independent RNG key for a paired exact policy query."""

    identity = (
        target.libero_plus.official_id
        if target.libero_plus is not None
        else target.trial
    )
    value = f"{base_seed}\0{task_suite}\0{identity}\0{query_step}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big") & 0x7FFFFFFF


def _slice(total: int, start: int, count: int | None) -> range:
    if start < 0:
        raise ValueError("start-trial must be non-negative")
    if count is None:
        count = total - start
    if count <= 0:
        raise ValueError("trials must be positive")
    if start + count > total:
        raise ValueError(
            f"requested range [{start}, {start + count}) exceeds {total} targets"
        )
    return range(start, start + count)


def resolve_evaluation_targets(
    *,
    suite: Any,
    task_suite: str,
    canonical_task_id: int,
    start_trial: int,
    trials: int | None,
    libero_plus_manifest: Path | None,
    libero_plus_category: str | None,
    libero_plus_subset: Path | None = None,
) -> EvaluationTargetSet:
    if libero_plus_manifest is None:
        if libero_plus_category is not None or libero_plus_subset is not None:
            raise ValueError(
                "LIBERO-Plus category/subset requires --libero-plus-manifest"
            )
        if not 0 <= canonical_task_id < suite.n_tasks:
            raise ValueError(
                f"task-id must be in [0, {suite.n_tasks - 1}]"
            )
        task = suite.get_task(canonical_task_id)
        initial_states = suite.get_task_init_states(canonical_task_id)
        indices = _slice(
            len(initial_states),
            start_trial,
            50 if trials is None else trials,
        )
        targets = tuple(
            EvaluationTarget(
                trial=index,
                task=task,
                initial_state=initial_states[index],
                instruction=task.language,
                canonical_instruction=task.language,
                initial_state_index=index,
                video_stem=(
                    f"task{canonical_task_id:02d}_trial{index:03d}"
                ),
            )
            for index in indices
        )
        return EvaluationTargetSet(
            canonical_instruction=task.language,
            targets=targets,
            libero_plus=None,
        )

    manifest_path = libero_plus_manifest.resolve()
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    manifest = load_libero_plus_manifest(manifest_path)
    variants = select_libero_plus_variants(
        manifest,
        task_suite,
        canonical_task_id,
        libero_plus_category,
    )
    subset_payload = None
    subset_rows = None
    subset_path = None
    subset_sha256 = None
    if libero_plus_subset is not None:
        from examples.LIBERO.libero_plus_subset import (
            load_subset,
            select_subset_variants,
        )

        subset_path = libero_plus_subset.resolve()
        subset_sha256 = hashlib.sha256(subset_path.read_bytes()).hexdigest()
        subset_payload, subset_rows = load_subset(
            subset_path,
            manifest=manifest,
            source_manifest=manifest_path,
        )
        variants = select_subset_variants(variants, subset_rows)
        if not variants:
            raise ValueError("LIBERO-Plus subset selects no variants for this task")
    positions = _slice(len(variants), start_trial, trials)
    targets = []
    for position in positions:
        variant = variants[position]
        if not 0 <= variant.variant_index < suite.n_tasks:
            raise ValueError(
                f"variant index {variant.variant_index} exceeds installed "
                f"{task_suite} task count {suite.n_tasks}"
            )
        task = suite.get_task(variant.variant_index)
        if task.name != variant.name:
            raise ValueError(
                "installed LIBERO-Plus task map differs from the manifest: "
                f"index {variant.variant_index} is {task.name!r}, "
                f"expected {variant.name!r}"
            )
        initial_states = suite.get_task_init_states(variant.variant_index)
        if len(initial_states) < 1:
            raise ValueError(
                f"LIBERO-Plus variant {variant.official_id} exposes no "
                "initial state"
            )
        targets.append(
            EvaluationTarget(
                trial=position,
                task=task,
                initial_state=initial_states[0],
                instruction=task.language,
                canonical_instruction=variant.canonical_instruction,
                initial_state_index=0,
                video_stem=(
                    f"task{canonical_task_id:02d}_plus"
                    f"{variant.official_id:04d}"
                ),
                libero_plus=variant,
                libero_plus_sampling=(
                    None
                    if subset_rows is None
                    else subset_rows[(variant.suite, variant.official_id)]
                ),
            )
        )
    metadata = {
        "protocol": "zero_shot_standard_libero_training_only",
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "category": libero_plus_category or "all",
        "available_variants": len(variants),
        "selection_start": start_trial,
        "selection_count": len(targets),
        "one_episode_per_variant": True,
    }
    if subset_payload is not None:
        metadata["subset"] = {
            "path": str(subset_path),
            "sha256": subset_sha256,
            "design": subset_payload["design"],
            "sampling_seed": int(subset_payload["sampling_seed"]),
            "target_size": int(subset_payload["target_size"]),
            "per_category": int(subset_payload["per_category"]),
        }
    return EvaluationTargetSet(
        canonical_instruction=variants[0].canonical_instruction,
        targets=tuple(targets),
        libero_plus=metadata,
    )
