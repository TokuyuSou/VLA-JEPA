"""Deterministic LIBERO-Plus variant-to-canonical-task mapping."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
CATEGORIES = (
    "Background Textures",
    "Camera Viewpoints",
    "Language Instructions",
    "Light Conditions",
    "Objects Layout",
    "Robot Initial States",
    "Sensor Noise",
)
CONFIG_ROOT = (
    Path(__file__).with_name("observation_centric_predictor") / "configs"
)
_SCENE_PREFIX = re.compile(r"^[A-Z0-9_]+_SCENE[0-9]+_")


@dataclass(frozen=True)
class LiberoPlusVariant:
    suite: str
    official_id: int
    variant_index: int
    name: str
    category: str
    difficulty_level: int | None
    canonical_task_id: int
    canonical_instruction: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "official_id": self.official_id,
            "variant_index": self.variant_index,
            "name": self.name,
            "category": self.category,
            "difficulty_level": self.difficulty_level,
            "canonical_task_id": self.canonical_task_id,
            "canonical_instruction": self.canonical_instruction,
        }


def _canonical_tasks(suite: str) -> list[tuple[int, str]]:
    if suite not in SUITES:
        raise ValueError(f"unsupported LIBERO-Plus suite: {suite!r}")
    path = CONFIG_ROOT / f"{suite}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    tasks = [
        (int(row["task_id"]), str(row["instruction"]))
        for row in payload["tasks"]
    ]
    expected = list(range(10))
    if sorted(task_id for task_id, _ in tasks) != expected:
        raise ValueError(f"canonical task IDs are not 0..9 in {path}")
    return tasks


def _matches_instruction(name: str, instruction: str) -> bool:
    normalized = instruction.replace(" ", "_")
    without_scene = _SCENE_PREFIX.sub("", name)
    return without_scene == normalized or without_scene.startswith(normalized + "_")


def _canonical_task(
    suite: str, name: str, tasks: list[tuple[int, str]]
) -> tuple[int, str]:
    matches = [
        (task_id, instruction)
        for task_id, instruction in tasks
        if _matches_instruction(name, instruction)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{suite} variant must match exactly one canonical task, "
            f"found {len(matches)} for {name!r}"
        )
    return matches[0]


def load_libero_plus_manifest(path: Path) -> list[LiberoPlusVariant]:
    """Load and strictly validate the official one-based classification file."""

    path = path.resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if set(payload) != set(SUITES):
        raise ValueError(
            f"LIBERO-Plus manifest suites differ: {sorted(payload)}"
        )

    variants: list[LiberoPlusVariant] = []
    for suite in SUITES:
        rows = sorted(payload[suite], key=lambda row: int(row["id"]))
        expected_ids = list(range(1, len(rows) + 1))
        actual_ids = [int(row["id"]) for row in rows]
        if actual_ids != expected_ids:
            raise ValueError(
                f"{suite} official IDs must be contiguous and one-based"
            )
        tasks = _canonical_tasks(suite)
        for row in rows:
            official_id = int(row["id"])
            name = str(row["name"])
            category = str(row["category"])
            raw_difficulty = row["difficulty_level"]
            difficulty = (
                None if raw_difficulty is None else int(raw_difficulty)
            )
            if category not in CATEGORIES:
                raise ValueError(f"unknown LIBERO-Plus category: {category!r}")
            if difficulty is not None and difficulty < 1:
                raise ValueError(f"invalid difficulty level: {difficulty}")
            task_id, instruction = _canonical_task(suite, name, tasks)
            variants.append(
                LiberoPlusVariant(
                    suite=suite,
                    official_id=official_id,
                    # task_classification.json is one-based; Python benchmark
                    # indexing and libero_task_map are zero-based.
                    variant_index=official_id - 1,
                    name=name,
                    category=category,
                    difficulty_level=difficulty,
                    canonical_task_id=task_id,
                    canonical_instruction=instruction,
                )
            )
    return variants


def select_libero_plus_variants(
    manifest: list[LiberoPlusVariant],
    suite: str,
    canonical_task_id: int,
    category: str | None = None,
) -> list[LiberoPlusVariant]:
    if suite not in SUITES:
        raise ValueError(f"unsupported LIBERO-Plus suite: {suite!r}")
    if not 0 <= canonical_task_id < 10:
        raise ValueError("canonical task ID must be in [0, 9]")
    if category is not None and category not in CATEGORIES:
        raise ValueError(f"unknown LIBERO-Plus category: {category!r}")
    selected = [
        variant
        for variant in manifest
        if variant.suite == suite
        and variant.canonical_task_id == canonical_task_id
        and (category is None or variant.category == category)
    ]
    if not selected:
        raise ValueError(
            f"no LIBERO-Plus variants for {suite} task {canonical_task_id}, "
            f"category={category!r}"
        )
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--category", choices=CATEGORIES, default=None)
    parser.add_argument("--subset", type=Path, default=None)
    args = parser.parse_args()
    manifest = load_libero_plus_manifest(args.manifest)
    selected = select_libero_plus_variants(
        manifest,
        args.suite,
        args.task_id,
        args.category,
    )
    if args.subset is not None:
        from examples.LIBERO.libero_plus_subset import (
            load_subset,
            select_subset_variants,
        )

        _, subset = load_subset(
            args.subset,
            manifest=manifest,
            source_manifest=args.manifest,
        )
        selected = select_subset_variants(selected, subset)
        if not selected:
            raise ValueError("subset has no variants for the requested task group")
    print(len(selected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
