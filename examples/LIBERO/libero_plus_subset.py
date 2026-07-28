"""Generate and validate a probability sample of LIBERO-Plus variants."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from examples.LIBERO.libero_plus_manifest import (
    CATEGORIES,
    SUITES,
    LiberoPlusVariant,
    load_libero_plus_manifest,
)

SCHEMA_VERSION = 1
DESIGN_NAME = "category_equal_task_covered_probability_sample"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rank(seed: int, variant: LiberoPlusVariant) -> bytes:
    identity = f"{seed}\0{variant.suite}\0{variant.official_id}".encode()
    return hashlib.sha256(identity).digest()


def _allocate(cell_sizes: dict[tuple[str, int], int], total: int) -> dict:
    if total < len(cell_sizes):
        raise ValueError("category sample is too small to cover every suite/task cell")
    if total > sum(cell_sizes.values()):
        raise ValueError("category sample exceeds its population")
    quota = {cell: 1 for cell in cell_sizes}
    remaining = total - len(quota)
    residual = {cell: size - 1 for cell, size in cell_sizes.items()}
    residual_total = sum(residual.values())
    if remaining == 0:
        return quota
    raw = {
        cell: remaining * available / residual_total
        for cell, available in residual.items()
    }
    for cell, value in raw.items():
        extra = min(residual[cell], int(value))
        quota[cell] += extra
        remaining -= extra
    order = sorted(
        cell_sizes,
        key=lambda cell: (-(raw[cell] - int(raw[cell])), cell),
    )
    while remaining:
        progress = False
        for cell in order:
            if quota[cell] < cell_sizes[cell]:
                quota[cell] += 1
                remaining -= 1
                progress = True
                if remaining == 0:
                    break
        if not progress:
            raise RuntimeError("could not finish sample allocation")
    return quota


def generate_subset(
    manifest: list[LiberoPlusVariant],
    *,
    source_manifest: Path,
    seed: int,
    per_category: int,
) -> dict[str, Any]:
    cells: dict[tuple[str, str, int], list[LiberoPlusVariant]] = defaultdict(list)
    for variant in manifest:
        cells[(variant.category, variant.suite, variant.canonical_task_id)].append(
            variant
        )

    rows = []
    for category in CATEGORIES:
        category_cells = {
            (suite, task_id): cells[(category, suite, task_id)]
            for suite in SUITES
            for task_id in range(10)
        }
        empty = [cell for cell, variants in category_cells.items() if not variants]
        if empty:
            raise ValueError(f"{category} has empty suite/task cells: {empty}")
        quota = _allocate(
            {cell: len(variants) for cell, variants in category_cells.items()},
            per_category,
        )
        for (suite, task_id), variants in category_cells.items():
            selected = sorted(variants, key=lambda item: _rank(seed, item))[
                : quota[(suite, task_id)]
            ]
            population = len(variants)
            sample_size = len(selected)
            for variant in selected:
                rows.append(
                    {
                        **variant.as_dict(),
                        "cell_population": population,
                        "cell_sample_size": sample_size,
                        "inclusion_probability": sample_size / population,
                        "sampling_weight": population / sample_size,
                    }
                )

    rows.sort(
        key=lambda row: (
            SUITES.index(row["suite"]),
            row["canonical_task_id"],
            CATEGORIES.index(row["category"]),
            row["official_id"],
        )
    )
    source_manifest = source_manifest.resolve()
    result = {
        "schema_version": SCHEMA_VERSION,
        "design": DESIGN_NAME,
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": _sha256(source_manifest),
        "sampling_seed": seed,
        "per_category": per_category,
        "target_size": len(rows),
        "allocation": {
            "primary_stratum": "category",
            "coverage_cell": "category_x_suite_x_canonical_task",
            "minimum_per_coverage_cell": 1,
            "remaining_allocation": "proportional_to_residual_cell_population",
            "within_cell_selection": "sha256_ranked_simple_random_sample_without_replacement",
        },
        "rows": rows,
    }
    validate_subset(result, manifest, source_manifest)
    return result


def validate_subset(
    payload: dict[str, Any],
    manifest: list[LiberoPlusVariant],
    source_manifest: Path,
) -> dict[tuple[str, int], dict[str, Any]]:
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported LIBERO-Plus subset schema")
    if payload.get("design") != DESIGN_NAME:
        raise ValueError("unknown LIBERO-Plus subset design")
    source_manifest = source_manifest.resolve()
    if payload.get("source_manifest_sha256") != _sha256(source_manifest):
        raise ValueError("subset source-manifest hash differs")
    source = {(item.suite, item.official_id): item for item in manifest}
    selected: dict[tuple[str, int], dict[str, Any]] = {}
    for row in payload.get("rows", []):
        key = (str(row["suite"]), int(row["official_id"]))
        if key in selected:
            raise ValueError(f"duplicate subset variant: {key}")
        if key not in source:
            raise ValueError(f"subset variant is absent from source manifest: {key}")
        variant = source[key]
        expected = {
            "name": variant.name,
            "category": variant.category,
            "difficulty_level": variant.difficulty_level,
            "canonical_task_id": variant.canonical_task_id,
        }
        if any(row.get(field) != value for field, value in expected.items()):
            raise ValueError(f"subset metadata differs for {key}")
        probability = float(row["inclusion_probability"])
        weight = float(row["sampling_weight"])
        if not 0.0 < probability <= 1.0:
            raise ValueError(f"invalid inclusion probability for {key}")
        if abs(probability * weight - 1.0) > 1e-12:
            raise ValueError(f"sampling probability/weight differ for {key}")
        selected[key] = row

    if len(selected) != int(payload.get("target_size", -1)):
        raise ValueError("subset target_size differs from its rows")
    per_category = int(payload["per_category"])
    category_counts = Counter(row["category"] for row in selected.values())
    if category_counts != Counter({category: per_category for category in CATEGORIES}):
        raise ValueError(f"subset category counts differ: {category_counts}")
    coverage = Counter(
        (
            row["category"],
            row["suite"],
            int(row["canonical_task_id"]),
        )
        for row in selected.values()
    )
    expected_cells = {
        (category, suite, task_id)
        for category in CATEGORIES
        for suite in SUITES
        for task_id in range(10)
    }
    if set(coverage) != expected_cells or min(coverage.values()) < 1:
        raise ValueError("subset does not cover every category/suite/task cell")
    return selected


def load_subset(
    path: Path,
    *,
    manifest: list[LiberoPlusVariant],
    source_manifest: Path,
) -> tuple[dict[str, Any], dict[tuple[str, int], dict[str, Any]]]:
    path = path.resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload, validate_subset(payload, manifest, source_manifest)


def select_subset_variants(
    variants: list[LiberoPlusVariant],
    selected: dict[tuple[str, int], dict[str, Any]],
) -> list[LiberoPlusVariant]:
    return [
        variant
        for variant in variants
        if (variant.suite, variant.official_id) in selected
    ]


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--per-category", type=int, default=80)
    args = parser.parse_args()
    manifest = load_libero_plus_manifest(args.manifest)
    payload = generate_subset(
        manifest,
        source_manifest=args.manifest,
        seed=args.seed,
        per_category=args.per_category,
    )
    _atomic_json(args.output, payload)
    print(json.dumps({key: value for key, value in payload.items() if key != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
