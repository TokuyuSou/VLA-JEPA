"""Validate an installed LIBERO-Plus package against its classification file."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import cv2  # noqa: F401 - setup validation
import imageio  # noqa: F401 - setup validation
from libero.libero import get_libero_path
from libero.libero.benchmark.libero_suite_task_map import libero_task_map
from libero.libero.envs import OffScreenRenderEnv  # noqa: F401 - setup validation

from examples.LIBERO.libero_plus_manifest import load_libero_plus_manifest


def _runtime_bddl_path(root: Path, suite: str, name: str) -> Path:
    """Match LIBERO-Plus ControlEnv's filename normalization."""

    if "_view_" in name and "_initstate_" in name:
        name = name.split("_view_", 1)[0]
    return root / suite / f"{name}.bddl"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    variants = load_libero_plus_manifest(args.manifest)
    bddl_root = Path(get_libero_path("bddl_files"))
    init_root = Path(get_libero_path("init_states"))
    asset_root = Path(get_libero_path("assets"))
    required_directories = (
        bddl_root,
        init_root,
        asset_root / "new_objects",
        asset_root / "textures",
    )
    missing_directories = [
        str(path) for path in required_directories if not path.is_dir()
    ]
    if missing_directories:
        raise FileNotFoundError(
            f"LIBERO-Plus setup directories are missing: {missing_directories}"
        )

    counts = collections.Counter()
    categories = collections.Counter()
    for variant in variants:
        names = libero_task_map.get(variant.suite)
        if names is None:
            raise ValueError(f"installed package has no {variant.suite}")
        if variant.variant_index >= len(names):
            raise ValueError(
                f"{variant.suite} variant index {variant.variant_index} "
                f"exceeds installed task map"
            )
        if names[variant.variant_index] != variant.name:
            raise ValueError(
                f"{variant.suite} index {variant.variant_index} differs: "
                f"{names[variant.variant_index]!r} != {variant.name!r}"
            )
        bddl = _runtime_bddl_path(
            bddl_root, variant.suite, variant.name
        )
        if not bddl.is_file():
            raise FileNotFoundError(f"missing LIBERO-Plus BDDL: {bddl}")
        counts[variant.suite] += 1
        categories[variant.category] += 1

    result = {
        "status": "ok",
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": hashlib.sha256(
            args.manifest.read_bytes()
        ).hexdigest(),
        "variants": len(variants),
        "suites": dict(counts),
        "categories": dict(categories),
        "canonical_tasks": len(
            {(variant.suite, variant.canonical_task_id) for variant in variants}
        ),
        "id_contract": "official_id is one-based; variant_index is official_id - 1",
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
