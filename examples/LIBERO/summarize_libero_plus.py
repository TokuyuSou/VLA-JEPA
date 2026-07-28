"""Aggregate LIBERO-Plus zero-shot task outputs and optional paired baseline."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

from examples.LIBERO.libero_plus_manifest import load_libero_plus_manifest


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _selected_outputs(
    root: Path, skip_rate: float, category: str | None = None
) -> list[Path]:
    selected = []
    for path in root.rglob("summary.json"):
        relative_parts = path.relative_to(root).parts
        if "shards" in relative_parts or any(
            ".incomplete." in part for part in relative_parts
        ):
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        if "libero_plus" not in summary:
            continue
        if (
            category is not None
            and summary["libero_plus"]["category"] != category
        ):
            continue
        actual = float(summary["schedule"]["requested_skip_rate"])
        if math.isclose(actual, skip_rate, abs_tol=1e-12):
            selected.append(path)
    if not selected:
        raise ValueError(f"no LIBERO-Plus summaries at skip {skip_rate}")
    return sorted(selected)


def _episodes(
    root: Path, skip_rate: float, category: str | None = None
) -> tuple[list[dict], list[str], str]:
    episodes = []
    sources = []
    groups = set()
    selections = set()
    for summary_path in _selected_outputs(root, skip_rate, category):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        selections.add(str(summary["libero_plus"]["category"]))
        group = (summary["task_suite"], int(summary["task_id"]))
        if group in groups:
            raise ValueError(f"duplicate suite/task output: {group}")
        groups.add(group)
        rows = _read_jsonl(summary_path.with_name("episodes.jsonl"))
        if len(rows) != int(summary["trials"]):
            raise ValueError(f"episode count differs in {summary_path}")
        for row in rows:
            row = dict(row)
            row["task_suite"] = summary["task_suite"]
            episodes.append(row)
        sources.append(str(summary_path.resolve()))
    if len(selections) != 1:
        raise ValueError(
            f"outputs mix LIBERO-Plus category selections: {selections}"
        )
    return episodes, sources, selections.pop()


def _rate(rows: list[dict]) -> dict:
    successes = sum(bool(row["success"]) for row in rows)
    return {
        "episodes": len(rows),
        "successes": successes,
        "success_rate": successes / len(rows),
    }


def _weighted_rate(rows: list[dict]) -> dict:
    weights = [
        float(row.get("libero_plus_sampling_weight", 1.0)) for row in rows
    ]
    total = sum(weights)
    successes = sum(
        weight * bool(row["success"]) for row, weight in zip(rows, weights)
    )
    return {
        "episodes": len(rows),
        "estimated_population": total,
        "weighted_successes": successes,
        "success_rate": successes / total,
    }


def _breakdown(rows: list[dict], field: str) -> dict:
    values = sorted({row[field] for row in rows}, key=str)
    result = {}
    for value in values:
        label = "unknown" if value is None else str(value)
        result[label] = _rate([row for row in rows if row[field] == value])
    return result


def _weighted_breakdown(rows: list[dict], field: str) -> dict:
    values = sorted({row[field] for row in rows}, key=str)
    return {
        "unknown" if value is None else str(value): _weighted_rate(
            [row for row in rows if row[field] == value]
        )
        for value in values
    }


def _key(row: dict) -> tuple[str, int]:
    return row["task_suite"], int(row["libero_plus_official_id"])


def _mcnemar_exact(reference_only: int, candidate_only: int) -> float:
    discordant = reference_only + candidate_only
    if discordant == 0:
        return 1.0
    tail = min(reference_only, candidate_only)
    probability = sum(
        math.comb(discordant, index) for index in range(tail + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * probability)


def _paired(candidate: list[dict], reference: list[dict]) -> dict:
    candidate_map = {_key(row): bool(row["success"]) for row in candidate}
    reference_map = {_key(row): bool(row["success"]) for row in reference}
    if set(candidate_map) != set(reference_map):
        raise ValueError("candidate and baseline variant sets differ")
    reference_only = sum(
        reference_map[key] and not candidate_map[key] for key in candidate_map
    )
    candidate_only = sum(
        candidate_map[key] and not reference_map[key] for key in candidate_map
    )
    return {
        "episodes": len(candidate_map),
        "baseline_success_rate": sum(reference_map.values())
        / len(reference_map),
        "candidate_success_rate": sum(candidate_map.values())
        / len(candidate_map),
        "delta": (
            sum(candidate_map.values()) - sum(reference_map.values())
        )
        / len(candidate_map),
        "baseline_only_successes": reference_only,
        "candidate_only_successes": candidate_only,
        "mcnemar_exact_p": _mcnemar_exact(
            reference_only, candidate_only
        ),
    }


def _weighted_paired(candidate: list[dict], reference: list[dict]) -> dict:
    candidate_map = {_key(row): row for row in candidate}
    reference_map = {_key(row): row for row in reference}
    if set(candidate_map) != set(reference_map):
        raise ValueError("candidate and baseline variant sets differ")
    keys = sorted(candidate_map)
    weights = {
        key: float(
            candidate_map[key].get("libero_plus_sampling_weight", 1.0)
        )
        for key in keys
    }
    for key in keys:
        reference_weight = float(
            reference_map[key].get("libero_plus_sampling_weight", 1.0)
        )
        if abs(weights[key] - reference_weight) > 1e-12:
            raise ValueError(f"paired sampling weights differ for {key}")
    total = sum(weights.values())
    baseline = sum(
        weights[key] * bool(reference_map[key]["success"]) for key in keys
    ) / total
    candidate_rate = sum(
        weights[key] * bool(candidate_map[key]["success"]) for key in keys
    ) / total
    return {
        "episodes": len(keys),
        "estimated_population": total,
        "baseline_success_rate": baseline,
        "candidate_success_rate": candidate_rate,
        "delta": candidate_rate - baseline,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--subset", type=Path, default=None)
    parser.add_argument("--skip-rate", type=float, required=True)
    parser.add_argument(
        "--category",
        default=None,
        help="optional LIBERO-Plus category selection",
    )
    parser.add_argument("--baseline-skip-rate", type=float, default=None)
    parser.add_argument(
        "--baseline-root",
        type=Path,
        default=None,
        help="default: --root; allows a shared exact baseline across methods",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    episodes, sources, category_selection = _episodes(
        args.root.resolve(), args.skip_rate, args.category
    )
    if len({_key(row) for row in episodes}) != len(episodes):
        raise ValueError("duplicate LIBERO-Plus variant in aggregate")
    manifest = load_libero_plus_manifest(args.manifest)
    subset_payload = None
    subset_rows = None
    if args.subset is not None:
        from examples.LIBERO.libero_plus_subset import load_subset

        subset_payload, subset_rows = load_subset(
            args.subset,
            manifest=manifest,
            source_manifest=args.manifest,
        )
    selected_task_groups = {
        (row["task_suite"], int(row["task_id"])) for row in episodes
    }
    expected = set()
    for variant in manifest:
        key = (variant.suite, variant.official_id)
        if (
            category_selection != "all"
            and variant.category != category_selection
        ):
            continue
        if subset_rows is not None and key not in subset_rows:
            continue
        expected.add(key)
    actual = {_key(row) for row in episodes}

    by_category = _breakdown(episodes, "libero_plus_category")
    weighted_by_category = _weighted_breakdown(
        episodes, "libero_plus_category"
    )
    category_macro = sum(
        row["success_rate"] for row in by_category.values()
    ) / len(by_category)
    weighted_category_macro = sum(
        row["success_rate"] for row in weighted_by_category.values()
    ) / len(weighted_by_category)
    exact_steps = sum(int(row["exact_steps"]) for row in episodes)
    local_steps = sum(int(row["local_steps"]) for row in episodes)
    result = {
        "schema_version": 1,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "protocol": "zero_shot_standard_libero_training_only",
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": hashlib.sha256(
            args.manifest.read_bytes()
        ).hexdigest(),
        "subset": (
            None
            if subset_payload is None
            else {
                "path": str(args.subset.resolve()),
                "sha256": hashlib.sha256(args.subset.read_bytes()).hexdigest(),
                "design": subset_payload["design"],
                "sampling_seed": subset_payload["sampling_seed"],
                "target_size": subset_payload["target_size"],
            }
        ),
        "skip_rate": args.skip_rate,
        "category_selection": category_selection,
        "selected_task_groups": [
            {"task_suite": suite, "task_id": task_id}
            for suite, task_id in sorted(selected_task_groups)
        ],
        "completion": {
            "status": "complete" if actual == expected else "incomplete",
            "expected_variants": len(expected),
            "evaluated_variants": len(actual),
            "missing_variants": len(expected - actual),
            "unexpected_variants": len(actual - expected),
        },
        "micro": _rate(episodes),
        "weighted_micro": _weighted_rate(episodes),
        "macro_over_seven_categories": (
            category_macro if len(by_category) == 7 else None
        ),
        "macro_over_selected_categories": category_macro,
        "weighted_macro_over_seven_categories": (
            weighted_category_macro if len(weighted_by_category) == 7 else None
        ),
        "weighted_macro_over_selected_categories": weighted_category_macro,
        "effective_local_step_rate": local_steps
        / max(exact_steps + local_steps, 1),
        "by_suite": _breakdown(episodes, "task_suite"),
        "by_category": by_category,
        "weighted_by_category": weighted_by_category,
        "by_difficulty": _breakdown(
            episodes, "libero_plus_difficulty_level"
        ),
        "sources": sources,
    }
    if args.baseline_skip_rate is not None:
        baseline_root = (
            args.root.resolve()
            if args.baseline_root is None
            else args.baseline_root.resolve()
        )
        baseline, baseline_sources, baseline_category = _episodes(
            baseline_root, args.baseline_skip_rate, args.category
        )
        if baseline_category != category_selection:
            raise ValueError(
                "candidate and baseline category selections differ"
            )
        paired = _paired(episodes, baseline)
        weighted_paired = _weighted_paired(episodes, baseline)
        paired["by_suite"] = {
            suite: _paired(
                [row for row in episodes if row["task_suite"] == suite],
                [row for row in baseline if row["task_suite"] == suite],
            )
            for suite in sorted({group[0] for group in selected_task_groups})
        }
        result["paired_baseline"] = {
            "skip_rate": args.baseline_skip_rate,
            **paired,
            "weighted": weighted_paired,
            "sources": baseline_sources,
        }

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
