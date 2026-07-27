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


def _selected_outputs(root: Path, skip_rate: float) -> list[Path]:
    selected = []
    for path in root.rglob("summary.json"):
        if "shards" in path.relative_to(root).parts:
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        if "libero_plus" not in summary:
            continue
        actual = float(summary["schedule"]["requested_skip_rate"])
        if math.isclose(actual, skip_rate, abs_tol=1e-12):
            selected.append(path)
    if not selected:
        raise ValueError(f"no LIBERO-Plus summaries at skip {skip_rate}")
    return sorted(selected)


def _episodes(
    root: Path, skip_rate: float
) -> tuple[list[dict], list[str], str]:
    episodes = []
    sources = []
    groups = set()
    selections = set()
    for summary_path in _selected_outputs(root, skip_rate):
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


def _breakdown(rows: list[dict], field: str) -> dict:
    values = sorted({row[field] for row in rows}, key=str)
    result = {}
    for value in values:
        label = "unknown" if value is None else str(value)
        result[label] = _rate([row for row in rows if row[field] == value])
    return result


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--skip-rate", type=float, required=True)
    parser.add_argument("--baseline-skip-rate", type=float, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    episodes, sources, category_selection = _episodes(
        args.root.resolve(), args.skip_rate
    )
    if len({_key(row) for row in episodes}) != len(episodes):
        raise ValueError("duplicate LIBERO-Plus variant in aggregate")
    manifest = load_libero_plus_manifest(args.manifest)
    expected = {
        (variant.suite, variant.official_id)
        for variant in manifest
        if category_selection == "all"
        or variant.category == category_selection
    }
    actual = {_key(row) for row in episodes}

    by_category = _breakdown(episodes, "libero_plus_category")
    category_macro = sum(
        row["success_rate"] for row in by_category.values()
    ) / len(by_category)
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
        "skip_rate": args.skip_rate,
        "category_selection": category_selection,
        "completion": {
            "status": "complete" if actual == expected else "incomplete",
            "expected_variants": len(expected),
            "evaluated_variants": len(actual),
            "missing_variants": len(expected - actual),
            "unexpected_variants": len(actual - expected),
        },
        "micro": _rate(episodes),
        "macro_over_seven_categories": (
            category_macro if len(by_category) == 7 else None
        ),
        "macro_over_selected_categories": category_macro,
        "effective_local_step_rate": local_steps
        / max(exact_steps + local_steps, 1),
        "by_suite": _breakdown(episodes, "task_suite"),
        "by_category": by_category,
        "by_difficulty": _breakdown(
            episodes, "libero_plus_difficulty_level"
        ),
        "sources": sources,
    }
    if args.baseline_skip_rate is not None:
        baseline, baseline_sources, baseline_category = _episodes(
            args.root.resolve(), args.baseline_skip_rate
        )
        if baseline_category != category_selection:
            raise ValueError(
                "candidate and baseline category selections differ"
            )
        result["paired_baseline"] = {
            "skip_rate": args.baseline_skip_rate,
            **_paired(episodes, baseline),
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
