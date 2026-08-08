"""Shard single-stage or TMT closed-loop evaluation across workers and merge."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

from examples.LIBERO.eval_libero_parallel import read_jsonl, split_range, write_json
from examples.LIBERO.libero_plus_manifest import (
    load_libero_plus_manifest,
    select_libero_plus_variants,
)


def _success_breakdown(episodes: list[dict], field: str) -> dict:
    result = {}
    for value in sorted({item[field] for item in episodes}, key=str):
        selected = [item for item in episodes if item[field] == value]
        successes = sum(item["success"] for item in selected)
        label = "unknown" if value is None else str(value)
        result[label] = {
            "episodes": len(selected),
            "successes": successes,
            "success_rate": successes / len(selected),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10095)
    parser.add_argument("--task-suite", default="libero_10")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--start-trial", type=int, default=0)
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="default: 50 for LIBERO, all selected variants for LIBERO-Plus",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--skip-rate", type=float, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument(
        "--backend",
        choices=("single_stage", "tmt"),
        default="single_stage",
        help="single-episode evaluator; the default preserves the existing behavior",
    )
    parser.add_argument(
        "--expected-local-precision",
        choices=("reference", "asic_bf8_bf16"),
        default=None,
        help="fail before rollout if server metadata reports a different local path",
    )
    parser.add_argument(
        "--save-videos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="save MP4 files (default); --no-save-videos is supported by single_stage",
    )
    parser.add_argument("--libero-plus-manifest", type=Path, default=None)
    parser.add_argument("--libero-plus-category", default=None)
    parser.add_argument("--libero-plus-subset", type=Path, default=None)
    args = parser.parse_args()

    if args.libero_plus_manifest is None:
        if (
            args.libero_plus_category is not None
            or args.libero_plus_subset is not None
        ):
            raise ValueError(
                "LIBERO-Plus category/subset requires --libero-plus-manifest"
            )
        trials = 50 if args.trials is None else args.trials
    else:
        manifest = load_libero_plus_manifest(args.libero_plus_manifest)
        variants = select_libero_plus_variants(
            manifest,
            args.task_suite,
            args.task_id,
            args.libero_plus_category,
        )
        if args.libero_plus_subset is not None:
            from examples.LIBERO.libero_plus_subset import (
                load_subset,
                select_subset_variants,
            )

            _, subset = load_subset(
                args.libero_plus_subset,
                manifest=manifest,
                source_manifest=args.libero_plus_manifest,
            )
            variants = select_subset_variants(variants, subset)
        available = len(variants) - args.start_trial
        trials = available if args.trials is None else args.trials
        if trials > available:
            raise ValueError(
                f"requested {trials} variants but only {available} remain"
            )
    if trials <= 0:
        raise ValueError("trials must be positive")
    if not 1 <= args.workers <= 8:
        raise ValueError("workers must be in [1, 8]; use 2 on a shared server")
    if not 0.0 <= args.skip_rate <= 1.0:
        raise ValueError("skip-rate must be in [0, 1]")
    if not args.save_videos and args.backend != "single_stage":
        raise ValueError("--no-save-videos currently requires --backend single_stage")

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    videos = output / "videos"
    shards_root = output / "shards"
    videos.mkdir()
    shards_root.mkdir()

    shards = split_range(args.start_trial, trials, args.workers)
    evaluator_name = {
        "single_stage": "eval_single_stage_closed_loop.py",
        "tmt": "eval_tmt_closed_loop.py",
    }[args.backend]
    evaluator = Path(__file__).with_name(evaluator_name)
    processes: list[subprocess.Popen] = []
    logs = []
    try:
        for worker, (trial_start, trial_count) in enumerate(shards):
            shard = shards_root / f"worker_{worker:02d}"
            log = (output / f"worker_{worker:02d}.log").open("w", encoding="utf-8")
            logs.append(log)
            command = [
                sys.executable,
                str(evaluator),
                "--host",
                args.host,
                "--port",
                str(args.port),
                "--task-suite",
                args.task_suite,
                "--task-id",
                str(args.task_id),
                "--trials",
                str(trial_count),
                "--start-trial",
                str(trial_start),
                "--skip-rate",
                str(args.skip_rate),
                "--seed",
                str(args.seed),
                "--num-steps-wait",
                str(args.num_steps_wait),
                "--max-steps",
                str(args.max_steps),
                "--output",
                str(shard),
            ]
            if not args.save_videos:
                command.append("--no-save-videos")
            if args.expected_local_precision is not None:
                command += [
                    "--expected-local-precision",
                    args.expected_local_precision,
                ]
            if args.libero_plus_manifest is not None:
                command += [
                    "--libero-plus-manifest",
                    str(args.libero_plus_manifest),
                ]
                if args.libero_plus_category is not None:
                    command += [
                        "--libero-plus-category",
                        args.libero_plus_category,
                    ]
                if args.libero_plus_subset is not None:
                    command += [
                        "--libero-plus-subset",
                        str(args.libero_plus_subset),
                    ]
            processes.append(
                subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, text=True)
            )

        failures = []
        for worker, process in enumerate(processes):
            return_code = process.wait()
            if return_code:
                failures.append((worker, return_code))
        if failures:
            write_json(
                output / "FAILED.json",
                {"status": "failed", "workers": failures, "logs": [log.name for log in logs]},
            )
            raise RuntimeError(f"parallel evaluator workers failed: {failures}")
    finally:
        for log in logs:
            log.close()

    summaries = []
    episodes = []
    retrievals = []
    for worker in range(len(shards)):
        shard = shards_root / f"worker_{worker:02d}"
        summaries.append(json.loads((shard / "summary.json").read_text(encoding="utf-8")))
        episodes.extend(read_jsonl(shard / "episodes.jsonl"))
        retrievals.extend(read_jsonl(shard / "retrievals.jsonl"))
        if args.save_videos:
            for source in (shard / "videos").glob("*.mp4"):
                destination = videos / source.name
                if destination.exists():
                    raise FileExistsError(f"duplicate video while merging: {destination}")
                source.replace(destination)

    episodes.sort(key=lambda item: item["trial"])
    expected = list(range(args.start_trial, args.start_trial + trials))
    actual = [item["trial"] for item in episodes]
    if actual != expected:
        raise RuntimeError(f"merged trial indices differ: expected {expected}, got {actual}")
    expected_video_count = trials if args.save_videos else 0
    if len(list(videos.glob("*.mp4"))) != expected_video_count:
        raise RuntimeError("video count does not match the requested save mode")
    retrievals.sort(key=lambda item: (item["trial"], item["query_step"]))

    exact_queries = sum(item["usage"]["exact_queries"] for item in summaries)
    local_queries = sum(item["usage"]["local_queries"] for item in summaries)
    exact_steps = sum(item["usage"]["exact_steps"] for item in summaries)
    local_steps = sum(item["usage"]["local_steps"] for item in summaries)
    exact_seconds = sum(
        item["usage"]["mean_exact_latency_seconds"] * item["usage"]["exact_queries"]
        for item in summaries
    )
    local_seconds = sum(
        item["usage"]["mean_local_latency_seconds"] * item["usage"]["local_queries"]
        for item in summaries
    )
    successes = sum(item["success"] for item in episodes)
    summary = dict(summaries[0])
    summary.update(
        {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "trials": len(episodes),
            "successes": successes,
            "success_rate": successes / len(episodes),
            "start_trial": args.start_trial,
            "parallel_workers": len(shards),
            "usage": {
                "exact_queries": exact_queries,
                "local_queries": local_queries,
                "effective_local_decision_rate": local_queries
                / max(exact_queries + local_queries, 1),
                "exact_steps": exact_steps,
                "local_steps": local_steps,
                "effective_local_step_rate": local_steps / max(exact_steps + local_steps, 1),
                "mean_exact_latency_seconds": exact_seconds / max(exact_queries, 1),
                "mean_local_latency_seconds": local_seconds / max(local_queries, 1),
            },
        }
    )
    if args.libero_plus_manifest is not None:
        summary["libero_plus"].update(
            {
                "selection_start": args.start_trial,
                "selection_count": len(episodes),
                "results_by_category": _success_breakdown(
                    episodes, "libero_plus_category"
                ),
                "results_by_difficulty": _success_breakdown(
                    episodes, "libero_plus_difficulty_level"
                ),
            }
        )
    write_json(output / "summary.json", summary)
    with (output / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        for item in episodes:
            stream.write(json.dumps(item) + "\n")
    with (output / "retrievals.jsonl").open("w", encoding="utf-8") as stream:
        for item in retrievals:
            stream.write(json.dumps(item) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
