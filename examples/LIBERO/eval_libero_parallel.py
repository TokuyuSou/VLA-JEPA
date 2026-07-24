"""Run one LIBERO task over disjoint episode shards and merge the results."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path


def split_range(start: int, count: int, workers: int) -> list[tuple[int, int]]:
    """Return balanced ``(start, count)`` shards without overlap."""

    base, extra = divmod(count, workers)
    shards = []
    cursor = start
    for worker in range(workers):
        size = base + (worker < extra)
        if size:
            shards.append((cursor, size))
            cursor += size
    if cursor != start + count:
        raise AssertionError("episode shard construction is incomplete")
    return shards


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10094)
    parser.add_argument("--task-suite-name", required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--start-trial-id", type=int, default=0)
    parser.add_argument("--num-trials", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--policy-mode",
        choices=("action_head", "embodied_retrieval"),
        default="action_head",
    )
    parser.add_argument("--with-state", choices=("true", "false"), default="true")
    args = parser.parse_args()

    if args.num_trials <= 0:
        raise ValueError("num-trials must be positive")
    if not 1 <= args.workers <= 4:
        raise ValueError("workers must be in [1, 4]; use 2 on a shared server")
    if args.start_trial_id < 0:
        raise ValueError("start-trial-id must be non-negative")

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    videos = output / "videos"
    shards_root = output / "shards"
    videos.mkdir()
    shards_root.mkdir()

    script = Path(__file__).with_name("eval_libero.py")
    processes = []
    logs = []
    shards = split_range(args.start_trial_id, args.num_trials, args.workers)
    try:
        for worker, (trial_start, trial_count) in enumerate(shards):
            shard_output = shards_root / f"worker_{worker:02d}"
            shard_output.mkdir()
            log = (output / f"worker_{worker:02d}.log").open("w", encoding="utf-8")
            logs.append(log)
            command = [
                sys.executable,
                str(script),
                "--args.pretrained-path",
                str(args.pretrained_path),
                "--args.host",
                args.host,
                "--args.port",
                str(args.port),
                "--args.task-suite-name",
                args.task_suite_name,
                "--args.start-task-id",
                str(args.task_id),
                "--args.num-tasks",
                "1",
                "--args.start-trial-id",
                str(trial_start),
                "--args.num-trials-per-task",
                str(trial_count),
                "--args.seed",
                str(args.seed),
                "--args.policy-mode",
                args.policy_mode,
                "--args.with-state",
                args.with_state,
                "--args.video-out-path",
                str(videos),
                "--args.result-out-path",
                str(shard_output),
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
        retrieval_path = shard / "retrievals.jsonl"
        if retrieval_path.is_file():
            retrievals.extend(read_jsonl(retrieval_path))

    episodes.sort(key=lambda item: (item["task_id"], item["episode"]))
    expected = list(range(args.start_trial_id, args.start_trial_id + args.num_trials))
    actual = [item["episode"] for item in episodes]
    if actual != expected:
        raise RuntimeError(f"merged episode indices do not match: expected {expected}, got {actual}")
    if len(list(videos.glob("*.mp4"))) != args.num_trials:
        raise RuntimeError("video count does not match the merged episode count")

    successes = sum(item["success"] for item in episodes)
    summary = dict(summaries[0])
    summary.update(
        {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "start_trial_id": args.start_trial_id,
            "num_trials_per_task": args.num_trials,
            "parallel_workers": len(shards),
            "episodes": len(episodes),
            "successes": successes,
            "success_rate": successes / len(episodes),
            "task_results": {
                str(args.task_id): {
                    "episodes": len(episodes),
                    "successes": successes,
                    "success_rate": successes / len(episodes),
                }
            },
        }
    )
    if retrievals:
        similarities = [item["similarity"] for item in retrievals]
        summary["retrieval"] = {
            "queries": len(retrievals),
            "reranker": "none",
            "similarity_mean": sum(similarities) / len(similarities),
            "similarity_min": min(similarities),
            "similarity_max": max(similarities),
        }

    write_json(output / "summary.json", summary)
    with (output / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        for item in episodes:
            stream.write(json.dumps(item) + "\n")
    if retrievals:
        retrievals.sort(key=lambda item: (item["task_id"], item["episode"], item["query_step"]))
        with (output / "retrievals.jsonl").open("w", encoding="utf-8") as stream:
            for item in retrievals:
                stream.write(json.dumps(item) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
