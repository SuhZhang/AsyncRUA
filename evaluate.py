"""Run a complete benchmark, a shard, or a data check without loading the model."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from asyncrua.adapters import DEFAULT_ADAPTER, load_adapter
from asyncrua.libero import REPOSITORIES, Episode, base_suite, episodes, simulator
from asyncrua.schedules import AsyncRUA, SyncRUA

METHODS = {"AsyncRUA": AsyncRUA, "SyncRUA": SyncRUA}


def options(description: str | None, *, demo: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--method", choices=[*METHODS, "both"] if demo else METHODS, default="AsyncRUA")
    parser.add_argument(
        "--adapter", default=DEFAULT_ADAPTER, help=f"Native RUA as module:Class (default: {DEFAULT_ADAPTER})"
    )
    parser.add_argument("--model", help="Checkpoint path or identifier accepted by the adapter")
    parser.add_argument("--work-dir", type=Path, default=os.getenv("WORK_DIR", "~/asyncrua-data"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    return parser


def metrics(rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    total = len(rows)
    solved = [r for r in rows if r["success"]]
    time_ms = sum(r["episode_ms"] for r in rows)
    turns = sum(r["num_turns"] for r in rows)
    return {
        "episodes": total,
        "successes": len(solved),
        "success_pct": 100 * len(solved) / total,
        "mean_episode_s": time_ms / (1000 * total),
        "mean_turn_ms": time_ms / turns,
        "mean_completion_s": sum(r["episode_ms"] for r in solved) / (1000 * len(solved)) if solved else None,
    }


def summarize(rows: list[dict[str, Any]], directory: Path, method: str, benchmark: str) -> None:
    suites = defaultdict(list)
    for row in rows:
        suites[base_suite(row["suite"])].append(row)
    result = {
        "method": method,
        "benchmark": benchmark,
        **metrics(rows),
        "by_suite": {suite: metrics(group) for suite, group in suites.items()},
    }
    (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"{method} · {benchmark} · {result['successes']}/{result['episodes']} successful "
        f"({result['success_pct']:.2f}%) · {result['mean_episode_s']:.2f} s per episode"
    )
    print(f"Results saved in {directory}")


async def evaluate(
    args: argparse.Namespace,
    benchmark: str,
    selection: list[Episode],
    directory: Path,
    *,
    videos: dict[Episode, str] | None = None,
) -> None:
    """Reuse a single engine across episodes. Save each completed trial immediately."""
    work = args.work_dir.expanduser().resolve()
    adapter, model = load_adapter(args.adapter, args.model, work)
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    with simulator(work, benchmark) as sim:
        policy = adapter(model, use_command_correction=args.method == "AsyncRUA")
        try:
            await policy.warmup()
            schedule = METHODS[args.method](policy)
            with (directory / "episodes.jsonl").open("w", buffering=1) as log:
                for i, episode in enumerate(selection, 1):
                    video = str((directory / f"{videos[episode]}.mp4").resolve()) if videos else None
                    row = await schedule.run(sim, episode, video)
                    row.update(
                        method=args.method, benchmark=benchmark, adapter=args.adapter, model=Path(model).name
                    )
                    print(json.dumps(row), file=log)
                    rows.append(row)
                    print(
                        f"[{i}/{len(selection)}] {args.method} {episode} {row['end_reason']} "
                        f"{row['episode_ms'] / 1000:.2f} s · {row['num_turns']} turns",
                        flush=True,
                    )
        finally:
            policy.close()
    summarize(rows, directory, args.method, benchmark)


def merge(args: argparse.Namespace, selection: list[Episode], directory: Path) -> None:
    """Reject missing, duplicate or inconsistent trials before reporting pooled metrics."""
    rows = []
    for k in range(args.merge):
        path = directory / f"shard-{k}-of-{args.merge}" / "episodes.jsonl"
        with path.open() as log:
            part = [json.loads(line) for line in log]
        actual = [(r["suite"], r["task_id"], r["trial_id"]) for r in part]
        if actual != selection[k :: args.merge]:
            raise ValueError(f"Incomplete or unexpected trials in {path}")
        rows.extend(part)
    settings = {(r["method"], r["benchmark"], r["adapter"], r["model"]) for r in rows}
    if len(settings) != 1 or next(iter(settings))[:2] != (args.method, args.benchmark):
        raise ValueError("All shards must use the same method, benchmark, adapter and model")
    summarize(rows, directory, args.method, args.benchmark)


def main() -> None:
    parser = options(__doc__)
    parser.add_argument("--benchmark", choices=REPOSITORIES, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shard", default="0/1", metavar="K/N", help="Zero-based shard index and count")
    mode.add_argument("--merge", type=int, metavar="N", help="Summarize N completed shards without inference")
    mode.add_argument(
        "--check-data", action="store_true", help="Check tasks and render an observation on CPU"
    )
    args = parser.parse_args()
    selection = list(episodes(args.benchmark))
    directory = args.output / args.benchmark / args.method
    if args.check_data:
        with simulator(args.work_dir, args.benchmark) as sim:
            sim(check=args.benchmark)
            suite, task, trial = selection[0]
            obs = sim(suite=suite, task=task, trial=trial)
            print(
                f"{args.benchmark} · {len(selection):,} trials · {len(obs['frames'])} views · {obs['instruction']}"
            )
        return
    if args.merge is not None:
        if not 1 <= args.merge <= len(selection):
            parser.error("Invalid shard count")
        merge(args, selection, directory)
        return
    try:
        index, count = map(int, args.shard.split("/"))
        if not 0 <= index < count <= len(selection):
            raise ValueError
    except ValueError:
        parser.error("--shard requires K/N with 0 <= K < N <= number of trials")
    directory /= f"shard-{index}-of-{count}"
    asyncio.run(evaluate(args, args.benchmark, selection[index::count], directory))


if __name__ == "__main__":
    main()
