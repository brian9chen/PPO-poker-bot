#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Time full environment decisions; optionally profile a separate untimed pass."""
import argparse
import cProfile
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from random import Random
import statistics
import subprocess
import time

from poker_bot.env import Action, GameConfig, PokerEnv


def run_workload(hands: int, stack_bb: int, seed: int, workload: str) -> dict:
    env = PokerEnv(GameConfig(starting_stacks=(stack_bb * 2, stack_bb * 2)))
    sampler = Random(seed)
    decisions = 0
    return_checksum = 0.0
    start = time.perf_counter()
    for hand in range(hands):
        turn = env.reset(seed=seed + hand, button=hand % 2)
        while not turn.terminated:
            if workload == "check_call":
                action = Action.CHECK_CALL
            else:
                action = sampler.choice([
                    index for index, allowed in enumerate(turn.observation.legal_action_mask) if allowed
                ])
            turn = env.step(action)
            decisions += 1
        return_checksum += turn.rewards_bb[0]
    elapsed = time.perf_counter() - start
    return {
        "hands": hands, "decisions": decisions, "elapsed_seconds": elapsed,
        "hands_per_second": hands / elapsed,
        "decisions_per_second": decisions / elapsed,
        "seat_0_return_checksum_bb": return_checksum,
    }


def hardware() -> dict:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False
        )
        if result.returncode == 0:
            cpu = result.stdout.strip()
    return {
        "platform": platform.platform(), "machine": platform.machine(),
        "cpu_model": cpu, "logical_cpus": os.cpu_count(),
    }


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hands", type=positive_int, default=2000, help="measured hands per trial/case")
    parser.add_argument("--warmup", type=int, default=100, help="untimed warm-up hands per case")
    parser.add_argument("--trials", type=positive_int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stack-bb", type=positive_int, nargs="+", default=[100, 200])
    parser.add_argument("--workload", choices=("random", "check_call", "all"), default="all")
    parser.add_argument("--output", type=Path, help="also save the JSON report")
    parser.add_argument("--profile", type=Path, help="save cProfile data from a separate pass")
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    workloads = ["random", "check_call"] if args.workload == "all" else [args.workload]
    cases = [(stack, workload) for stack in args.stack_bb for workload in workloads]
    report = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "pokerkit": version("pokerkit"),
        "hardware": hardware(), "seed": args.seed, "small_blind": 1, "big_blind": 2,
        "warmup_hands_per_case": args.warmup, "timing_includes_profiling": False,
        "results": [],
    }
    for stack, workload in cases:
        if args.warmup:
            run_workload(args.warmup, stack, args.seed, workload)
        trials = [run_workload(args.hands, stack, args.seed, workload) for _ in range(args.trials)]
        report["results"].append({
            "stack_bb": stack, "workload": workload, "trials": trials,
            "median_hands_per_second": statistics.median(trial["hands_per_second"] for trial in trials),
            "median_decisions_per_second": statistics.median(trial["decisions_per_second"] for trial in trials),
        })
    if args.profile:
        args.profile.parent.mkdir(parents=True, exist_ok=True)
        profiler = cProfile.Profile()
        for stack, workload in cases:
            profiler.runcall(run_workload, args.hands, stack, args.seed, workload)
        profiler.dump_stats(str(args.profile))
        report["profile"] = {
            "path": str(args.profile), "hands_per_case": args.hands,
            "cases": len(cases), "separate_from_timing": True,
        }
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
