#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Measure raw network forward and complete encoding/inference on saved observations."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
from random import Random
import statistics
import time

import torch

from poker_bot.evaluation.runtime import hardware
from poker_bot.agents import PolicyAgent, load_policy
from poker_bot.env import GameConfig, PokerEnv


def collect_observations(count, seed, stack_bb):
    env, sampler = PokerEnv(GameConfig(starting_stacks=(2 * stack_bb,) * 2)), Random(seed)
    states = []
    hand = 0
    while len(states) < count:
        turn = env.reset(seed=seed + hand, button=hand % 2)
        while not turn.terminated and len(states) < count:
            states.append(turn.observation)
            action = sampler.choice([index for index, legal in enumerate(turn.observation.legal_action_mask) if legal])
            turn = env.step(action)
        hand += 1
    return states


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def timed(call, iterations, batch_size, device):
    synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(iterations):
            call()
    synchronize(device)
    elapsed = time.perf_counter() - start
    return {
        "iterations": iterations, "elapsed_seconds": elapsed,
        "milliseconds_per_batch": 1000 * elapsed / iterations,
        "states_per_second": batch_size * iterations / elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32, 128])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--stack-bb", type=int, default=200)
    args = parser.parse_args()
    if min(args.iterations, args.trials, args.threads, args.stack_bb, *args.batch_sizes) <= 0 or args.warmup < 0:
        parser.error("iterations, trials, threads and batch sizes must be positive; warmup must be nonnegative")
    torch.set_num_threads(args.threads)
    try:
        agent = (load_policy(args.checkpoint, seed=args.seed + 1, device=args.device) if args.checkpoint
                 else PolicyAgent.untrained(model_seed=args.seed, seed=args.seed + 1, device=args.device))
    except (ValueError, RuntimeError, AssertionError) as error:
        parser.error(str(error))
    states = collect_observations(max(args.batch_sizes), args.seed, args.stack_bb)
    report = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware(), "python": platform.python_version(),
        "library_versions": {name: version(name) for name in ("torch", "numpy", "pokerkit")},
        "device": str(agent.device), "threads": args.threads, "seed": args.seed,
        "observation_workload": "random legal play", "stack_bb": args.stack_bb,
        "model": agent.metadata, "parameters": sum(parameter.numel() for parameter in agent.model.parameters()),
        "warmup_iterations_per_case": args.warmup, "results": [],
    }
    for batch_size in args.batch_sizes:
        batch = states[:batch_size]
        encoded = agent.encoder.encode_batch(batch)
        features = torch.from_numpy(encoded.features).to(agent.device)
        for mode, call in (
            ("forward_only", lambda: agent.model(features)),
            ("encode_and_infer", lambda: agent.infer_batch(batch)),
        ):
            with torch.inference_mode():
                for _ in range(args.warmup):
                    call()
            trials = [timed(call, args.iterations, batch_size, agent.device) for _ in range(args.trials)]
            report['results'].append({
                "batch_size": batch_size, "mode": mode, "trials": trials,
                "median_milliseconds_per_batch": statistics.median(trial['milliseconds_per_batch'] for trial in trials),
                "median_states_per_second": statistics.median(trial['states_per_second'] for trial in trials),
            })
    output = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    print(output, end='')


if __name__ == '__main__':
    main()
