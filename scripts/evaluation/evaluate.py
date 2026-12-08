#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Run seeded, paired-seat matches without training a policy."""
import argparse
import json
from pathlib import Path

import torch

from poker_bot.agents import HeuristicAgent, PolicyAgent, RandomAgent, load_policy
from poker_bot.env import GameConfig
from poker_bot.evaluation import run_match


def build_agent(kind, seed, checkpoint, args):
    if kind == "random":
        return RandomAgent(seed)
    if kind == "heuristic":
        return HeuristicAgent()
    if checkpoint:
        return load_policy(checkpoint, seed=seed, deterministic=args.deterministic, device=args.device)
    return PolicyAgent.untrained(
        seed=seed, model_seed=args.model_seed, deterministic=args.deterministic, device=args.device
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-a", choices=("random", "heuristic", "neural"), default="heuristic")
    parser.add_argument("--agent-b", choices=("random", "heuristic", "neural"), default="random")
    parser.add_argument("--checkpoint-a", type=Path)
    parser.add_argument("--checkpoint-b", type=Path)
    parser.add_argument("--hands", type=int, default=1000)
    parser.add_argument("--stack-bb", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--record-actions", action="store_true", help="retain terminal cards and decision traces for analysis")
    args = parser.parse_args()
    if args.hands <= 0 or args.hands % 2 or args.stack_bb <= 0 or args.threads <= 0:
        parser.error("hands must be positive/even; stack-bb and threads must be positive")
    for label in ("a", "b"):
        if getattr(args, f"checkpoint_{label}") and getattr(args, f"agent_{label}") != "neural":
            parser.error(f"--checkpoint-{label} requires --agent-{label} neural")
    torch.set_num_threads(args.threads)
    try:
        first = build_agent(args.agent_a, args.seed + 1, args.checkpoint_a, args)
        second = build_agent(args.agent_b, args.seed + 2, args.checkpoint_b, args)
        report = run_match(first, second, hands=args.hands, seed=args.seed,
                           config=GameConfig(starting_stacks=(2 * args.stack_bb, 2 * args.stack_bb)),
                           record_actions=args.record_actions)
    except (ValueError, RuntimeError, AssertionError) as error:
        parser.error(str(error))
    report["command_settings"] = {
        "threads": args.threads,
        "neural_without_checkpoint": "untrained initialization; no training updates performed",
    }
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
