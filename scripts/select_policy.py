#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Confirm each seed's top two validation checkpoints and export the winner."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import torch

from poker_bot.agents import HeuristicAgent, load_policy
from poker_bot.env import GameConfig
from poker_bot.evaluation import run_match
from poker_bot.training.artifacts import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--hands", type=int, default=10000)
    parser.add_argument("--output-dir", type=Path, default=Path("models/selected"))
    args = parser.parse_args()
    if args.hands < 2 or args.hands % 2:
        parser.error("hands must be positive and even")
    torch.set_num_threads(1)
    results = []
    for run in args.runs:
        config = json.loads((run / "run_config.json").read_text())
        checks = [json.loads(line) for line in (run / "validation.jsonl").read_text().splitlines()]
        checks = {row["update"]: row for row in checks
                  if row["update"] > 0 and (run / f"policy_{row['update']:06d}.pt").exists()}
        ranked = sorted(checks.values(), key=lambda row: (-row["opponents"]["heuristic"]["bb_per_100"], row["update"]))[:2]
        if not ranked:
            raise ValueError(f"no retained validated checkpoint in {run}")
        for check in ranked:
            checkpoint = run / f"policy_{check['update']:06d}.pt"
            report = run_match(load_policy(checkpoint, seed=11_000_001), HeuristicAgent(), hands=args.hands,
                               seed=11_000_000, config=GameConfig(starting_stacks=(2 * config["stack_bb"],) * 2))
            pairs = [sum(row["a_return_bb"] for row in report["hands"][i:i + 2]) / 2 for i in range(0, args.hands, 2)]
            results.append({"checkpoint": str(checkpoint.resolve()), "seed": config["seed"], "update": check["update"],
                            "stack_bb": config["stack_bb"], "hands": args.hands, **report["summary"]["a"],
                            "pair_mean_returns_bb": pairs})
    if len({row["stack_bb"] for row in results}) != 1:
        raise ValueError("cannot rank different stack configurations")
    selected = min(results, key=lambda row: (-row["bb_per_100"], row["update"], row["seed"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "policy.pt"
    shutil.copyfile(selected["checkpoint"], destination)
    atomic_json(args.output_dir / "selection.json", {"purpose": "validation selection, not held-out testing",
                "deal_seed": 11_000_000, "selected": selected,
                "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(), "candidates": results})
    print(json.dumps({"selected": str(destination), "seed": selected["seed"], "update": selected["update"],
                      "validation_bb_per_100": selected["bb_per_100"]}))


if __name__ == "__main__":
    main()
