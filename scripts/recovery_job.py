#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Run a fresh recovery pilot, with an optional supervised start and resume smoke."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from poker_bot.training.artifacts import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--bootstrap", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--updates", type=int, default=100)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    commands = []
    def run(arguments):
        commands.append([sys.executable, *map(str, arguments)])
        subprocess.run(commands[-1], check=True)
    init = []
    if args.bootstrap:
        bootstrap = args.output_dir / "bootstrap"
        run(["scripts/bootstrap_policy.py", "--output-dir", bootstrap, "--workers", args.num_workers,
             "--seed", args.seed, "--device", args.device])
        init = ["--init-policy", bootstrap / "policy.pt"]
        run(["scripts/policy_health.py", bootstrap / "policy.pt", "--output", bootstrap / "health.json"])
    training = args.output_dir / "training"
    run(["scripts/train.py", "--config", "configs/ppo_recovery.json", "--output-dir", training,
         "--seed", args.seed, "--num-workers", args.num_workers, "--device", args.device,
         "--updates", min(2, args.updates), "--validate", *init])
    rows = [json.loads(line) for line in (training / "metrics.jsonl").read_text().splitlines()]
    if any(row["critic_to_actor_trunk_gradient_norm"] != 0 for row in rows):
        raise RuntimeError("critic gradients reached the actor")
    if args.updates > 2:
        run(["scripts/train.py", "--resume", training / "training_latest.pt", "--updates", args.updates,
             "--device", args.device, "--validate"])
    run(["scripts/policy_health.py", training / "policy_latest.pt", "--output", training / "health.json"])
    atomic_json(args.output_dir / "recovery.json", {"bootstrap": args.bootstrap, "seed": args.seed,
        "updates": args.updates, "commands": commands, "original_policy_in_pool": False})


if __name__ == "__main__":
    main()
