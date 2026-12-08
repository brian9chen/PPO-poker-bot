#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Run a fresh recovery pilot, with an optional supervised start and resume smoke."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

from poker_bot.training.artifacts import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    initialization = p.add_mutually_exclusive_group()
    initialization.add_argument("--bootstrap", action="store_true")
    initialization.add_argument("--init-policy", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--updates", type=int, default=100)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--config", type=Path, default=Path("configs/ppo_recovery.json"))
    p.add_argument("--grouped-prior", action="store_true")
    args = p.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (7, 5) else "cpu"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    commands = []
    def run(arguments):
        commands.append([sys.executable, *map(str, arguments)])
        subprocess.run(commands[-1], check=True)
    init = ["--init-policy", args.init_policy] if args.init_policy else []
    if args.bootstrap:
        bootstrap = args.output_dir / "bootstrap"
        run(["scripts/training/bootstrap_policy.py", "--output-dir", bootstrap, "--workers", args.num_workers,
             "--seed", args.seed, "--device", args.device, *(["--grouped-prior"] if args.grouped_prior else [])])
        init = ["--init-policy", bootstrap / "policy.pt"]
        run(["scripts/evaluation/policy_health.py", bootstrap / "policy.pt", "--output", bootstrap / "health.json"])
    training = args.output_dir / "training"
    run(["scripts/training/train.py", "--config", args.config, "--output-dir", training,
         "--seed", args.seed, "--num-workers", args.num_workers, "--device", args.device,
         "--updates", min(2, args.updates), "--validate", *init])
    rows = [json.loads(line) for line in (training / "metrics.jsonl").read_text().splitlines()]
    if any(row["critic_to_actor_trunk_gradient_norm"] != 0 for row in rows):
        raise RuntimeError("critic gradients reached the actor")
    if args.updates > 2:
        run(["scripts/training/train.py", "--resume", training / "training_latest.pt", "--updates", args.updates,
             "--device", args.device, "--validate"])
    run(["scripts/evaluation/policy_health.py", training / "policy_latest.pt", "--output", training / "health.json"])
    atomic_json(args.output_dir / "recovery.json", {"bootstrap": args.bootstrap, "seed": args.seed,
        "updates": args.updates, "commands": commands,
        "init_policy": str(args.init_policy) if args.init_policy else None})


if __name__ == "__main__":
    main()
