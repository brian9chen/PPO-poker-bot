#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Train custom PPO against a fixed local opponent and save resumable updates."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from poker_bot.agents import save_policy
from poker_bot.training import PPOConfig, PPOTrainer, load_training, save_training


def _prepare_metrics(path, trainer):
    rows = []
    if path.exists():
        lines = path.read_text().splitlines()
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise ValueError("malformed metrics before final log line")
                break
            if row["update"] <= trainer.completed_updates:
                rows.append(row)
    if rows and [row["update"] for row in rows] != list(range(rows[0]["update"], rows[-1]["update"] + 1)):
        raise ValueError("metrics contain missing or repeated updates")
    if trainer.last_metrics is not None and (not rows or rows[-1]["update"] < trainer.completed_updates):
        rows.append(trainer.last_metrics)
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output-dir", type=Path)
    for name in ("updates", "seed", "threads", "num_envs", "rollout_steps", "epochs", "minibatch_size", "stack_bb"):
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    parser.add_argument("--device")
    parser.add_argument("--opponent", choices=("heuristic", "random"))
    args = parser.parse_args()
    overrides = {name: getattr(args, name) for name in PPOConfig.__dataclass_fields__
                 if hasattr(args, name) and getattr(args, name) is not None}
    output = args.output_dir or (args.resume.parent if args.resume else Path("runs/ppo_fixed"))
    try:
        same_run = args.resume and args.resume.resolve() == (output / "training_latest.pt").resolve()
        if output.exists() and any(output.iterdir()) and not same_run:
            raise ValueError("output directory is not empty; choose a new directory or resume its training_latest.pt")
        config = PPOConfig.from_json(args.config) if args.config else None
        torch.set_num_threads(overrides.get("threads", config.threads if config else 1))
        trainer = (load_training(args.resume, config=config, **overrides) if args.resume else
                   PPOTrainer(replace(config or PPOConfig(), **overrides)))
        torch.set_num_threads(trainer.config.threads)
        output.mkdir(parents=True, exist_ok=True)
        (output / "run_config.json").write_text(json.dumps(trainer.config.to_dict(), indent=2, allow_nan=False) + "\n")
        metrics_path = output / "metrics.jsonl"
        _prepare_metrics(metrics_path, trainer)
        while trainer.completed_updates < trainer.config.updates:
            metrics = trainer.step()
            serialized = json.dumps(metrics, allow_nan=False) + "\n"
            save_training(trainer, output / "training_latest.pt")
            save_policy(trainer.agent, output / "policy_latest.pt")
            with metrics_path.open("a") as handle:
                handle.write(serialized)
            print(serialized, end="", flush=True)
        # Also regenerate an export when resuming an already-completed update.
        save_policy(trainer.agent, output / "policy_latest.pt")
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
