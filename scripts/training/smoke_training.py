#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Exercise CPU/CUDA self-play, pool eviction, exact CPU resume, and exports."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import torch

from poker_bot.agents import load_policy
from poker_bot.env import PokerEnv
from poker_bot.training import PPOConfig, PPOTrainer, load_training, save_training
from poker_bot.training.artifacts import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    evidence = {}
    for device in ("cpu", "cuda"):
        output = args.output_dir / device
        base = [sys.executable, "scripts/training/train.py", "--config", "configs/ppo_self_play.json", "--device", device,
                "--num-workers", "4", "--num-envs", "16", "--rollout-steps", "1024", "--epochs", "2",
                "--minibatch-size", "256", "--pool-interval", "2", "--pool-size", "3", "--validation-hands", "100",
                "--checkpoint-interval", "2", "--updates", "4", "--validate", "--output-dir", str(output)]
        subprocess.run(base, check=True)
        subprocess.run([sys.executable, "scripts/training/train.py", "--resume", str(output / "training_latest.pt"),
                        "--updates", "8", "--validate"], check=True)
        with load_training(output / "training_latest.pt") as trainer:
            assert trainer.completed_updates == 8
            assert [entry["id"] for entry in trainer.pool.entries] == ["policy_000000", "policy_000006", "policy_000008"]
        agent = load_policy(output / "policy_latest.pt", device="cpu")
        obs = PokerEnv().reset(seed=10).observation
        assert obs.legal_action_mask[agent.act(obs)]
        rows = [json.loads(row) for row in (output / "metrics.jsonl").read_text().splitlines()]
        assert [row["update"] for row in rows] == list(range(1, 9))
        status = json.loads((output / "status.json").read_text())
        assert status["parameter_change_l2_this_invocation"] > 0
        evidence[device] = {"runtime": json.loads((output / "runtime.json").read_text()), "status": status,
                            "last_metrics": rows[-1], "files_bytes": sum(path.stat().st_size for path in output.iterdir())}
    config = PPOConfig(opponent="self_play", num_workers=2, num_envs=4, rollout_steps=64,
                       updates=2, epochs=1, minibatch_size=32, pool_interval=1)
    with PPOTrainer(config) as full:
        full.step()
        expected = full.step()
        with PPOTrainer(replace(config, updates=1)) as split:
            split.step()
            save_training(split, args.output_dir / "exact_resume.pt")
        with load_training(args.output_dir / "exact_resume.pt", updates=2) as resumed:
            actual = resumed.step()
            assert actual["returns"] == expected["returns"]
            assert all(torch.equal(value, resumed.agent.model.state_dict()[name])
                       for name, value in full.agent.model.state_dict().items())
    evidence["exact_cpu_resume"] = True
    atomic_json(args.output_dir / "smoke.json", evidence)
    print(json.dumps({"smoke": "passed", "output": str(args.output_dir)}), flush=True)


if __name__ == "__main__":
    main()
