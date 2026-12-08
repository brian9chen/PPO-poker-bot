#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Compare on-policy actor/critic gradient contributions before clipping."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from poker_bot.agents import EncoderConfig, PolicyAgent, load_policy
from poker_bot.agents.network import ModelConfig
from poker_bot.env import GameConfig
from poker_bot.env.gymnasium import PokerGymEnv
from poker_bot.training import PPOConfig, collect_rollout, ppo_loss
from poker_bot.training.ppo import gradient_diagnostics
from poker_bot.training.artifacts import atomic_json


def measure(agent, config):
    envs = [PokerGymEnv(GameConfig(starting_stacks=(400,400)), opponent=op,
        encoder=agent.encoder, initial_button=i % 2) for i,op in enumerate(("random", "heuristic") * 4)]
    for i, env in enumerate(envs):
        env.np_random = np.random.default_rng(90_000_000 + i)
    batch = collect_rollout(agent, envs, 4096, gae_lambda=config.gae_lambda, reward_scale=config.reward_scale).batch
    t = {k: torch.from_numpy(getattr(batch,k)) for k in ("features", "masks", "actions", "advantages", "returns", "old_log_probabilities")}
    advantages = t["advantages"]
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    ev = agent.model.evaluate_actions(t["features"], t["masks"], t["actions"])
    loss = ppo_loss(ev, t["old_log_probabilities"], advantages, t["returns"], config)
    return {"samples": len(batch), "model": asdict(agent.model.config), "reward_scale": config.reward_scale,
            "gae_lambda": config.gae_lambda, "entropy_coefficient": config.entropy_coefficient,
            "value_loss": float(loss.value.detach()), "entropy": float(loss.entropy.detach()),
            **gradient_diagnostics(agent.model, loss, config)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("models/trained_policy.pt"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    old = load_policy(args.checkpoint, seed=42)
    config = PPOConfig.from_json("configs/ppo_recovery.json")
    agent = PolicyAgent.untrained(seed=42, model_seed=42,
        encoder_config=EncoderConfig(draw_features=True, strength_features=True),
        model_config=ModelConfig(input_dim=410, separate_value_network=True))
    report = {"purpose": "Each model measured on its own on-policy rollout; not a performance comparison",
        "legacy_checkpoint": old.checkpoint, "environment_seeds": "90000000 through 90000007",
        "legacy": measure(old, PPOConfig()), "recovery_initialization": measure(agent, config)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
