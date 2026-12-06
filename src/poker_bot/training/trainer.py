# Generated with OpenAI Codex; see ATTRIBUTION.md.
import numpy as np
import torch

from poker_bot.agents import PolicyAgent
from poker_bot.env import GameConfig
from poker_bot.env.gymnasium import PokerGymEnv

from .config import PPOConfig
from .ppo import update_ppo
from .rollouts import collect_rollout


def _return_summary(outcomes):
    total = sum(row["return_bb"] for row in outcomes)
    count = len(outcomes)
    return {"hands": count, "total_bb": total,
            "mean_bb": total / count if count else 0.0,
            "bb_per_100": 100 * total / count if count else 0.0}


class PPOTrainer:
    def __init__(self, config: PPOConfig, *, agent: PolicyAgent | None = None):
        self.config = config
        self.agent = agent or PolicyAgent.untrained(seed=config.seed, model_seed=config.seed, device=config.device)
        if self.agent.deterministic or self.agent.device != torch.device(config.device):
            raise ValueError("training requires a stochastic agent on the configured device")
        self.optimizer = torch.optim.Adam(self.agent.model.parameters(), lr=config.learning_rate, eps=config.adam_epsilon)
        self.shuffle_rng = torch.Generator(device="cpu").manual_seed(config.seed ^ 0x5EED)
        game = GameConfig(starting_stacks=(2 * config.stack_bb,) * 2)
        seeds = np.random.SeedSequence(config.seed).spawn(config.num_envs)
        self.envs = []
        for index, seed in enumerate(seeds):
            env = PokerGymEnv(game, opponent=config.opponent, encoder=self.agent.encoder, initial_button=index % 2)
            env.np_random = np.random.default_rng(seed)
            self.envs.append(env)
        self.completed_updates = self.learner_decisions = self.completed_hands = 0
        self.last_metrics = None

    def step(self) -> dict:
        if self.completed_updates >= self.config.updates:
            raise RuntimeError("target update count has already been reached")
        rollout = collect_rollout(self.agent, self.envs, self.config.rollout_steps,
                                  gamma=self.config.gamma, gae_lambda=self.config.gae_lambda)
        metrics = update_ppo(self.agent.model, self.optimizer, rollout.batch, self.config, self.shuffle_rng)
        self.completed_updates += 1
        self.learner_decisions += len(rollout.batch)
        self.completed_hands += len(rollout.outcomes)
        self.last_metrics = {
            "update": self.completed_updates, "learner_decisions": len(rollout.batch),
            "total_learner_decisions": self.learner_decisions,
            "completed_hands": len(rollout.outcomes), "total_completed_hands": self.completed_hands,
            "truncated_episodes": rollout.truncated_episodes, "returns": _return_summary(rollout.outcomes),
            "by_position": {
                position: _return_summary([row for row in rollout.outcomes if row["position"] == position])
                for position in ("button", "big_blind")
            }, "collection_seconds": rollout.seconds, **metrics,
        }
        return self.last_metrics
