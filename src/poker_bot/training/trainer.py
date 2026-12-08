# Generated with OpenAI Codex; see ATTRIBUTION.md.
import numpy as np
import torch
from time import perf_counter

from poker_bot.agents import EncoderConfig, PolicyAgent
from poker_bot.agents.network import ModelConfig
from poker_bot.agents.encoding import ObservationEncoder
from poker_bot.env import GameConfig
from poker_bot.env.gymnasium import PokerGymEnv

from .config import PPOConfig
from .ppo import update_ppo
from .rollouts import collect_rollout
from .parallel import ParallelCollector, peak_rss_mib, job_memory_mib
from .self_play import OpponentPool
from poker_bot.agents.checkpoints import _policy_payload


def _return_summary(outcomes):
    total = sum(row["return_bb"] for row in outcomes)
    count = len(outcomes)
    return {"hands": count, "total_bb": total,
            "mean_bb": total / count if count else 0.0,
            "bb_per_100": 100 * total / count if count else 0.0}


class PPOTrainer:
    def __init__(self, config: PPOConfig, *, agent: PolicyAgent | None = None):
        self.config = config
        encoder_config = EncoderConfig(draw_features=config.draw_features, strength_features=config.strength_features)
        self.agent = agent or PolicyAgent.untrained(seed=config.seed, model_seed=config.seed, device=config.device,
            encoder_config=encoder_config, model_config=ModelConfig(input_dim=ObservationEncoder(encoder_config).input_dim,
                separate_value_network=config.separate_value_network))
        if self.agent.encoder.config != encoder_config:
            raise ValueError("policy features do not match training configuration")
        if self.agent.model.config.separate_value_network != config.separate_value_network:
            raise ValueError("policy value network does not match training configuration")
        if self.agent.deterministic or self.agent.device != torch.device(config.device):
            raise ValueError("training requires a stochastic agent on the configured device")
        self.optimizer = torch.optim.Adam(self.agent.model.parameters(), lr=config.learning_rate, eps=config.adam_epsilon)
        self.shuffle_rng = torch.Generator(device="cpu").manual_seed(config.seed ^ 0x5EED)
        self.pool = OpponentPool(self.agent, config.pool_size) if config.opponent == "self_play" else None
        self.collector = ParallelCollector(config) if config.opponent == "self_play" or config.num_workers > 1 else None
        game = GameConfig(starting_stacks=(2 * config.stack_bb,) * 2)
        seeds = np.random.SeedSequence(config.seed).spawn(config.num_envs)
        self.envs = []
        for index, seed in enumerate(seeds if self.collector is None else []):
            env = PokerGymEnv(game, opponent=config.opponent, encoder=self.agent.encoder, initial_button=index % 2)
            env.np_random = np.random.default_rng(seed)
            self.envs.append(env)
        self.completed_updates = self.learner_decisions = self.completed_hands = 0
        self.last_metrics = None

    def step(self) -> dict:
        started = perf_counter()
        if self.completed_updates >= self.config.updates:
            raise RuntimeError("target update count has already been reached")
        rollout = (self.collector.collect(_policy_payload(self.agent), self.pool.entries if self.pool else [])
                   if self.collector else collect_rollout(self.agent, self.envs, self.config.rollout_steps,
                                                         gamma=self.config.gamma, gae_lambda=self.config.gae_lambda,
                                                         reward_scale=self.config.reward_scale))
        metrics = update_ppo(self.agent.model, self.optimizer, rollout.batch, self.config, self.shuffle_rng)
        self.completed_updates += 1
        self.learner_decisions += len(rollout.batch)
        self.completed_hands += len(rollout.outcomes)
        if self.pool and self.completed_updates % self.config.pool_interval == 0:
            self.pool.promote(self.agent, self.completed_updates)
        self.last_metrics = {
            "update": self.completed_updates, "learner_decisions": len(rollout.batch),
            "total_learner_decisions": self.learner_decisions,
            "completed_hands": len(rollout.outcomes), "total_completed_hands": self.completed_hands,
            "truncated_episodes": rollout.truncated_episodes, "returns": _return_summary(rollout.outcomes),
            "by_position": {
                position: _return_summary([row for row in rollout.outcomes if row["position"] == position])
                for position in ("button", "big_blind")
            }, "collection_seconds": rollout.seconds, **metrics,
            "collection_profile": rollout.timings,
            "pool_ids": [entry["id"] for entry in self.pool.entries] if self.pool else [],
            "coordinator_peak_rss_mib": peak_rss_mib(),
            **job_memory_mib(),
            "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated(self.agent.device) / 1024**2 if self.agent.device.type == "cuda" else 0.0,
            "rollout_bytes": sum(getattr(rollout.batch, name).nbytes for name in rollout.batch.__dataclass_fields__),
            "step_seconds": perf_counter() - started,
        }
        return self.last_metrics

    def close(self):
        if self.collector:
            self.collector.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
