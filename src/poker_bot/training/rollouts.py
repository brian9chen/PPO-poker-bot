# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import torch

from poker_bot.agents import EncodedBatch, PolicyAgent


def generalized_advantages(
    rewards, values, next_values, terminated, truncated, *, gamma=1.0, gae_lambda=0.95,
) -> tuple[np.ndarray, np.ndarray]:
    rewards, values, next_values = (np.asarray(x, dtype=np.float32) for x in (rewards, values, next_values))
    terminated, truncated = (np.asarray(x, dtype=bool) for x in (terminated, truncated))
    if rewards.ndim != 1 or not len(rewards) or any(
        x.shape != rewards.shape for x in (values, next_values, terminated, truncated)
    ):
        raise ValueError("GAE inputs must have the same nonempty vector shape")
    if not all(np.isfinite(x).all() for x in (rewards, values, next_values)):
        raise ValueError("GAE inputs must be finite")
    if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("gamma and gae_lambda must be in [0, 1]")
    advantages = np.empty_like(rewards)
    following = 0.0
    for index in reversed(range(len(rewards))):
        delta = float(rewards[index]) + gamma * (not terminated[index]) * float(next_values[index]) - float(values[index])
        following = delta + gamma * gae_lambda * (not (terminated[index] or truncated[index])) * following
        advantages[index] = following
    return advantages, advantages + values


@dataclass(frozen=True, slots=True)
class RolloutBatch:
    features: np.ndarray
    masks: np.ndarray
    actions: np.ndarray
    old_log_probabilities: np.ndarray
    old_values: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray

    def __len__(self):
        return len(self.actions)


@dataclass(frozen=True, slots=True)
class CollectedRollout:
    batch: RolloutBatch
    outcomes: list[dict]
    truncated_episodes: int
    seconds: float
    timings: dict = field(default_factory=dict)


def _bootstrap(agent, observation):
    features = torch.from_numpy(observation["features"][None]).to(agent.device)
    with torch.inference_mode():
        _, value = agent.model(features)
    return float(value.item())


def collect_rollout(agent: PolicyAgent, envs, target_steps: int, *, gamma=1.0, gae_lambda=0.95,
                    reward_scale=1.0) -> CollectedRollout:
    """Collect complete learner trajectories, draining active hands after the target."""
    if not envs or type(target_steps) is not int or target_steps <= 0:
        raise ValueError("collection needs environments and a positive step target")
    started = perf_counter()
    active, paths, completed, outcomes = {}, {}, [], []
    steps = truncated_count = 0
    inference_seconds = environment_seconds = 0.0

    def reset(index):
        nonlocal environment_seconds
        reset_started = perf_counter()
        observation, info = envs[index].reset()
        environment_seconds += perf_counter() - reset_started
        outcomes.extend(info.get("skipped_hands", []))
        active[index], paths[index] = observation, []

    for index in range(len(envs)):
        reset(index)
    while active:
        indices = list(active)
        encoded = EncodedBatch(
            np.stack([active[index]["features"] for index in indices]),
            np.stack([active[index]["action_mask"] for index in indices]).astype(bool),
        )
        inference_started = perf_counter()
        inference = agent.infer_encoded(encoded)
        inference_seconds += perf_counter() - inference_started
        for row, index in enumerate(indices):
            environment_started = perf_counter()
            observation, reward, terminated, truncated, info = envs[index].step(int(inference.actions[row]))
            environment_seconds += perf_counter() - environment_started
            paths[index].append({
                "features": encoded.features[row].copy(), "masks": encoded.masks[row].copy(),
                "actions": int(inference.actions[row]),
                "old_log_probabilities": float(inference.log_probabilities[row]),
                "old_values": float(inference.values[row]), "rewards": float(reward) * reward_scale,
                "terminated": bool(terminated), "truncated": bool(truncated),
            })
            steps += 1
            if terminated or truncated:
                path = paths[index]
                values = [decision["old_values"] for decision in path]
                bootstrap = 0.0 if terminated else _bootstrap(agent, observation)
                advantages, returns = generalized_advantages(
                    [decision["rewards"] for decision in path], values, values[1:] + [bootstrap],
                    [decision["terminated"] for decision in path], [decision["truncated"] for decision in path],
                    gamma=gamma, gae_lambda=gae_lambda,
                )
                for decision, advantage, target in zip(path, advantages, returns):
                    completed.append({**decision, "advantages": advantage, "returns": target})
                if "hand" in info:
                    outcomes.append(info["hand"])
                truncated_count += int(truncated and not terminated)
                if steps < target_steps:
                    reset(index)
                else:
                    del active[index]
            else:
                active[index] = observation
    dtypes = {"features": np.float32, "masks": bool, "actions": np.int64,
              "terminated": bool, "truncated": bool}
    arrays = {
        name: np.asarray([decision[name] for decision in completed], dtype=dtypes.get(name, np.float32))
        for name in RolloutBatch.__dataclass_fields__
    }
    if any(not np.isfinite(array).all() for array in arrays.values()):
        raise ValueError("rollout contains nonfinite values")
    return CollectedRollout(RolloutBatch(**arrays), outcomes, truncated_count, perf_counter() - started,
                            {"learner_inference_seconds": inference_seconds,
                             "environment_seconds": environment_seconds})
