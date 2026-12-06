# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import dataclass
from time import perf_counter

import torch

from poker_bot.agents import ActionEvaluation, ActorCritic

from .config import PPOConfig
from .rollouts import RolloutBatch


@dataclass(frozen=True, slots=True)
class PPOLoss:
    total: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor
    entropy: torch.Tensor
    approximate_kl: torch.Tensor
    clip_fraction: torch.Tensor


def ppo_loss(evaluation: ActionEvaluation, old_log_probabilities, advantages, returns, config: PPOConfig) -> PPOLoss:
    log_ratio = evaluation.log_probabilities - old_log_probabilities
    ratio = log_ratio.exp()
    policy = -torch.minimum(
        ratio * advantages, ratio.clamp(1 - config.clip_range, 1 + config.clip_range) * advantages,
    ).mean()
    value = 0.5 * (evaluation.values - returns).square().mean()
    entropy = evaluation.entropy.mean()
    total = policy + config.value_coefficient * value - config.entropy_coefficient * entropy
    with torch.no_grad():
        approximate_kl = (torch.expm1(log_ratio) - log_ratio).mean()
        clip_fraction = ((ratio - 1).abs() > config.clip_range).float().mean()
    return PPOLoss(total, policy, value, entropy, approximate_kl, clip_fraction)


def update_ppo(
    model: ActorCritic, optimizer: torch.optim.Optimizer, batch: RolloutBatch,
    config: PPOConfig, shuffle_rng: torch.Generator,
) -> dict:
    started = perf_counter()
    if len(batch) == 0:
        raise ValueError("cannot update from an empty rollout")
    device = next(model.parameters()).device
    tensors = {name: torch.from_numpy(getattr(batch, name)).to(device) for name in (
        "features", "masks", "actions", "old_log_probabilities", "advantages", "returns",
    )}
    advantages = tensors["advantages"]
    tensors["advantages"] = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    totals = {name: 0.0 for name in ("policy_loss", "value_loss", "entropy", "approximate_kl", "clip_fraction", "gradient_norm")}
    samples = minibatches = 0
    model.train()
    for _ in range(config.epochs):
        order = torch.randperm(len(batch), generator=shuffle_rng)
        for offset in range(0, len(batch), config.minibatch_size):
            indices = order[offset:offset + config.minibatch_size].to(device)
            evaluation = model.evaluate_actions(tensors["features"][indices], tensors["masks"][indices], tensors["actions"][indices])
            loss = ppo_loss(evaluation, tensors["old_log_probabilities"][indices],
                            tensors["advantages"][indices], tensors["returns"][indices], config)
            if not all(torch.isfinite(getattr(loss, name)).all() for name in PPOLoss.__dataclass_fields__):
                raise ValueError("PPO loss or metrics are nonfinite")
            optimizer.zero_grad(set_to_none=True)
            loss.total.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            count = len(indices)
            for name, value in zip(totals, (loss.policy, loss.value, loss.entropy,
                                           loss.approximate_kl, loss.clip_fraction, norm)):
                totals[name] += float(value.detach().item()) * count
            samples += count
            minibatches += 1
    model.eval()
    return {**{name: total / samples for name, total in totals.items()},
            "minibatches": minibatches, "update_seconds": perf_counter() - started}
