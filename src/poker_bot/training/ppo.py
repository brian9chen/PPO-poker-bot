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
    action_entropy: torch.Tensor


def ppo_loss(evaluation: ActionEvaluation, old_log_probabilities, advantages, returns, config: PPOConfig) -> PPOLoss:
    log_ratio = evaluation.log_probabilities - old_log_probabilities
    ratio = log_ratio.exp()
    policy = -torch.minimum(
        ratio * advantages, ratio.clamp(1 - config.clip_range, 1 + config.clip_range) * advantages,
    ).mean()
    value = 0.5 * (evaluation.values - returns).square().mean()
    if config.entropy_by_type and evaluation.type_entropy is None:
        raise ValueError("action-type entropy requires grouped action probabilities")
    entropy = (evaluation.type_entropy if config.entropy_by_type else evaluation.entropy).mean()
    total = policy + config.value_coefficient * value - config.entropy_coefficient * entropy
    with torch.no_grad():
        approximate_kl = (torch.expm1(log_ratio) - log_ratio).mean()
        clip_fraction = ((ratio - 1).abs() > config.clip_range).float().mean()
    return PPOLoss(total, policy, value, entropy, approximate_kl, clip_fraction, evaluation.entropy.mean())


def gradient_diagnostics(model, loss, config):
    """Measure loss contributions before clipping, on one minibatch per update."""
    def norm(objective, parameters):
        gradients = torch.autograd.grad(objective, parameters, retain_graph=True, allow_unused=True)
        return sum((g.detach().square().sum() for g in gradients if g is not None),
                   torch.zeros((), device=loss.total.device)).sqrt()
    actor = norm(loss.policy - config.entropy_coefficient * loss.entropy, model.actor_parameters())
    critic = norm(config.value_coefficient * loss.value, model.critic_parameters())
    shared_actor = norm(loss.policy - config.entropy_coefficient * loss.entropy, tuple(model.trunk.parameters()))
    shared_critic = norm(config.value_coefficient * loss.value, tuple(model.trunk.parameters()))
    return {"actor_gradient_norm": float(actor), "critic_gradient_norm": float(critic),
            "actor_trunk_gradient_norm": float(shared_actor),
            "critic_to_actor_trunk_gradient_norm": float(shared_critic),
            "critic_actor_trunk_gradient_ratio": float(shared_critic / shared_actor.clamp_min(1e-12))}


def update_ppo(
    model: ActorCritic, optimizer: torch.optim.Optimizer, batch: RolloutBatch,
    config: PPOConfig, shuffle_rng: torch.Generator,
) -> dict:
    if len(batch) == 0:
        raise ValueError("cannot update from an empty rollout")
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = perf_counter()
    tensors = {name: torch.from_numpy(getattr(batch, name)).to(device) for name in (
        "features", "masks", "actions", "old_log_probabilities", "advantages", "returns",
    )}
    advantages = tensors["advantages"]
    tensors["advantages"] = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    totals = {name: 0.0 for name in ("policy_loss", "value_loss", "entropy", "approximate_kl", "clip_fraction", "gradient_norm", "total_loss", "action_entropy")}
    samples = minibatches = 0
    early_stopped = False
    diagnostics = None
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
            if config.target_kl is not None and float(loss.approximate_kl.detach()) > 1.5 * config.target_kl:
                early_stopped = True
                break
            if diagnostics is None:
                diagnostics = gradient_diagnostics(model, loss, config)
            optimizer.zero_grad(set_to_none=True)
            loss.total.backward()
            if model.config.separate_value_network:
                actor_norm = torch.nn.utils.clip_grad_norm_(model.actor_parameters(), config.max_grad_norm,
                                                           error_if_nonfinite=True)
                critic_norm = torch.nn.utils.clip_grad_norm_(model.critic_parameters(), config.max_grad_norm,
                                                            error_if_nonfinite=True)
                norm = torch.sqrt(actor_norm.square() + critic_norm.square())
            else:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            count = len(indices)
            values = torch.stack([value.detach() for value in (
                loss.policy, loss.value, loss.entropy, loss.approximate_kl, loss.clip_fraction, norm, loss.total,
                loss.action_entropy)]).cpu().tolist()
            for name, value in zip(totals, values):
                totals[name] += value * count
            samples += count
            minibatches += 1
        if early_stopped:
            break
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if not samples:
        raise ValueError("policy changed before PPO optimization; check rollout policy synchronization")
    return {**{name: total / samples for name, total in totals.items()},
            **diagnostics,
            "minibatches": minibatches, "kl_early_stopped": early_stopped,
            "update_seconds": perf_counter() - started}
