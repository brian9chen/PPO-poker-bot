# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
import pickle
import platform

import torch

from poker_bot.agents.checkpoints import _atomic_save, _policy_from_payload, _policy_payload

from .config import PPOConfig
from .trainer import PPOTrainer

TRAINING_CHECKPOINT_VERSION = 1


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu_tree(item) for item in value)
    return value


def _validate_optimizer(optimizer):
    for parameter, state in optimizer.state.items():
        for name, value in state.items():
            if isinstance(value, torch.Tensor):
                if not torch.isfinite(value).all():
                    raise ValueError("optimizer contains nonfinite state")
                if name in ("exp_avg", "exp_avg_sq") and value.shape != parameter.shape:
                    raise ValueError("optimizer state shape does not match model")


def save_training(trainer: PPOTrainer, path: str | Path) -> None:
    boundaries = [env.boundary_state() for env in trainer.envs]
    _validate_optimizer(trainer.optimizer)
    payload = {
        "training_format_version": TRAINING_CHECKPOINT_VERSION,
        "policy": _policy_payload(trainer.agent), "config": trainer.config.to_dict(),
        "optimizer": _cpu_tree(trainer.optimizer.state_dict()),
        "counters": {"updates": trainer.completed_updates, "learner_decisions": trainer.learner_decisions,
                     "hands": trainer.completed_hands},
        "rng": {
            "sampling": trainer.agent._rng.get_state().clone(),
            "shuffle": trainer.shuffle_rng.get_state().clone(), "torch_cpu": torch.get_rng_state().clone(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
            "environments": boundaries,
        },
        "runtime": {"python": platform.python_version(), "threads": torch.get_num_threads(),
                    "library_versions": {name: version(name) for name in ("torch", "numpy", "pokerkit", "gymnasium")}},
        "last_metrics": trainer.last_metrics,
    }
    _atomic_save(_cpu_tree(payload), path)


def load_training(path: str | Path, *, config: PPOConfig | None = None, **overrides) -> PPOTrainer:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError, ValueError) as error:
        raise ValueError(f"cannot read training checkpoint {path}: {error}") from error
    if (
        not isinstance(payload, dict) or type(payload.get("training_format_version")) is not int
        or payload["training_format_version"] != TRAINING_CHECKPOINT_VERSION
    ):
        raise ValueError("unsupported or missing training checkpoint format")
    try:
        saved = PPOConfig(**payload["config"])
        resolved = replace(config or saved, **overrides)
        incompatible = [name for name, value in saved.to_dict().items()
                        if name not in ("updates", "device") and resolved.to_dict()[name] != value]
        if incompatible:
            raise ValueError(f"incompatible resume settings: {', '.join(incompatible)}")
        counters = payload["counters"]
        if any(type(counters[key]) is not int or counters[key] < 0 for key in ("updates", "learner_decisions", "hands")):
            raise ValueError("invalid training counters")
        if resolved.updates < counters["updates"]:
            raise ValueError("target updates cannot be below completed updates")
        rng = payload["rng"]
        if len(rng["environments"]) != resolved.num_envs:
            raise ValueError("environment count does not match configuration")
        agent = _policy_from_payload(payload["policy"], seed=resolved.seed, device=resolved.device)
        trainer = PPOTrainer(resolved, agent=agent)
        trainer.optimizer.load_state_dict(payload["optimizer"])
        _validate_optimizer(trainer.optimizer)
        for env, state in zip(trainer.envs, rng["environments"]):
            env.restore_boundary(state)
        trainer.completed_updates, trainer.learner_decisions, trainer.completed_hands = (
            counters[key] for key in ("updates", "learner_decisions", "hands")
        )
        trainer.last_metrics = payload["last_metrics"]
        if counters["updates"] and (
            not isinstance(trainer.last_metrics, dict) or trainer.last_metrics.get("update") != counters["updates"]
        ):
            raise ValueError("last metrics do not match checkpoint counters")
        # Restore generators after construction/loading, which may initialize libraries.
        trainer.agent._rng.set_state(rng["sampling"])
        trainer.shuffle_rng.set_state(rng["shuffle"])
        torch.set_rng_state(rng["torch_cpu"])
        if trainer.agent.device.type == "cuda" and rng["torch_cuda"]:
            torch.cuda.set_rng_state_all(rng["torch_cuda"])
        return trainer
    except (KeyError, TypeError, RuntimeError, AttributeError) as error:
        raise ValueError(f"malformed training checkpoint: {error}") from error
