# Generated with OpenAI Codex; see ATTRIBUTION.md.
import hashlib
import json
import os
from pathlib import Path

from poker_bot.agents import save_policy
from .checkpoints import save_training


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _alias(source, target):
    temporary = target.with_name("." + target.name + ".link")
    temporary.unlink(missing_ok=True)
    os.link(source, temporary)
    os.replace(temporary, target)


def save_generation(trainer, output):
    """Two immutable resume generations; periodic inference exports stay small."""
    update = trainer.completed_updates
    training = output / f"training_{update:06d}.pt"
    policy = output / f"policy_{update:06d}.pt"
    save_training(trainer, training)
    save_policy(trainer.agent, policy)
    _alias(training, output / "training_latest.pt")
    _alias(policy, output / "policy_latest.pt")
    previous = sorted(output.glob("training_[0-9]*.pt"))[:-1]
    if previous:
        _alias(previous[-1], output / "training_previous.pt")
    manifest = {"update": update, "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (training, policy)}}
    atomic_json(output / "artifacts.json", manifest)
    for path in previous[:-1]:
        path.unlink()
    for path in output.glob("policy_[0-9]*.pt"):
        number = int(path.stem.split("_")[1])
        if number not in (0, update) and number % trainer.config.checkpoint_interval:
            path.unlink()
    return manifest


def validate_policy(agent, config, update):
    from poker_bot.agents import HeuristicAgent, RandomAgent
    from poker_bot.agents.checkpoints import _policy_from_payload, _policy_payload
    from poker_bot.env import GameConfig
    from poker_bot.evaluation import run_match
    payload = _policy_payload(agent)
    results = {}
    for index, (name, opponent) in enumerate((("heuristic", HeuristicAgent()), ("random", RandomAgent(10_100_002)))):
        candidate = _policy_from_payload(payload, seed=config.validation_seed + 1 + index)
        report = run_match(candidate, opponent, hands=config.validation_hands, seed=config.validation_seed + index * 100_000,
                           config=GameConfig(starting_stacks=(2 * config.stack_bb,) * 2))
        # Pair-level returns support uncertainty estimates without retaining game states.
        pairs = [sum(row["a_return_bb"] for row in report["hands"][offset:offset + 2]) / 2
                 for offset in range(0, config.validation_hands, 2)]
        results[name] = {**report["summary"]["a"], "pair_mean_returns_bb": pairs}
    return {"update": update, "opponents": results, "seed": config.validation_seed, "stack_bb": config.stack_bb}
