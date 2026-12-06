# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import replace

import numpy as np
import pytest
import torch

from poker_bot.agents import load_policy, save_policy
from poker_bot.env import PokerEnv
from poker_bot.training import PPOConfig, PPOTrainer, load_training, save_training

pytestmark = pytest.mark.usefixtures("torch_single_threaded")


def small_config(**changes):
    return PPOConfig(updates=3, num_envs=2, rollout_steps=32, epochs=2, minibatch_size=16, **changes)


def assert_equal_tree(first, second):
    if isinstance(first, torch.Tensor):
        assert torch.equal(first, second)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_equal_tree(first[key], second[key])
    elif isinstance(first, (list, tuple)):
        assert len(first) == len(second)
        for a, b in zip(first, second):
            assert_equal_tree(a, b)
    else:
        assert first == second


@pytest.mark.parametrize("opponent", ["heuristic", "random"])
def test_resume_matches_uninterrupted_training_and_actions(tmp_path, opponent):
    config = small_config(opponent=opponent)
    full = PPOTrainer(config)
    full_metrics = [full.step() for _ in range(3)]
    split = PPOTrainer(replace(config, updates=1))
    split.step()
    path = tmp_path / "training.pt"
    save_training(split, path)
    payload = torch.load(path, weights_only=True)
    assert payload["training_format_version"] == 1
    assert all(value.device.type == "cpu" for value in payload["policy"]["state_dict"].values())
    resumed = load_training(path, updates=3)
    for index in range(1, 3):
        metrics = resumed.step()
        for name, value in metrics.items():
            if not name.endswith(("_seconds", "_mib")) and name != "collection_profile":
                assert value == full_metrics[index][name]
    assert_equal_tree(full.agent.model.state_dict(), resumed.agent.model.state_dict())
    assert_equal_tree(full.optimizer.state_dict(), resumed.optimizer.state_dict())
    assert full.learner_decisions == resumed.learner_decisions
    assert full.completed_hands == resumed.completed_hands
    assert_equal_tree(full.shuffle_rng.get_state(), resumed.shuffle_rng.get_state())
    for a, b in zip(full.envs, resumed.envs):
        assert a.boundary_state() == b.boundary_state()
    observation = PokerEnv().reset(seed=99).observation
    assert_equal_tree(full.agent.infer_batch([observation]).actions.tolist(),
                      resumed.agent.infer_batch([observation]).actions.tolist())
    save_policy(resumed.agent, tmp_path / "policy.pt")
    loaded = load_policy(tmp_path / "policy.pt", deterministic=True)
    np.testing.assert_array_equal(loaded.infer_batch([observation]).probabilities,
                                  resumed.agent.infer_batch([observation]).probabilities)


@pytest.mark.parametrize("changes", [{"seed": 1}, {"num_envs": 3}, {"learning_rate": .01}, {"threads": 2}, {"opponent": "random"}])
def test_resume_rejects_changed_training_settings(tmp_path, changes):
    trainer = PPOTrainer(small_config())
    path = tmp_path / "training.pt"
    save_training(trainer, path)
    with pytest.raises(ValueError, match="incompatible resume"):
        load_training(path, **changes)


@pytest.mark.parametrize("corruption", ["format", "schemas", "optimizer", "rng", "boundaries", "counters", "missing"])
def test_invalid_training_checkpoint(tmp_path, corruption):
    trainer = PPOTrainer(small_config())
    trainer.step()
    path = tmp_path / "training.pt"
    save_training(trainer, path)
    payload = torch.load(path, weights_only=True)
    if corruption == "format":
        payload["training_format_version"] = 99
    elif corruption == "schemas":
        payload["policy"]["schemas"]["encoder"] = 99
    elif corruption == "optimizer":
        next(iter(payload["optimizer"]["state"].values()))["exp_avg"].fill_(float("nan"))
    elif corruption == "rng":
        payload["rng"]["sampling"] = torch.tensor([0])
    elif corruption == "boundaries":
        payload["rng"]["environments"] = []
    elif corruption == "counters":
        payload["counters"]["updates"] = -1
    else:
        del payload["optimizer"]
    torch.save(payload, path)
    with pytest.raises(ValueError):
        load_training(path)


def test_training_save_requires_boundary_and_preserves_previous_on_failure(tmp_path, monkeypatch):
    trainer = PPOTrainer(small_config())
    path = tmp_path / "training.pt"
    save_training(trainer, path)
    original = path.read_bytes()
    trainer.envs[0].reset()
    with pytest.raises(RuntimeError, match="between hands"):
        save_training(trainer, path)
    assert path.read_bytes() == original
    trainer = PPOTrainer(small_config())
    def fail(*args, **kwargs):
        raise OSError("simulated write failure")
    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="simulated"):
        save_training(trainer, path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
