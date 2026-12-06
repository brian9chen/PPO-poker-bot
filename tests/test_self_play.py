# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import replace

import numpy as np
import pytest
import torch

from poker_bot.agents import PolicyAgent
from poker_bot.agents.checkpoints import _policy_payload
from poker_bot.training import PPOConfig, PPOTrainer, load_training, save_training
from poker_bot.training.self_play import OpponentPool, OpponentSampler
from poker_bot.env import PokerEnv

pytestmark = pytest.mark.usefixtures("torch_single_threaded")


def configuration(**kwargs):
    return PPOConfig(opponent="self_play", num_envs=4, rollout_steps=48, updates=3,
                     epochs=1, minibatch_size=32, pool_interval=1, pool_size=3, **kwargs)


def test_pool_retains_anchor_and_newest_with_frozen_weights():
    agent = PolicyAgent.untrained()
    pool = OpponentPool(agent, 3)
    initial = {name: value.clone() for name, value in pool.entries[0]["policy"]["state_dict"].items()}
    for update in range(1, 5):
        with torch.no_grad():
            next(agent.model.parameters()).add_(.01)
        pool.promote(agent, update)
        assert len({entry["id"] for entry in pool.entries}) == len(pool.entries)
    assert [entry["id"] for entry in pool.entries] == ["policy_000000", "policy_000003", "policy_000004"]
    assert all(torch.equal(value, pool.entries[0]["policy"]["state_dict"][name]) for name, value in initial.items())
    pool.restore(pool.entries)
    with pytest.raises(ValueError):
        pool.restore(pool.entries * 2)


def test_opponent_sampling_mixture_and_independent_hand_streams():
    pool = OpponentPool(PolicyAgent.untrained(), 3)
    pool.promote(PolicyAgent.untrained(model_seed=1), 1)
    sampler = OpponentSampler()
    sampler.sync(pool.entries)
    for seed in range(1000):
        sampler(seed)
    assert 150 < sampler.counts["heuristic"] < 250
    assert 330 < sampler.counts["policy_000001"] < 470
    assert 330 < sampler.counts["policy_000000"] < 470
    observation = PokerEnv().reset(seed=10).observation
    seeds = [seed for seed in range(100) if sampler(seed).opponent_id != "heuristic"]
    a = sampler(seeds[0])
    first = [a.act(observation) for _ in range(5)]
    a, b = sampler(seeds[0]), sampler(seeds[1])
    interleaved = []
    for _ in range(5):
        interleaved.append(a.act(observation))
        b.act(observation)
    assert first == interleaved


@pytest.mark.parametrize("workers", [1, 2])
def test_self_play_exact_cpu_resume_and_learner_accounting(tmp_path, workers):
    config = configuration(num_workers=workers)
    with PPOTrainer(config) as full:
        full_rows = [full.step() for _ in range(3)]
        with PPOTrainer(replace(config, updates=1)) as split:
            split.step()
            save_training(split, tmp_path / "training.pt")
        with load_training(tmp_path / "training.pt", updates=3) as resumed:
            assert torch.load(tmp_path / "training.pt", weights_only=True)["training_format_version"] == 2
            for row in full_rows[1:]:
                actual = resumed.step()
                for name in ("learner_decisions", "total_completed_hands", "returns", "by_position", "pool_ids",
                             "policy_loss", "value_loss", "entropy", "approximate_kl", "gradient_norm"):
                    assert actual[name] == row[name]
                assert sum(actual["collection_profile"]["opponent_counts"].values()) == actual["completed_hands"]
            assert all(torch.equal(value, resumed.agent.model.state_dict()[name])
                       for name, value in full.agent.model.state_dict().items())
            assert resumed.learner_decisions >= 3 * config.rollout_steps
            assert len(resumed.pool.entries) == config.pool_size


def test_worker_failure_closes_all_children():
    with PPOTrainer(configuration(num_workers=2)) as trainer:
        policy = _policy_payload(trainer.agent)
        policy["state_dict"]["bad"] = torch.zeros(1)
        with pytest.raises(RuntimeError, match="worker failed"):
            trainer.collector.collect(policy, trainer.pool.entries)
        assert not trainer.collector.children


def test_parallel_rollout_uses_collection_policy_only():
    with PPOTrainer(configuration(num_workers=2)) as trainer:
        collected = trainer.collector.collect(_policy_payload(trainer.agent), trainer.pool.entries)
        batch = collected.batch
        evaluation = trainer.agent.model.evaluate_actions(torch.from_numpy(batch.features), torch.from_numpy(batch.masks),
                                                          torch.from_numpy(batch.actions))
        np.testing.assert_allclose(evaluation.log_probabilities.detach(), batch.old_log_probabilities, atol=1e-6)
        assert batch.masks[np.arange(len(batch)), batch.actions].all()
        assert batch.terminated.sum() <= len(collected.outcomes)
        assert not batch.truncated.any()


def test_kl_guard_limits_optimization():
    with PPOTrainer(replace(configuration(), epochs=10, learning_rate=.05, target_kl=.0001)) as trainer:
        metrics = trainer.step()
        assert metrics["kl_early_stopped"]
        assert metrics["minibatches"] < 10 * int(np.ceil(metrics["learner_decisions"] / 32))


@pytest.mark.parametrize("changes", [{"num_workers": 3}, {"pool_size": 1}, {"target_kl": 0}, {"validation_hands": 3}])
def test_invalid_parallel_configuration(changes):
    with pytest.raises(ValueError):
        replace(configuration(), **changes)


@pytest.mark.parametrize("group", ["/slurm/job_123/step_0/task_0",
                                    "/system.slice/slurmstepd.scope/opaque-id/step_0/user/task_0"])
def test_memory_accounting_finds_whole_job_for_both_slurm_layouts(monkeypatch, group):
    from pathlib import Path
    from poker_bot.training import parallel
    monkeypatch.setattr(parallel.sys, "platform", "linux")
    job = "/slurm/job_123" if "job_123" in group else "/system.slice/slurmstepd.scope/opaque-id"
    files = {"/proc/self/cgroup": "0::" + group,
             "/sys/fs/cgroup" + job + "/memory.current": str(8 * 1024**2),
             "/sys/fs/cgroup" + job + "/memory.peak": str(10 * 1024**2)}
    monkeypatch.setattr(Path, "read_text", lambda path: files[str(path)])
    assert parallel.job_memory_mib() == {"job_memory_current_mib": 8, "job_memory_peak_mib": 10}
