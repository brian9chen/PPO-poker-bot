# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import replace

from gymnasium.wrappers import TimeLimit
import numpy as np
import pytest
import torch

from poker_bot.agents import ActionEvaluation, EncodedBatch, PolicyAgent
from poker_bot.env.gymnasium import PokerGymEnv
from poker_bot.training import PPOConfig, collect_rollout, generalized_advantages, ppo_loss, update_ppo

pytestmark = pytest.mark.usefixtures("torch_single_threaded")


def environments(count=2):
    envs = [PokerGymEnv(initial_button=index % 2) for index in range(count)]
    for index, env in enumerate(envs):
        env.np_random = np.random.default_rng(100 + index)
    return envs


def test_gae_terminal_returns_and_hand_boundaries():
    advantages, returns = generalized_advantages(
        [0, 0, 2, -5], [.5, 1, 1.5, 2], [1, 1.5, 999, 999],
        [False, False, True, True], [False] * 4, gae_lambda=1,
    )
    np.testing.assert_allclose(advantages, [1.5, 1, .5, -7])
    np.testing.assert_allclose(returns, [2, 2, 2, -5])


def test_gae_truncation_bootstraps_but_stops_recursion():
    advantages, returns = generalized_advantages(
        [1, 100], [2, 3], [4, 99], [False, True], [True, False], gamma=.5, gae_lambda=1,
    )
    np.testing.assert_allclose(advantages, [1, 97])
    np.testing.assert_allclose(returns, [3, 100])


def test_gae_discount_and_lambda():
    advantages, _ = generalized_advantages([0, 2], [1, 3], [3, 0], [False, True], [False, False],
                                          gamma=.9, gae_lambda=.8)
    np.testing.assert_allclose(advantages, [.98, -1], atol=1e-6)
    with pytest.raises(ValueError, match="finite"):
        generalized_advantages([np.nan], [0], [0], [True], [False])


def test_clipped_objective_by_hand():
    evaluation = ActionEvaluation(torch.log(torch.tensor([1.5, .5])),
                                  torch.tensor([.2, .4]), torch.tensor([1., 3.]))
    loss = ppo_loss(evaluation, torch.zeros(2), torch.tensor([2., -2.]), torch.tensor([0., 1.]), PPOConfig())
    assert loss.policy.item() == pytest.approx(-.4)
    assert loss.value.item() == pytest.approx(1.25)
    assert loss.entropy.item() == pytest.approx(.3)
    assert loss.total.item() == pytest.approx(.222)
    assert loss.clip_fraction.item() == 1
    assert loss.approximate_kl.item() > 0


def test_collection_preserves_masks_and_old_policy_and_drains_hands():
    agent = PolicyAgent.untrained(seed=8)
    envs = environments()
    collected = collect_rollout(agent, envs, 64)
    batch = collected.batch
    assert len(batch) >= 64
    assert batch.masks[np.arange(len(batch)), batch.actions].all()
    evaluated = agent.model.evaluate_actions(torch.from_numpy(batch.features), torch.from_numpy(batch.masks),
                                             torch.from_numpy(batch.actions))
    np.testing.assert_allclose(evaluated.log_probabilities.detach(), batch.old_log_probabilities, atol=1e-6)
    np.testing.assert_allclose(evaluated.values.detach(), batch.old_values, atol=1e-6)
    ratio = np.exp(evaluated.log_probabilities.detach().numpy() - batch.old_log_probabilities)
    np.testing.assert_allclose(ratio, 1, atol=1e-6)
    assert batch.terminated.sum() <= len(collected.outcomes)
    assert not batch.truncated.any()
    assert sum(env.boundary_state()["hand_index"] for env in envs) == len(collected.outcomes)
    stored = batch.features.copy()
    for env in envs:
        env.reset()
    np.testing.assert_array_equal(batch.features, stored)


def test_collection_bootstraps_truncated_observation():
    agent = PolicyAgent.untrained(seed=7)
    with torch.no_grad():
        agent.model.value_head.weight.zero_()
        agent.model.value_head.bias.fill_(2)
    env = TimeLimit(environments(1)[0], max_episode_steps=1)
    collected = collect_rollout(agent, [env], 32, gamma=.5)
    batch = collected.batch
    assert collected.truncated_episodes > 0
    assert np.all(batch.truncated | batch.terminated)
    np.testing.assert_allclose(batch.returns[batch.truncated & ~batch.terminated], 1)
    np.testing.assert_allclose(batch.returns[batch.terminated], batch.rewards[batch.terminated])


def test_ppo_changes_weights_with_finite_clipped_gradients():
    agent = PolicyAgent.untrained()
    batch = collect_rollout(agent, environments(), 64).batch
    config = PPOConfig(epochs=2, minibatch_size=17)
    optimizer = torch.optim.Adam(agent.model.parameters(), lr=config.learning_rate, eps=config.adam_epsilon)
    before = {name: value.clone() for name, value in agent.model.state_dict().items()}
    metrics = update_ppo(agent.model, optimizer, batch, config, torch.Generator().manual_seed(0))
    assert all(np.isfinite(value) for value in metrics.values())
    assert metrics["gradient_norm"] > 0
    assert any(not torch.equal(before[name], value) for name, value in agent.model.state_dict().items())
    norm = torch.cat([parameter.grad.flatten() for parameter in agent.model.parameters()]).norm()
    assert norm <= config.max_grad_norm + 1e-6
    assert not agent.model.training


def test_nonfinite_gradients_fail_before_optimizer_step():
    agent = PolicyAgent.untrained()
    batch = collect_rollout(agent, environments(1), 8).batch
    before = {name: value.clone() for name, value in agent.model.state_dict().items()}
    handle = agent.model.policy_head.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    optimizer = torch.optim.Adam(agent.model.parameters())
    with pytest.raises(RuntimeError, match="non-finite"):
        update_ppo(agent.model, optimizer, batch, PPOConfig(), torch.Generator().manual_seed(0))
    handle.remove()
    assert all(torch.equal(before[name], value) for name, value in agent.model.state_dict().items())


@pytest.mark.parametrize("changes", [
    {"num_envs": 0}, {"seed": -1}, {"updates": True}, {"gamma": 2}, {"gae_lambda": -1},
    {"learning_rate": float("nan")}, {"entropy_coefficient": -1}, {"clip_range": 1}, {"opponent": "self"},
])
def test_invalid_configuration(changes):
    with pytest.raises(ValueError):
        replace(PPOConfig(), **changes)
