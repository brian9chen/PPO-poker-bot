# Generated with OpenAI Codex; see ATTRIBUTION.md.
import numpy as np
import pytest
import torch

from poker_bot.agents import ActorCritic, ModelConfig, ObservationEncoder, PolicyAgent, masked_distribution
from poker_bot.env import Action, GameConfig, PokerEnv

pytestmark = pytest.mark.usefixtures("torch_single_threaded")


def observations():
    env = PokerEnv()
    first = env.reset(seed=9).observation
    second = env.step(Action.POT).observation
    third = env.step(Action.CHECK_CALL).observation
    return [first, second, third]


def test_shapes_masks_and_scalar_batch_agreement():
    agent = PolicyAgent.untrained(model_seed=5, seed=6, deterministic=True)
    states = observations()
    batched = agent.infer_batch(states)
    assert batched.probabilities.shape == (3, 9)
    assert batched.actions.shape == batched.values.shape == batched.entropy.shape == (3,)
    assert batched.log_probabilities.shape == (3,)
    np.testing.assert_allclose(batched.probabilities.sum(axis=-1), 1, atol=1e-6)
    for index, state in enumerate(states):
        assert np.all(batched.probabilities[index, np.logical_not(state.legal_action_mask)] == 0)
        assert state.legal_action_mask[batched.actions[index]]
        single = agent.infer_batch([state])
        np.testing.assert_allclose(single.probabilities[0], batched.probabilities[index], atol=1e-6)
        np.testing.assert_allclose(single.values[0], batched.values[index], atol=1e-6)
        assert single.actions[0] == batched.actions[index]
    assert np.isfinite(batched.log_probabilities).all()
    assert np.isfinite(batched.entropy).all() and np.isfinite(batched.values).all()


def test_extreme_logits_and_single_legal_action_have_finite_gradients():
    logits = torch.tensor([[1000.0, -1000.0, 0, 1, 2, 3, 4, 5, 6]], requires_grad=True)
    mask = torch.tensor([[False, True, False, False, False, False, False, False, False]])
    distribution = masked_distribution(logits, mask)
    assert distribution.probs.tolist() == [[0, 1, 0, 0, 0, 0, 0, 0, 0]]
    log_prob = distribution.log_prob(torch.tensor([1]))
    assert log_prob.item() == 0
    assert distribution.entropy().item() == 0
    (-log_prob.mean() - distribution.entropy().mean()).backward()
    assert torch.isfinite(logits.grad).all()
    logits = torch.tensor([[1000.0, -1000.0, 0, 1, 2, 3, 4, 5, 6]], requires_grad=True)
    distribution = masked_distribution(logits, torch.ones_like(logits, dtype=torch.bool))
    assert torch.isfinite(distribution.log_prob(torch.tensor([1]))).all()
    distribution.entropy().sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_differentiable_evaluation_matches_inference_without_updating_weights():
    agent = PolicyAgent.untrained(seed=5)
    states = observations()
    inferred = agent.infer_batch(states)
    encoded = agent.encoder.encode_batch(states)
    before = {name: value.clone() for name, value in agent.model.state_dict().items()}
    result = agent.model.evaluate_actions(
        torch.from_numpy(encoded.features), torch.from_numpy(encoded.masks),
        torch.from_numpy(inferred.actions),
    )
    np.testing.assert_allclose(result.log_probabilities.detach(), inferred.log_probabilities, atol=1e-6)
    loss = -result.log_probabilities.mean() + result.values.square().mean() - 0.01 * result.entropy.mean()
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in agent.model.parameters())
    assert any(parameter.grad.abs().sum() > 0 for parameter in agent.model.parameters())
    for name, value in agent.model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_seeded_initialization_and_private_sampling_streams():
    global_state = torch.random.get_rng_state().clone()
    first = PolicyAgent.untrained(seed=22, model_seed=11)
    second = PolicyAgent.untrained(seed=22, model_seed=11)
    torch.testing.assert_close(torch.random.get_rng_state(), global_state, rtol=0, atol=0)
    states = observations()
    for _ in range(5):
        torch.rand(100)
        left, right = first.infer_batch(states), second.infer_batch(states)
        np.testing.assert_array_equal(left.actions, right.actions)
        np.testing.assert_array_equal(left.probabilities, right.probabilities)


def test_deterministic_tie_uses_lowest_legal_id():
    agent = PolicyAgent.untrained(deterministic=True)
    with torch.no_grad():
        for parameter in agent.model.parameters():
            parameter.zero_()
    assert agent.act(observations()[0]) == Action.FOLD


@pytest.mark.parametrize("chips", [200, 400])
def test_untrained_agents_complete_hands(chips):
    env = PokerEnv(GameConfig(starting_stacks=(chips, chips)))
    agent = PolicyAgent.untrained(seed=12)
    for seed in range(20):
        turn = env.reset(seed=seed, button=seed % 2)
        while not turn.terminated:
            action = agent.act(turn.observation)
            assert turn.observation.legal_action_mask[action]
            turn = env.step(action)


@pytest.mark.parametrize("logits,masks", [
    (torch.zeros(1, 9), torch.zeros(1, 9, dtype=torch.bool)),
    (torch.zeros(1, 9), torch.ones(1, 8, dtype=torch.bool)),
    (torch.zeros(1, 9), torch.ones(1, 9)),
    (torch.full((1, 9), float('nan')), torch.ones(1, 9, dtype=torch.bool)),
    (torch.zeros(0, 9), torch.ones(0, 9, dtype=torch.bool)),
])
def test_invalid_distributions(logits, masks):
    with pytest.raises(ValueError):
        masked_distribution(logits, masks)


def test_incompatible_features_views_and_actions_fail():
    agent = PolicyAgent.untrained()
    with pytest.raises(ValueError, match="input_dim"):
        PolicyAgent(ActorCritic(ModelConfig(input_dim=4)))
    with pytest.raises(ValueError, match="features"):
        agent.model(torch.zeros(3, 4))
    with pytest.raises(ValueError, match="empty"):
        agent.infer_batch([])
    env = PokerEnv()
    env.reset(seed=3)
    with pytest.raises(ValueError, match="player to act"):
        agent.act(env.observe(1))
    encoded = ObservationEncoder().encode_batch(observations())
    features, masks = torch.from_numpy(encoded.features), torch.from_numpy(encoded.masks)
    for actions in (torch.tensor([9, 0, 0]), torch.tensor([3, 0, 0]), torch.tensor([0.0, 0, 0])):
        with pytest.raises(ValueError):
            agent.model.evaluate_actions(features, masks, actions)


@pytest.mark.parametrize("kwargs", [
    {"input_dim": 0}, {"hidden_sizes": ()}, {"hidden_sizes": [128, 128]},
    {"hidden_sizes": (True,)}, {"action_dim": 8},
])
def test_invalid_model_config(kwargs):
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)
