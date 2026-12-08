# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import replace

import numpy as np
from pokerkit import Card, Deck
import pytest
import torch

from poker_bot.agents import EncoderConfig, ObservationEncoder, PolicyAgent, load_policy, save_policy
from poker_bot.agents.network import ModelConfig
from poker_bot.agents.strength import strength_features
from poker_bot.env import PokerEnv
from poker_bot.env.gymnasium import PokerGymEnv
from poker_bot.training import PPOConfig, PPOTrainer, collect_rollout, load_training, save_training
from poker_bot.training.self_play import OpponentPool, OpponentSampler

pytestmark = pytest.mark.usefixtures("torch_single_threaded")
IDS = {c: i for i, c in enumerate(Deck.STANDARD)}


def cards(text):
    return tuple(IDS[c] for c in Card.parse(text))


def test_strength_features_order_private_strength_and_board_only():
    pair = strength_features(cards("AsAh"), ())
    assert pair[:3] == (1., 1., 1.)
    assert pair[6:] == (0.,) * 14
    top = strength_features(cards("AcQd"), cards("Qh7c2d"))
    assert top[7] == top[18] == 1
    strong = strength_features(cards("QsQd"), cards("Qh7c2d"))
    assert strong[9] == 1 and strong[15] > top[15]
    board = strength_features(cards("3c4d"), cards("ThJhQhKhAh"))
    assert board[14] == board[15] == 1 and board[16] == 0
    improved = strength_features(cards("AsAd"), cards("Ac7d2s5h9c"))
    assert improved[16] == 1
    assert strength_features(cards("QdQs"), cards("2d7cQh")) == strong


def test_new_encoder_keeps_draw_prefix_and_round_trips(tmp_path):
    o = replace(PokerEnv().reset(seed=1).observation, hole_cards=cards("AhKh"),
                board_cards=cards("Qh7h2c"), street=1)
    before = ObservationEncoder(EncoderConfig(draw_features=True))
    encoder = ObservationEncoder(EncoderConfig(draw_features=True, strength_features=True))
    assert encoder.input_dim == 410 and encoder.schema_version == 3
    np.testing.assert_array_equal(before.encode_batch([o]).features, encoder.encode_batch([o]).features[:, :390])
    agent = PolicyAgent.untrained(encoder_config=encoder.config,
        model_config=ModelConfig(input_dim=410, separate_value_network=True))
    save_policy(agent, tmp_path / "policy.pt")
    loaded = load_policy(tmp_path / "policy.pt")
    np.testing.assert_array_equal(agent.infer_batch([o]).probabilities, loaded.infer_batch([o]).probabilities)


def test_critic_cannot_change_actor_and_rewards_are_consistent():
    a = PolicyAgent.untrained(model_config=ModelConfig(separate_value_network=True))
    o = PokerEnv().reset(seed=2).observation
    logits, values = a.model(torch.from_numpy(a.encoder.encode_batch([o]).features))
    gradients = torch.autograd.grad(values.sum(), a.model.actor_parameters(), allow_unused=True)
    assert all(g is None for g in gradients)
    def collect(scale):
        agent = PolicyAgent.untrained(seed=7, model_seed=7)
        env = PokerGymEnv()
        env.np_random = np.random.default_rng(11)
        return collect_rollout(agent, [env], 40, gae_lambda=1, reward_scale=scale)
    before, after = collect(1), collect(.01)
    np.testing.assert_allclose(after.batch.rewards, before.batch.rewards * .01, atol=1e-7)
    np.testing.assert_allclose(after.batch.returns, before.batch.returns * .01, atol=1e-6)
    assert before.outcomes == after.outcomes


def test_recovery_mixture_and_baseline_random_generators():
    pool = OpponentPool(PolicyAgent.untrained(), 3)
    sampler = OpponentSampler("recovery")
    sampler.sync(pool.entries)
    observation = PokerEnv().reset(seed=2).observation
    for seed in range(1000):
        assert observation.legal_action_mask[sampler(seed).act(observation)]
    assert 250 < sampler.counts["heuristic"] < 350
    assert 200 < sampler.counts["random"] < 300
    assert 200 < sampler.counts["loose"] < 300
    assert set(sampler.counts) == {"heuristic", "random", "loose", "policy_000000"}


def test_recovery_exact_resume_and_critic_isolation(tmp_path):
    config = PPOConfig(updates=2, opponent="self_play", opponent_mix="recovery", num_envs=4,
        rollout_steps=48, epochs=1, minibatch_size=32, draw_features=True, strength_features=True,
        separate_value_network=True, reward_scale=.01, pool_interval=1, entropy_by_type=True)
    with PPOTrainer(config) as full:
        first = full.step()
        assert first["critic_to_actor_trunk_gradient_norm"] == 0
        save_training(full, tmp_path / "training.pt")
        second = full.step()
        with load_training(tmp_path / "training.pt") as resumed:
            row = resumed.step()
            for key in ("returns", "policy_loss", "value_loss", "entropy", "actor_gradient_norm", "critic_gradient_norm"):
                assert row[key] == second[key]
            assert all(torch.equal(v, resumed.agent.model.state_dict()[k]) for k,v in full.agent.model.state_dict().items())


def test_type_entropy_does_not_reward_extra_raise_sizes():
    import math
    from poker_bot.training import ppo_loss
    agent = PolicyAgent.untrained()
    with torch.no_grad():
        agent.model.policy_head.weight.zero_()
        agent.model.policy_head.bias.zero_()
        agent.model.policy_head.bias[:2].fill_(math.log(7))
    x = torch.zeros(1, 388)
    full = agent.model.evaluate_actions(x, torch.ones(1,9,dtype=torch.bool), torch.tensor([1]))
    assert full.type_entropy.item() == pytest.approx(math.log(3))
    assert full.entropy.item() > full.type_entropy.item()
    with torch.no_grad():
        agent.model.policy_head.bias.zero_()
    mask = torch.tensor([[True,True,True,False,False,False,False,False,False]])
    reduced = agent.model.evaluate_actions(x, mask, torch.tensor([1]))
    assert reduced.type_entropy.item() == pytest.approx(math.log(3))
    mask[:,2] = False
    binary = agent.model.evaluate_actions(x, mask, torch.tensor([1]))
    assert binary.type_entropy.item() == pytest.approx(math.log(2))
    loss = ppo_loss(binary, binary.log_probabilities.detach(), torch.ones(1), torch.zeros(1),
                    PPOConfig(entropy_by_type=True))
    loss.total.backward()
    assert all(torch.isfinite(p.grad).all() for p in agent.model.parameters())


def test_serving_default_uses_recovery_checkpoint_and_completes_hand():
    import json
    from pathlib import Path
    from fastapi.testclient import TestClient
    from poker_bot.api.app import create_app
    from poker_bot.api.settings import Settings
    settings = Settings()
    assert settings.model_path == Path("models/recovery_policy.pt")
    expected = json.loads(Path("models/recovery_policy.json").read_text())["sha256"]
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get("/healthz").json()["model_sha256"] == expected
        assert app.state.sessions.policy.encoder.input_dim == 410
        view = client.post("/sessions").json()
        for _ in range(100):
            if view["terminated"]:
                break
            response = client.post(f"/sessions/{view['session_id']}/actions",
                json={"action_id": 1, "expected_revision": view["revision"]})
            assert response.status_code == 200
            view = response.json()
        assert view["terminated"] and sum(view["outcome"]["rewards_bb"]) == 0
        assert view["bot_decisions"] is not None


@pytest.mark.parametrize("changes", [{"reward_scale": 0}, {"reward_scale": float("nan")},
    {"strength_features": 1}, {"separate_value_network": 1}, {"opponent_mix": "invalid"}])
def test_recovery_invalid_config(changes):
    with pytest.raises(ValueError):
        replace(PPOConfig(), **changes)
