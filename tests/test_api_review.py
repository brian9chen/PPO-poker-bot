# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from poker_bot.agents import PolicyAgent, load_policy
from poker_bot.api.sessions import SessionStore

CHECKPOINT = Path(__file__).resolve().parents[1] / "models/trained_policy.pt"


def test_review_records_the_sampled_distribution_once_and_preserves_rng(torch_single_threaded, monkeypatch):
    policy = load_policy(CHECKPOINT)
    original = PolicyAgent.infer_batch
    recorded = []

    def infer(self, observations):
        before = self._rng.get_state().clone()
        result = original(self, observations)
        twin = PolicyAgent(self.model, self.encoder)
        twin._rng.set_state(before)
        reference = original(twin, observations)
        np.testing.assert_array_equal(result.actions, reference.actions)
        assert torch.equal(self._rng.get_state(), twin._rng.get_state())
        recorded.append((observations[0], result))
        return result

    monkeypatch.setattr(PolicyAgent, "infer_batch", infer)
    store = SessionStore(policy, seed_factory=lambda: 42)
    view = store.create()
    assert view.bot_decisions is None
    for _ in range(100):
        if view.terminated:
            break
        assert asdict(store.get(view.session_id))["bot_decisions"] is None
        view = store.act(view.session_id, 1, view.revision)
    assert view.terminated and recorded
    assert len(view.bot_decisions) == len(recorded)
    for decision, (observation, result) in zip(view.bot_decisions, recorded, strict=True):
        assert decision.history_index == len(observation.history)
        assert decision.street == observation.street
        assert decision.chosen_action_id == result.actions[0]
        assert view.history[decision.history_index].player == 1
        assert sum(option.probability for option in decision.actions) == pytest.approx(1)
        assert {option.action_id for option in decision.actions} == {i for i, legal in enumerate(observation.legal_action_mask) if legal}
        for option in decision.actions:
            assert option.probability == float(result.probabilities[0, option.action_id])
            assert option.raise_to == observation.raise_to[option.action_id]
    assert store.get(view.session_id) == view
    next_hand = store.new_hand(view.session_id, view.revision)
    assert next_hand.bot_decisions is None
    assert all(item.history_index < len(next_hand.history) for item in store._sessions[view.session_id].bot_decisions)


def test_no_bot_decisions_and_fold_review(torch_single_threaded, force_bot_action):
    store = SessionStore(load_policy(CHECKPOINT))
    view = store.create()
    final = store.act(view.session_id, 0, view.revision)
    assert final.bot_decisions == () and len(final.bot_cards) == 2
    force_bot_action(0)
    view = store.create()
    final = store.act(view.session_id, 6, view.revision)
    assert len(final.bot_cards) == 2 and final.outcome.reason == "fold"
    assert len(final.bot_decisions) == 1 and final.bot_decisions[0].chosen_action_id == 0
    assert set(asdict(final.bot_decisions[0])) == {"history_index", "street", "chosen_action_id", "actions"}


def test_multiple_streets_and_refresh_review(torch_single_threaded, force_bot_action):
    force_bot_action(1)
    store = SessionStore(load_policy(CHECKPOINT))
    view = store.create()
    while not view.terminated:
        assert view.bot_decisions is None
        view = store.act(view.session_id, 1, view.revision)
    assert {decision.street for decision in view.bot_decisions} == {0, 1, 2, 3}
    assert len(view.bot_decisions) == 4
    assert store.get(view.session_id).bot_decisions == view.bot_decisions
