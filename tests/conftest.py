# Generated with OpenAI Codex; see ATTRIBUTION.md.
import pytest
from pokerkit import Card, Deck


@pytest.fixture
def fixed_deck():
    def make(prefix: str):
        cards = tuple(Card.parse(prefix))
        assert len(cards) == len(set(cards))
        return cards + tuple(card for card in Deck.STANDARD if card not in cards)
    return make


@pytest.fixture(scope="session")
def torch_single_threaded():
    import torch
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def force_bot_action(monkeypatch):
    import numpy as np
    from poker_bot.agents import PolicyAgent
    from poker_bot.agents.policy import PolicyBatch

    def force(action):
        def infer(self, observations):
            assert all(observation.legal_action_mask[action] for observation in observations)
            count = len(observations)
            probabilities = np.zeros((count, 9), dtype=np.float32)
            probabilities[:, action] = 1
            return PolicyBatch(probabilities, np.full(count, action), np.zeros(count), np.zeros(count), np.zeros(count))
        monkeypatch.setattr(PolicyAgent, "infer_batch", infer)
    return force
