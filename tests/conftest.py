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
