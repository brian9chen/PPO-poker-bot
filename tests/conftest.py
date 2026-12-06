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
