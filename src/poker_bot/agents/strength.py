# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Bounded, deterministic features derived exclusively from visible cards."""
from functools import lru_cache

from pokerkit import Deck, StandardHighHand
from pokerkit.lookups import Label

STRENGTH_NAMES = (
    "hole_high", "hole_low", "pocket_pair", "hole_suited", "hole_gap", "both_broadway",
    "made_high_card", "made_pair", "made_two_pair", "made_trips", "made_straight",
    "made_flush", "made_full_house", "made_quads", "made_straight_flush",
    "made_rank", "river_improves_board", "overpair", "top_pair", "board_paired",
)
_LABELS = (Label.HIGH_CARD, Label.ONE_PAIR, Label.TWO_PAIR, Label.THREE_OF_A_KIND,
           Label.STRAIGHT, Label.FLUSH, Label.FULL_HOUSE, Label.FOUR_OF_A_KIND,
           Label.STRAIGHT_FLUSH)


def strength_features(hole, board):
    return _strength(tuple(sorted(hole)), tuple(sorted(board)))


@lru_cache(maxsize=8192)
def _strength(hole, board):
    low, high = sorted(card // 4 + 2 for card in hole)
    features = [(high - 2) / 12, (low - 2) / 12, float(low == high),
                float(hole[0] % 4 == hole[1] % 4), (high - low) / 12, float(low >= 10)]
    if not board:
        return tuple(features + [0.] * 14)
    hand = StandardHighHand.from_game([Deck.STANDARD[c] for c in hole],
                                     [Deck.STANDARD[c] for c in board])
    features.extend(float(hand.entry.label == label) for label in _LABELS)
    board_ranks = [c // 4 + 2 for c in board]
    improves = False
    if len(board) == 5:
        improves = hand > StandardHighHand([Deck.STANDARD[c] for c in board])
    features.extend((hand.entry.index / 7461, float(improves),
                     float(low == high and high > max(board_ranks)),
                     float(hand.entry.label == Label.ONE_PAIR and max(board_ranks) in (low, high)
                           and board_ranks.count(max(board_ranks)) == 1),
                     float(len(set(board_ranks)) < len(board_ranks))))
    return tuple(features)
