# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""One-card flush and straight draws from visible cards only."""


def draw_features(hole_cards, board_cards, street):
    if street not in (1, 2):
        return 0.0, 0.0
    cards = hole_cards + board_cards
    suits = [card % 4 for card in cards]
    flush = any(suits.count(suit) == 4 and any(card % 4 == suit for card in hole_cards) for suit in range(4))
    def ranks(group):
        values = {card // 4 + 2 for card in group}
        if 14 in values:
            values.add(1)
        return values
    known, hole, board = ranks(cards), ranks(hole_cards), ranks(board_cards)
    windows = [set(range(low, low + 5)) for low in range(1, 11)]
    if any(window <= known for window in windows):
        outs = set()
    else:
        outs = set()
        for window in windows:
            missing = window - known
            if len(missing) == 1 and window & (hole - board):
                rank = next(iter(missing))
                outs.add(14 if rank == 1 else rank)
    return float(flush), len(outs) / 2.0
