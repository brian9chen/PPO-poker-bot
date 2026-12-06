# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import FrozenInstanceError, asdict
import math

import pytest
from pokerkit import Card, Deck

from poker_bot.env import Action, GameConfig, PokerEnv


@pytest.mark.parametrize("street", range(4))
@pytest.mark.parametrize("button", [0, 1])
def test_hidden_cards_and_future_deck_do_not_change_observation(street, button, fixed_deck):
    cards = fixed_deck("AcKcAdKd2c3h7s9d2dJh2hQs")
    first, changed_holes, changed_future = PokerEnv(), PokerEnv(), PokerEnv()
    first._reset(button=button, deck=cards)
    for _ in range(street * 2):
        first.step(Action.CHECK_CALL)
    player = first.player_to_act
    opponent_engine_index = first._seat_to_engine[1 - player]
    hidden = list(cards)
    for index, tail in zip((opponent_engine_index, opponent_engine_index + 2), (-1, -2)):
        hidden[index], hidden[tail] = hidden[tail], hidden[index]
    future = list(cards)
    first_future = (4, 8, 10, 12)[street]
    future[first_future:] = reversed(future[first_future:])
    changed_holes._reset(button=button, deck=tuple(hidden))
    changed_future._reset(button=button, deck=tuple(future))
    for _ in range(street * 2):
        changed_holes.step(Action.CHECK_CALL)
        changed_future.step(Action.CHECK_CALL)
    assert first._hole_cards[1 - player] != changed_holes._hole_cards[1 - player]
    assert first.observe(player) == changed_holes.observe(player) == changed_future.observe(player)


def test_card_encoding_and_public_history(fixed_deck):
    env = PokerEnv()
    result = env._reset(deck=fixed_deck("AcKcAdKd2c3h7s9d2dJh2hQs"))
    observation = result.observation
    assert observation.player == observation.player_to_act == observation.button == 0
    assert observation.hole_cards == (44, 45)  # Kc, Kd; ranks 2..A, suits c,d,h,s.
    assert observation.board_cards == ()
    assert observation.stacks == (199, 198)
    assert observation.bets == (1, 2)
    assert observation.call_amount == 1
    assert observation.pot_odds == 0.25
    assert observation.effective_stack == 199
    assert observation.stack_to_pot_ratio == 199 / 3
    assert [(item.player, item.kind, item.amount) for item in observation.history] == [
        (1, "blind", 2), (0, "blind", 1)
    ]
    env.step(Action.POT)
    env.step(Action.CHECK_CALL)
    flop = env.observe(1)
    assert flop.street == 1
    assert flop.board_cards == tuple(list(Deck.STANDARD).index(card) for card in Card.parse("3h7s9d"))
    assert [(item.kind, item.amount, item.raise_to) for item in flop.history[2:]] == [
        ("raise", 5, 6), ("call", 4, None)
    ]
    assert len(observation.history) == 2  # Earlier snapshots don't change.
    with pytest.raises(FrozenInstanceError):
        observation.pot = 100


def test_nonactor_and_terminal_views_keep_own_cards(fixed_deck):
    env = PokerEnv()
    initial = env._reset(deck=fixed_deck("AcKcAdKd2c3h7s9d2dJh2hQs"))
    other = env.observe(1)
    assert not any(other.legal_action_mask)
    assert other.min_raise_to is other.max_raise_to is None
    assert other.hole_cards == (48, 49)
    result = env.step(Action.FOLD)
    assert result.observation is None
    for player in (0, 1):
        observation = env.observe(player)
        assert observation.terminated
        assert observation.player_to_act is None
        assert not any(observation.legal_action_mask)
        assert observation.raise_to == (None,) * 9
        assert len(observation.hole_cards) == 2  # PokerKit may have mucked these.
        assert observation.pot == observation.contestable_pot == 0
        assert observation.pot_odds == observation.stack_to_pot_ratio == 0
    assert env.observe(0).hole_cards == initial.observation.hole_cards


def test_pot_odds_exclude_uncallable_overbet():
    env = PokerEnv(GameConfig(starting_stacks=(200, 20)))
    env.reset(seed=3)
    env.step(Action.ALL_IN)
    observation = env.observe(1)
    assert observation.pot == 202
    assert observation.contestable_pot == 22
    assert observation.call_amount == 18
    assert observation.pot_odds == 18 / 40
    assert observation.effective_stack == 18


def test_observation_serializes_only_player_information():
    env = PokerEnv()
    env.reset(seed=19)
    payload = asdict(env.observe(0))
    assert not {"deck", "seed", "rng", "state", "opponent_cards", "burn_cards"} & payload.keys()
    assert all(isinstance(card, int) and 0 <= card < 52 for card in payload["hole_cards"])
    for name in ("pot_odds", "stack_to_pot_ratio"):
        assert math.isfinite(payload[name])
    for invalid in (None, -1, 2, True, "0"):
        with pytest.raises(ValueError, match="player_id"):
            env.observe(invalid)
