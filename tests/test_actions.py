# Generated with OpenAI Codex; see ATTRIBUTION.md.
import pytest

from poker_bot.env import Action, GameConfig, PokerEnv


def test_preflop_targets_and_deduplication():
    env = PokerEnv()
    env.reset(seed=1)
    legal = env.legal_actions()
    assert legal.pot == 3
    assert legal.call_amount == 1
    assert legal.min_raise_to == 4
    assert legal.max_raise_to == 200
    assert legal.raise_to == (None, None, 4, None, None, 5, 6, 10, 200)
    assert legal.mask == (True, True, True, False, False, True, True, True, True)
    env.step(Action.POT)
    assert env.stacks == (194, 198)
    assert env._history[-1].raise_to == 6
    assert env._history[-1].amount == 5
    assert env.legal_actions().min_raise_to == 10


def test_postflop_small_bets_and_raise_formula():
    env = PokerEnv(GameConfig(small_blind=5, big_blind=10, starting_stacks=(1000, 1000)))
    env.reset(seed=2)
    env.step(Action.CHECK_CALL)
    env.step(Action.CHECK_CALL)
    legal = env.legal_actions()
    assert legal.pot == 20
    assert legal.raise_to == (None, None, 10, None, None, 15, 20, 40, 990)
    assert not legal.mask[Action.FOLD]
    env.step(Action.DOUBLE_POT)
    # Pot 60, call 40: half-pot raise-to = 0 + 40 + .5*(60+40) = 90.
    legal = env.legal_actions()
    assert legal.pot == 60
    assert legal.raise_to[Action.HALF_POT] == 90
    assert legal.raise_to[Action.MIN_RAISE] == 80
    env.step(Action.POT)  # Raise to 140.
    env.step(Action.CHECK_CALL)
    legal = env.legal_actions()
    assert legal.pot == 300
    assert legal.raise_to[Action.QUARTER_POT] == 75
    env.step(Action.QUARTER_POT)
    assert env._history[-1].kind == "bet"
    assert env._history[-1].amount == 75


def test_ceiling_of_fractional_target():
    env = PokerEnv(GameConfig(small_blind=1, big_blind=3, starting_stacks=(100, 100)))
    env.reset(seed=3)
    env.step(Action.CHECK_CALL)
    env.step(Action.CHECK_CALL)
    assert env.legal_actions().raise_to[Action.THREE_QUARTER_POT] == 5  # ceil(6*.75)


def test_short_all_in_does_not_reopen_betting():
    env = PokerEnv(GameConfig(starting_stacks=(200, 8)))
    env.reset(seed=4)
    env.step(Action.POT)  # SB raises from 2 to 6: full raise increment 4.
    legal = env.legal_actions()
    assert legal.min_raise_to == legal.max_raise_to == 8
    assert legal.mask[Action.ALL_IN]
    assert sum(legal.mask[2:]) == 1
    env.step(Action.ALL_IN)  # BB's raise increment 2 is short.
    legal = env.legal_actions()
    assert legal.mask[:2] == (True, True)
    assert not any(legal.mask[2:])
    result = env.step(Action.CHECK_CALL)
    assert result.terminated
    assert len(env._board) == 5
    assert sum(env.stacks) == 208
    assert sum(result.rewards_bb) == 0


@pytest.mark.parametrize("button", [0, 1])
def test_all_in_call_refunds_uncalled_excess(button, fixed_deck):
    env = PokerEnv(GameConfig(starting_stacks=(200, 20)))
    # Seat 0 wins in either position, with aces on a dry board.
    prefix = "KcAcKdAd" if button == 0 else "AcKcAdKd"
    env._reset(button=button, deck=fixed_deck(prefix + "2c3h7s9d2dJh2hQs"))
    if env.player_to_act == 1:
        env.step(Action.CHECK_CALL)
    env.step(Action.ALL_IN)
    legal = env.legal_actions()
    assert legal.call_amount == env.stacks[1]
    assert not legal.mask[Action.ALL_IN]  # This all-in is a call, not a raise.
    result = env.step(Action.CHECK_CALL)
    assert result.terminated
    assert env.stacks == (220, 0)
    assert result.rewards_bb == (10, -10)


def test_fold_after_raise_counts_all_contributions():
    env = PokerEnv()
    env.reset(seed=7)
    env.step(Action.POT)
    result = env.step(Action.FOLD)
    assert result.rewards_bb == (1, -1)
    assert env.stacks == (202, 198)


def test_minimum_reraises_and_all_in_duplicate_priority():
    env = PokerEnv()
    env.reset(seed=6)
    env.step(Action.MIN_RAISE)
    assert env.legal_actions().min_raise_to == 6
    env.step(Action.MIN_RAISE)
    assert env.legal_actions().min_raise_to == 8
    env = PokerEnv(GameConfig(starting_stacks=(4, 4)))
    env.reset(seed=6)
    legal = env.legal_actions()
    assert legal.raise_to[Action.ALL_IN] == 4
    assert not any(legal.mask[2:8])
    env.step(Action.ALL_IN)
    assert not any(env.legal_actions().mask[2:])
    assert env.step(Action.CHECK_CALL).terminated


@pytest.mark.parametrize("button", [0, 1])
def test_unequal_all_in_tie_refunds_excess(button, fixed_deck):
    env = PokerEnv(GameConfig(starting_stacks=(200, 20)))
    env._reset(button=button, deck=fixed_deck("2c3d4h5s6cThJhQh7cKh8cAh"))
    if env.player_to_act == 1:
        env.step(Action.CHECK_CALL)
    env.step(Action.ALL_IN)
    result = env.step(Action.CHECK_CALL)
    assert result.terminated
    assert result.rewards_bb == (0, 0)
    assert env.stacks == (200, 20)


@pytest.mark.parametrize("action", [-1, 9, 100, True, "1", 1.0, None, Action.QUARTER_POT])
def test_illegal_action_preserves_state(action):
    env = PokerEnv()
    env.reset(seed=8)
    before = (env.stacks, env.player_to_act, tuple(env._state.operations), tuple(env._history), tuple(env._deck))
    with pytest.raises(ValueError):
        env.step(action)
    after = (env.stacks, env.player_to_act, tuple(env._state.operations), tuple(env._history), tuple(env._deck))
    assert after == before


def test_fold_when_check_available_and_terminal_mask():
    env = PokerEnv()
    env.reset(seed=9)
    env.step(Action.CHECK_CALL)
    with pytest.raises(ValueError, match="unavailable"):
        env.step(Action.FOLD)
    while not env.terminated:
        env.step(Action.CHECK_CALL)
    assert env.legal_actions().mask == (False,) * 9
    assert env.legal_actions().raise_to == (None,) * 9
