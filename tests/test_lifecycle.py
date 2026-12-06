# Generated with OpenAI Codex; see ATTRIBUTION.md.
import pytest

from poker_bot.env import Action, GameConfig, PokerEnv


@pytest.mark.parametrize("button", [0, 1])
@pytest.mark.parametrize("chips", [200, 400])
def test_blinds_and_turn_order(button, chips):
    env = PokerEnv(GameConfig(starting_stacks=(chips, chips)))
    result = env.reset(seed=7, button=button)
    assert result.player_to_act == button
    assert result.rewards_bb == (0, 0)
    assert env.stacks[button] == chips - 1
    assert env.stacks[1 - button] == chips - 2
    env.step(Action.CHECK_CALL)
    assert env.player_to_act == 1 - button
    env.step(Action.CHECK_CALL)
    for street in range(1, 4):
        assert env._street == street
        assert env.player_to_act == 1 - button
        env.step(Action.CHECK_CALL)
        assert env.player_to_act == button
        result = env.step(Action.CHECK_CALL)
    assert result.terminated
    assert result.player_to_act is None
    assert sum(env.stacks) == chips * 2
    assert sum(result.rewards_bb) == 0


@pytest.mark.parametrize("button", [0, 1])
def test_blind_fold_reward_and_terminal_step(button):
    env = PokerEnv()
    env.reset(seed=1, button=button)
    result = env.step(Action.FOLD)
    assert result.terminated
    assert result.rewards_bb[button] == -0.5
    assert result.rewards_bb[1 - button] == 0.5
    assert env.stacks[button] == 199
    assert env.stacks[1 - button] == 201
    with pytest.raises(RuntimeError, match="terminated"):
        env.step(Action.CHECK_CALL)


def test_known_showdown_and_tie(fixed_deck):
    env = PokerEnv()
    # Hole cards alternate BB, SB; remaining cards are burn/flop/burn/turn/burn/river.
    env._reset(deck=fixed_deck("AcKcAdKd2c3h7s9d2dJh2hQs"))
    while not env.terminated:
        result = env.step(Action.CHECK_CALL)
    assert result.rewards_bb == (-1, 1)  # BB's aces win the four-chip pot.
    assert env.hand_outcome().reason == "showdown"
    assert env.hand_outcome().last_action_street == 3
    env._reset(deck=fixed_deck("2c3d4h5s6cThJhQh7cKh8cAh"))
    while not env.terminated:
        result = env.step(Action.CHECK_CALL)
    assert result.rewards_bb == (0, 0)
    assert env.stacks == (200, 200)


def test_terminal_record_is_unavailable_during_play_and_tracks_all_in_street():
    env = PokerEnv()
    env.reset(seed=3)
    with pytest.raises(RuntimeError, match="only after termination"):
        env.hand_outcome()
    env.step(Action.ALL_IN)
    env.step(Action.CHECK_CALL)
    outcome = env.hand_outcome()
    assert outcome.reason == "showdown"
    assert outcome.last_action_street == 0
    assert len(outcome.board_cards) == 5
    env.reset(seed=3)
    env.step(Action.FOLD)
    assert env.hand_outcome().reason == "fold"
    assert env.hand_outcome().board_cards == ()


def test_seeded_deals_and_automatic_blind_all_in():
    first, second = PokerEnv(), PokerEnv()
    first.reset(seed=18)
    second.reset(seed=18)
    assert first._hole_cards == second._hole_cards
    env = PokerEnv(GameConfig(starting_stacks=(1, 1)))
    result = env.reset(seed=8)
    assert result.terminated
    assert len(env._board) == 5
    assert sum(env.stacks) == 2
    assert sum(result.rewards_bb) == 0


@pytest.mark.parametrize("kwargs", [
    {"small_blind": 0}, {"big_blind": 1}, {"big_blind": 2.0},
    {"starting_stacks": (0, 10)}, {"starting_stacks": [10, 10]},
    {"starting_stacks": (10,)}, {"starting_stacks": (True, 10)},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        GameConfig(**kwargs)


def test_lifecycle_errors():
    env = PokerEnv()
    with pytest.raises(RuntimeError, match="reset"):
        env.step(Action.CHECK_CALL)
    with pytest.raises(ValueError, match="button"):
        env.reset(button=2)
    with pytest.raises(ValueError, match="deck"):
        env._reset(deck=())
