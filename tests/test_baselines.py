# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import replace

import pytest
from pokerkit import Card, Deck

from poker_bot.agents import HeuristicAgent, RandomAgent
from poker_bot.env import Action, GameConfig, PokerEnv


def ids(cards):
    return tuple(list(Deck.STANDARD).index(card) for card in Card.parse(cards))


@pytest.mark.parametrize("cards,tier", [
    ("TcTd", 2), ("AcQd", 2), ("AcKd", 2), ("9c9h", 1), ("Ac2h", 1),
    ("KcJd", 1), ("7s6s", 1), ("6s5s", 0), ("7s5s", 0), ("8c3d", 0),
])
def test_preflop_strength_and_actions(cards, tier):
    env = PokerEnv()
    observation = replace(env.reset(seed=1).observation, hole_cards=ids(cards))
    agent = HeuristicAgent()
    assert agent.strength(observation) == tier
    expected = {2: Action.POT, 1: Action.MIN_RAISE, 0: Action.FOLD}[tier]
    assert agent.act(observation) == expected


def test_position_and_pot_odds():
    env = PokerEnv()
    first = env.reset(seed=3).observation
    agent = HeuristicAgent()
    suited_king = replace(first, hole_cards=ids("Kc3c"))
    assert agent.strength(suited_king) == 1
    assert agent.strength(replace(suited_king, button=1)) == 0
    env.step(Action.POT)
    facing_raise = replace(env.observe(1), hole_cards=ids("9c9h"))
    assert agent.act(facing_raise) == Action.FOLD
    assert agent.act(replace(facing_raise, pot_odds=0.25)) == Action.CHECK_CALL


@pytest.mark.parametrize("hole,board,tier", [
    ("AcKd", "2c7h9s", 0), ("AcAd", "2c7h9s", 1),
    ("AcAd", "2c2h9s", 2), ("AcKc", "QcJcTc", 2),
])
def test_postflop_visible_hand_tiers(hole, board, tier):
    env = PokerEnv()
    env.reset(seed=8)
    env.step(Action.CHECK_CALL)
    observation = env.step(Action.CHECK_CALL).observation
    observation = replace(observation, hole_cards=ids(hole), board_cards=ids(board))
    agent = HeuristicAgent()
    assert agent.strength(observation) == tier
    assert agent.act(observation) == (Action.POT if tier == 2 else Action.CHECK_CALL)


def test_raise_fallbacks_and_all_in_calls():
    agent = HeuristicAgent()
    env = PokerEnv(GameConfig(starting_stacks=(4, 4)))
    premium = replace(env.reset(seed=9).observation, hole_cards=ids("AcAd"))
    assert agent.act(premium) == Action.ALL_IN
    env.step(Action.ALL_IN)
    premium = replace(env.observe(1), hole_cards=ids("KcKd"))
    assert agent.act(premium) == Action.CHECK_CALL
    env = PokerEnv()
    env.reset(seed=2)
    env.step(Action.ALL_IN)
    premium = replace(env.observe(1), hole_cards=ids("AcAd"))
    assert premium.pot_odds > 0.25
    assert agent.act(premium) == Action.CHECK_CALL


def test_random_agents_have_private_reproducible_streams():
    first, second, unrelated = RandomAgent(19), RandomAgent(19), RandomAgent(92)
    observation = PokerEnv().reset(seed=3).observation
    samples = []
    for _ in range(200):
        unrelated.act(observation)
        samples.append(first.act(observation))
        assert samples[-1] == second.act(observation)
    assert set(samples) == {index for index, legal in enumerate(observation.legal_action_mask) if legal}


@pytest.mark.parametrize("agent", [RandomAgent(1), HeuristicAgent()])
def test_rejects_nonactor_and_terminal_views(agent):
    env = PokerEnv()
    env.reset(seed=2)
    with pytest.raises(ValueError, match="player to act"):
        agent.act(env.observe(1))
    env.step(Action.FOLD)
    with pytest.raises(ValueError, match="player to act"):
        agent.act(env.observe(0))


@pytest.mark.parametrize("chips", [200, 400])
def test_baselines_complete_legal_hands(chips):
    env = PokerEnv(GameConfig(starting_stacks=(chips, chips)))
    agents = (RandomAgent(33), HeuristicAgent())
    for seed in range(50):
        turn = env.reset(seed=seed, button=seed % 2)
        while not turn.terminated:
            action = agents[turn.player_to_act].act(turn.observation)
            assert turn.observation.legal_action_mask[action]
            turn = env.step(action)
        assert sum(env.stacks) == 2 * chips
