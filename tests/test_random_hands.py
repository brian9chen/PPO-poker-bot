# Generated with OpenAI Codex; see ATTRIBUTION.md.
from random import Random

import pytest

from poker_bot.env import Action, GameConfig, PokerEnv


@pytest.mark.parametrize("chips", [200, 400])
@pytest.mark.parametrize("button", [0, 1])
def test_seeded_random_legal_hands(chips, button):
    env = PokerEnv(GameConfig(starting_stacks=(chips, chips)))
    sampler = Random(10000 + chips + button)
    for seed in range(250):
        result = env.reset(seed=seed, button=button)
        decisions = 0
        while not result.terminated:
            observation = result.observation
            assert observation == env.observe(result.player_to_act)
            assert sum(env.stacks) + observation.pot == 2 * chips
            assert all(stack >= 0 for stack in env.stacks)
            assert result.rewards_bb == (0, 0)
            mask = observation.legal_action_mask
            assert len(mask) == 9 and any(mask)
            targets = [target for target in observation.raise_to if target is not None]
            assert len(targets) == len(set(targets))
            for action, target in enumerate(observation.raise_to):
                if target is not None:
                    assert mask[action] and env._state.can_complete_bet_or_raise_to(target)
            assert len(set(observation.hole_cards + observation.board_cards)) == 2 + len(observation.board_cards)
            action = sampler.choice([index for index, allowed in enumerate(mask) if allowed])
            result = env.step(Action(action))
            decisions += 1
            assert decisions < 2000, f"hand did not terminate: seed={seed}, chips={chips}, button={button}"
        assert result.observation is None and result.player_to_act is None
        assert sum(env.stacks) == 2 * chips
        assert sum(result.rewards_bb) == 0
        assert result.rewards_bb == tuple((stack - chips) / 2 for stack in env.stacks)


@pytest.mark.parametrize("stacks", [(1, 200), (200, 1), (2, 3), (3, 2), (7, 99), (99, 7)])
@pytest.mark.parametrize("button", [0, 1])
def test_unequal_and_short_blind_stacks(stacks, button):
    env = PokerEnv(GameConfig(starting_stacks=stacks))
    sampler = Random(88)
    for seed in range(10):
        result = env.reset(seed=seed, button=button)
        while not result.terminated:
            observation = result.observation
            assert sum(env.stacks) + observation.pot == sum(stacks)
            assert all(stack >= 0 for stack in env.stacks)
            action = sampler.choice([index for index, allowed in enumerate(observation.legal_action_mask) if allowed])
            result = env.step(action)
        assert sum(env.stacks) == sum(stacks)
        assert sum(result.rewards_bb) == 0
