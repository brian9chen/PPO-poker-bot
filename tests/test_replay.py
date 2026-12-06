# Generated with OpenAI Codex; see ATTRIBUTION.md.
import random

from poker_bot.env import Action, PokerEnv


def play(env, action_seed):
    sampler = random.Random(action_seed)
    trace = []
    while not env.terminated:
        observation = env.observe(env.player_to_act)
        action = sampler.choice([index for index, legal in enumerate(observation.legal_action_mask) if legal])
        trace.append((observation, action, env.step(action)))
    return trace, env.stacks


def test_seeded_action_replay_and_interleaved_environments():
    env = PokerEnv()
    env.reset(seed=42, button=1)
    expected = play(env, 101)
    env.reset(seed=42, button=1)
    assert play(env, 101) == expected
    env.reset(seed=42, button=1)
    sampler = random.Random(101)
    unrelated = PokerEnv()
    trace = []
    while not env.terminated:
        unrelated.reset(seed=900)
        unrelated.step(Action.ALL_IN)
        unrelated.step(Action.CHECK_CALL)
        # Altering global randomness must not alter either environment's deals.
        random.Random(55).shuffle(unrelated._state.deck_cards)
        observation = env.observe(env.player_to_act)
        action = sampler.choice([index for index, legal in enumerate(observation.legal_action_mask) if legal])
        trace.append((observation, action, env.step(action)))
    assert (trace, env.stacks) == expected


def test_unseeded_resets_continue_private_rng_stream():
    first, second = PokerEnv(), PokerEnv()
    first.reset(seed=123)
    second.reset(seed=123)
    initial = first.observe(0).hole_cards
    for _ in range(3):
        first.reset()
        second.reset()
        assert first.observe(0) == second.observe(0)
    assert first.observe(0).hole_cards != initial


def test_engine_shuffle_order_cannot_change_seeded_results(monkeypatch):
    env = PokerEnv()
    env.reset(seed=17)
    expected = play(env, 72)
    monkeypatch.setattr("pokerkit.state.shuffle", lambda cards: cards.reverse())
    env.reset(seed=17)
    assert play(env, 72) == expected
