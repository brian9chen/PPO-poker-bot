# Generated with OpenAI Codex; see ATTRIBUTION.md.
from copy import deepcopy

from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from poker_bot.agents import EncodedBatch, PolicyAgent
from poker_bot.env import Action, GameConfig
from poker_bot.env.gymnasium import PokerGymEnv


class FoldAgent:
    def act(self, observation):
        return int(Action.FOLD if observation.legal_action_mask[Action.FOLD] else Action.CHECK_CALL)


def finish(env):
    while True:
        observation, reward, terminated, truncated, info = env.step(np.int64(Action.CHECK_CALL))
        assert env.observation_space.contains(observation)
        assert not truncated
        if terminated:
            return observation, reward, info
        assert observation["action_mask"].any()
        assert env.engine.player_to_act == env.learner_seat


@pytest.mark.parametrize("learner_seat", [0, 1])
@pytest.mark.parametrize("stack_bb", [100, 200])
def test_gym_lifecycle_and_opponent_terminal_reward(learner_seat, stack_bb):
    env = PokerGymEnv(GameConfig(starting_stacks=(2 * stack_bb,) * 2), learner_seat=learner_seat,
                      initial_button=learner_seat, opponent_factory=lambda seed: FoldAgent())
    with pytest.raises(RuntimeError, match="reset"):
        env.step(1)
    observation, info = env.reset(seed=8)
    assert env.observation_space.contains(observation)
    observation, reward, terminated, truncated, info = env.step(np.int64(Action.POT))
    assert terminated and not truncated
    assert reward == 1.0 == info["hand"]["return_bb"]
    assert not observation["action_mask"].any()
    assert not observation["features"].any()
    with pytest.raises(RuntimeError, match="reset"):
        env.step(1)


@pytest.mark.parametrize("learner_seat", [0, 1])
def test_reset_records_zero_decision_hands_and_alternates_position(learner_seat):
    env = PokerGymEnv(learner_seat=learner_seat, initial_button=1 - learner_seat,
                      opponent_factory=lambda seed: FoldAgent())
    observation, info = env.reset(seed=5)
    assert info["position"] == "button"
    assert len(info["skipped_hands"]) == 1
    skipped = info["skipped_hands"][0]
    assert skipped["position"] == "big_blind" and skipped["return_bb"] == 0.5
    assert info["hand_index"] == 1
    _, reward, terminated, _, _ = env.step(Action.FOLD)
    assert terminated and reward == -0.5
    _, info = env.reset()
    assert info["hand_index"] == 3
    assert len(info["skipped_hands"]) == 1


@pytest.mark.parametrize("opponent", ["heuristic", "random"])
def test_gym_seed_replay_and_boundary_restore(opponent):
    first, second = PokerGymEnv(opponent=opponent), PokerGymEnv(opponent=opponent)
    for env in (first, second):
        env.reset(seed=19)
        with pytest.raises(RuntimeError, match="between hands"):
            env.boundary_state()
        finish(env)
    second.restore_boundary(first.boundary_state())
    for _ in range(5):
        a, ai = first.reset()
        b, bi = second.reset()
        np.testing.assert_array_equal(a["features"], b["features"])
        np.testing.assert_array_equal(a["action_mask"], b["action_mask"])
        assert ai == bi
        assert finish(first)[1:] == finish(second)[1:]


def test_invalid_actions_do_not_change_state():
    env = PokerGymEnv()
    observation, _ = env.reset(seed=2)
    before = env.engine.observe(env.learner_seat)
    illegal = int(np.flatnonzero(observation["action_mask"] == 0)[0])
    for action in (illegal, -1, 9, 1.5, True, np.bool_(True)):
        with pytest.raises(ValueError):
            env.step(action)
        assert env.engine.observe(env.learner_seat) == before


def test_zero_decision_retry_limit():
    env = PokerGymEnv(GameConfig(starting_stacks=(1, 1)), max_reset_attempts=3)
    with pytest.raises(RuntimeError, match="no learner decision"):
        env.reset(seed=0)
    assert env.boundary_state()["hand_index"] == 3


def test_gym_contract_with_mask_aware_sampling(monkeypatch):
    env = PokerGymEnv()
    sample = env.action_space.sample
    monkeypatch.setattr(env.action_space, "sample", lambda: sample(
        mask=np.asarray(env.engine.legal_actions().mask, dtype=np.int8)
    ))
    check_env(env, skip_render_check=True)


def test_encoded_and_observation_inference_agree(torch_single_threaded):
    env = PokerGymEnv()
    observation, _ = env.reset(seed=0)
    first, second = PolicyAgent.untrained(seed=9), PolicyAgent.untrained(seed=9)
    encoded = EncodedBatch(observation["features"][None], observation["action_mask"][None].astype(bool))
    a = first.infer_encoded(encoded)
    b = second.infer_batch([env.engine.observe(env.learner_seat)])
    for key in ("probabilities", "actions", "log_probabilities", "values", "entropy"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    bad = deepcopy(encoded)
    bad.features[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        first.infer_encoded(bad)
