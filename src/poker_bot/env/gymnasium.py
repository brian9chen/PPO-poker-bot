# Generated with OpenAI Codex; see ATTRIBUTION.md.
from collections.abc import Callable
from copy import deepcopy
from numbers import Integral

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from poker_bot.agents import Agent, HeuristicAgent, ObservationEncoder, RandomAgent

from .environment import PokerEnv
from .types import GameConfig, HandTransition


class PokerGymEnv(gym.Env):
    """Learner decisions separated by automatic fixed-opponent turns."""

    metadata = {"render_modes": []}

    def __init__(
        self, config: GameConfig | None = None, *, opponent: str = "heuristic",
        encoder: ObservationEncoder | None = None, learner_seat: int = 0,
        initial_button: int = 0, max_reset_attempts: int = 1024,
        opponent_factory: Callable[[int], Agent] | None = None,
    ) -> None:
        if opponent not in ("heuristic", "random", "self_play") or (opponent == "self_play" and opponent_factory is None):
            raise ValueError("opponent must be heuristic/random, or self_play with an opponent_factory")
        if type(learner_seat) is not int or learner_seat not in (0, 1):
            raise ValueError("learner_seat must be 0 or 1")
        if type(initial_button) is not int or initial_button not in (0, 1):
            raise ValueError("initial_button must be 0 or 1")
        if type(max_reset_attempts) is not int or max_reset_attempts <= 0:
            raise ValueError("max_reset_attempts must be positive")
        self.engine = PokerEnv(config)
        self.encoder = encoder or ObservationEncoder()
        self.opponent_kind = opponent
        self._opponent_factory = opponent_factory or (
            (lambda seed: HeuristicAgent()) if opponent == "heuristic" else RandomAgent
        )
        self.learner_seat = learner_seat
        self.initial_button = initial_button
        self.max_reset_attempts = max_reset_attempts
        self.action_space = spaces.Discrete(9)
        self.observation_space = spaces.Dict({
            "features": spaces.Box(-np.inf, np.inf, (self.encoder.input_dim,), np.float32),
            "action_mask": spaces.MultiBinary(9),
        })
        self._next_button = initial_button
        self._hand_index = 0
        self._episode_done = True

    def _advance_opponent(self, turn: HandTransition) -> HandTransition:
        while not turn.terminated and turn.player_to_act != self.learner_seat:
            turn = self.engine.step(self._opponent.act(turn.observation))
        return turn

    def _observation(self, turn: HandTransition) -> dict[str, np.ndarray]:
        if turn.terminated:
            return {
                "features": np.zeros(self.encoder.input_dim, dtype=np.float32),
                "action_mask": np.zeros(9, dtype=np.int8),
            }
        encoded = self.encoder.encode_batch([turn.observation])
        return {"features": encoded.features[0], "action_mask": encoded.masks[0].astype(np.int8)}

    def _info(self) -> dict:
        return {
            "hand_index": self._hand_index - 1, "learner_seat": self.learner_seat,
            "button": self._button,
            "position": "button" if self._button == self.learner_seat else "big_blind",
            "opponent": getattr(getattr(self, "_opponent", None), "opponent_id", self.opponent_kind),
        }

    def _outcome(self, turn: HandTransition) -> dict:
        return {**self._info(), "return_bb": float(turn.rewards_bb[self.learner_seat])}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options:
            raise ValueError("reset options are not supported")
        if seed is not None:
            self._next_button = self.initial_button
            self._hand_index = 0
        self._episode_done = True
        skipped = []
        for _ in range(self.max_reset_attempts):
            self._button = self._next_button
            self._next_button = 1 - self._next_button
            self._hand_index += 1
            deal_seed, opponent_seed = (int(x) for x in self.np_random.integers(0, 2**63 - 1, size=2))
            self._opponent = self._opponent_factory(opponent_seed)
            turn = self._advance_opponent(self.engine.reset(seed=deal_seed, button=self._button))
            if turn.terminated:
                skipped.append(self._outcome(turn))
                continue
            self._episode_done = False
            return self._observation(turn), {**self._info(), "skipped_hands": skipped}
        raise RuntimeError("no learner decision reached within max_reset_attempts; check stacks/opponent")

    def step(self, action):
        if self._episode_done:
            raise RuntimeError("reset is required before stepping a new episode")
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, Integral):
            raise ValueError("action must be an integer Action ID")
        turn = self._advance_opponent(self.engine.step(int(action)))
        self._episode_done = turn.terminated
        info = self._info()
        if turn.terminated:
            info["hand"] = self._outcome(turn)
        return (
            self._observation(turn), float(turn.rewards_bb[self.learner_seat]),
            turn.terminated, False, info,
        )

    def boundary_state(self) -> dict:
        if not self._episode_done:
            raise RuntimeError("environment state can only be saved between hands")
        return {
            "rng": deepcopy(self.np_random.bit_generator.state),
            "next_button": self._next_button, "hand_index": self._hand_index,
        }

    def restore_boundary(self, state: dict) -> None:
        if not self._episode_done:
            raise RuntimeError("environment state can only be restored between hands")
        if (
            type(state.get("next_button")) is not int or state["next_button"] not in (0, 1)
            or type(state.get("hand_index")) is not int or state["hand_index"] < 0
        ):
            raise ValueError("invalid environment boundary state")
        rng = np.random.default_rng()
        rng.bit_generator.state = deepcopy(state["rng"])
        self.np_random = rng
        self._next_button, self._hand_index = state["next_button"], state["hand_index"]
