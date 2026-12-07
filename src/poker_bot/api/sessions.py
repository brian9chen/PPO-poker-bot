# Generated with OpenAI Codex; see ATTRIBUTION.md.
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import logging
import math
import secrets
from threading import Lock
from time import monotonic, perf_counter

from poker_bot.agents import PolicyAgent
from poker_bot.env import GameConfig, HandTransition, PokerEnv

from .limits import TokenBucket
from .views import ActionProbability, BotDecisionView, OutcomeView, SessionView, action_options, human_view

logger = logging.getLogger("poker_bot.api")


class SessionError(Exception):
    def __init__(self, status_code: int, code: str, message: str, *, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.status_code, self.code = status_code, code
        self.retry_after = retry_after


@dataclass(slots=True)
class _Session:
    session_id: str
    env: PokerEnv
    agent: PolicyAgent
    last_active: float
    lock: Lock = field(default_factory=Lock)
    revision: int = 0
    hand_number: int = 1
    completed_hands: int = 0
    human_total_bb: float = 0.0
    outcome: OutcomeView | None = None
    failed: bool = False
    bot_decisions: list[BotDecisionView] = field(default_factory=list)
    mutation_limit: TokenBucket | None = None


class SessionStore:
    def __init__(
        self, policy: PolicyAgent, *, ttl_seconds: float = 1800, max_sessions: int = 100,
        clock: Callable[[], float] = monotonic,
        seed_factory: Callable[[], int] = lambda: secrets.randbits(63),
        env_factory: Callable[[], PokerEnv] | None = None,
        mutation_rate: tuple[int, int] | None = None,
    ) -> None:
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be finite and positive")
        if type(max_sessions) is not int or max_sessions <= 0:
            raise ValueError("max_sessions must be a positive integer")
        if str(policy.device) != "cpu" or policy.checkpoint is None:
            raise ValueError("interactive sessions require a checkpoint-backed CPU policy")
        self.policy, self.ttl_seconds, self.max_sessions = policy, ttl_seconds, max_sessions
        self.clock, self.seed_factory = clock, seed_factory
        self.mutation_rate = mutation_rate
        self.env_factory = env_factory or (lambda: PokerEnv(GameConfig(starting_stacks=(400, 400))))
        self._sessions: dict[str, _Session] = {}
        self._registry_lock = Lock()

    def _prune(self) -> None:
        # Called under the registry lock; busy sessions cannot expire mid-request.
        now = self.clock()
        for session_id, session in list(self._sessions.items()):
            if session.lock.acquire(blocking=False):
                try:
                    if now - session.last_active >= self.ttl_seconds:
                        del self._sessions[session_id]
                finally:
                    session.lock.release()

    @contextmanager
    def _session(self, session_id: str, *, allow_failed: bool = False) -> Iterator[_Session]:
        with self._registry_lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise SessionError(404, "session_not_found", "Session not found or expired.")
        with session.lock:
            with self._registry_lock:
                if self._sessions.get(session_id) is not session:
                    raise SessionError(404, "session_not_found", "Session not found or expired.")
                if self.clock() - session.last_active >= self.ttl_seconds:
                    del self._sessions[session_id]
                    raise SessionError(404, "session_not_found", "Session not found or expired.")
            if session.failed and not allow_failed:
                raise SessionError(409, "session_failed", "Session failed; create a new session.")
            session.last_active = self.clock()
            try:
                yield session
            except SessionError:
                raise
            except Exception as error:
                session.failed = True
                logger.error("session_failed exception_type=%s", type(error).__name__)
                raise SessionError(503, "game_unavailable", "Game unavailable; create a new session.") from error
            finally:
                session.last_active = self.clock()

    def _snapshot(self, session: _Session) -> SessionView:
        return human_view(
            session.env, session_id=session.session_id, revision=session.revision,
            hand_number=session.hand_number, outcome=session.outcome,
            completed_hands=session.completed_hands, human_total_bb=session.human_total_bb,
            model_sha256=self.policy.checkpoint["sha256"],
            bot_decisions=tuple(session.bot_decisions) if session.outcome is not None else None,
        )

    def _advance(self, session: _Session, turn: HandTransition) -> None:
        while not turn.terminated and turn.player_to_act == 1:
            start = perf_counter()
            observation = session.env.observe(1)
            batch = session.agent.infer_batch([observation])
            action = int(batch.actions[0])
            logger.info("policy_inference duration_ms=%.3f", (perf_counter() - start) * 1000)
            turn = session.env.step(action)
            session.bot_decisions.append(BotDecisionView(
                len(observation.history), observation.street, action,
                tuple(ActionProbability(option.action_id, option.label, option.amount, option.raise_to,
                                        float(batch.probabilities[0, option.action_id]))
                      for option in action_options(observation)),
            ))
        if turn.terminated:
            session.outcome = OutcomeView(session.env.hand_outcome().reason, turn.rewards_bb)
            session.completed_hands += 1
            session.human_total_bb += turn.rewards_bb[0]

    def create(self) -> SessionView:
        agent = PolicyAgent(
            self.policy.model, self.policy.encoder, seed=self.seed_factory(),
            deterministic=False, device="cpu", model_seed=self.policy.model_seed,
        )
        session = _Session(secrets.token_urlsafe(32), self.env_factory(), agent, self.clock())
        if self.mutation_rate is not None:
            session.mutation_limit = TokenBucket(*self.mutation_rate, clock=self.clock)
        with session.lock:
            with self._registry_lock:
                self._prune()
                if len(self._sessions) >= self.max_sessions:
                    raise SessionError(503, "session_capacity", "Session capacity reached; try again later.")
                self._sessions[session.session_id] = session
            try:
                self._advance(session, session.env.reset(seed=self.seed_factory(), button=0))
                return self._snapshot(session)
            except Exception as error:
                with self._registry_lock:
                    del self._sessions[session.session_id]
                logger.error("session_create_failed exception_type=%s", type(error).__name__)
                raise SessionError(503, "game_unavailable", "Game unavailable; try again later.") from error

    def get(self, session_id: str) -> SessionView:
        with self._session(session_id) as session:
            return self._snapshot(session)

    @staticmethod
    def _check_revision(session: _Session, expected_revision: int) -> None:
        if type(expected_revision) is not int or expected_revision < 0:
            raise SessionError(422, "invalid_revision", "Expected revision must be a nonnegative integer.")
        if expected_revision != session.revision:
            raise SessionError(409, "stale_revision", "State changed; fetch the current session and retry.")

    def act(self, session_id: str, action_id: int, expected_revision: int) -> SessionView:
        with self._session(session_id) as session:
            self._check_revision(session, expected_revision)
            if session.env.terminated or session.env.player_to_act != 0:
                raise SessionError(409, "not_human_turn", "The hand is complete or it is not your turn.")
            if type(action_id) is not int or not 0 <= action_id < 9:
                raise SessionError(422, "invalid_action", "Action ID must be an integer from 0 to 8.")
            if not session.env.observe(0).legal_action_mask[action_id]:
                raise SessionError(409, "illegal_action", "Action is unavailable in this state.")
            self._limit_mutation(session)
            self._advance(session, session.env.step(action_id))
            session.revision += 1
            return self._snapshot(session)

    def new_hand(self, session_id: str, expected_revision: int) -> SessionView:
        with self._session(session_id) as session:
            self._check_revision(session, expected_revision)
            if not session.env.terminated:
                raise SessionError(409, "hand_in_progress", "Finish the current hand before starting another.")
            self._limit_mutation(session)
            session.hand_number += 1
            session.outcome = None
            session.bot_decisions.clear()
            self._advance(session, session.env.reset(
                seed=self.seed_factory(), button=(session.hand_number - 1) % 2,
            ))
            session.revision += 1
            return self._snapshot(session)

    def delete(self, session_id: str) -> None:
        with self._session(session_id, allow_failed=True):
            with self._registry_lock:
                del self._sessions[session_id]

    def clear(self) -> None:
        with self._registry_lock:
            self._sessions.clear()

    @staticmethod
    def _limit_mutation(session: _Session) -> None:
        retry = session.mutation_limit.retry_after() if session.mutation_limit else 0
        if retry:
            raise SessionError(429, "rate_limited", "Too many requests; wait before trying again.", retry_after=retry)
