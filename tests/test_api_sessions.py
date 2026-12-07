# Generated with OpenAI Codex; see ATTRIBUTION.md.
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pytest

from poker_bot.agents import PolicyAgent, load_policy
from poker_bot.api.sessions import SessionError, SessionStore
from poker_bot.env import Action, GameConfig, PokerEnv

CHECKPOINT = Path(__file__).resolve().parents[1] / "models/trained_policy.pt"


@pytest.fixture(scope="module")
def served_policy(torch_single_threaded):
    return load_policy(CHECKPOINT)


def store_for_deck(policy, deck):
    class FixedEnv(PokerEnv):
        def reset(self, seed=None, button=0):
            return self._reset(deck=deck, button=button)
    return SessionStore(policy, env_factory=lambda: FixedEnv(GameConfig(starting_stacks=(400, 400))))


def finish_by_calling(store, view):
    for _ in range(100):
        if view.terminated:
            return view
        assert view.player_to_act == view.human_seat == 0
        view = store.act(view.session_id, Action.CHECK_CALL.value, view.revision)
    pytest.fail("hand did not terminate")


def test_checkpoint_sessions_share_weights_but_not_sampling_state(served_policy):
    store = SessionStore(served_policy)
    first, second = store.create(), store.create()
    a, b = store._sessions[first.session_id], store._sessions[second.session_id]
    assert a.agent.model is b.agent.model is served_policy.model
    assert a.agent.encoder is b.agent.encoder is served_policy.encoder
    assert a.agent._rng is not b.agent._rng
    assert a.env is not b.env
    assert first.starting_stacks == (400, 400)
    assert (first.small_blind, first.big_blind) == (1, 2)
    assert first.model_sha256 == served_policy.checkpoint["sha256"]
    assert len(first.session_id) >= 32 and first.session_id != second.session_id


def test_real_checkpoint_completes_repeated_hands_and_accounts_once(served_policy):
    store = SessionStore(served_policy, seed_factory=lambda: 42)
    view = store.create()
    total = 0
    for hand in range(1, 21):
        view = finish_by_calling(store, view)
        assert view.hand_number == view.completed_hands == hand
        assert sum(view.outcome.rewards_bb) == 0
        assert sum(view.stacks) == 800
        total += view.outcome.rewards_bb[0]
        assert view.human_total_bb == total
        assert store.get(view.session_id) == view  # Reads never resettle a hand.
        if hand < 20:
            view = store.new_hand(view.session_id, view.revision)
            assert view.button == hand % 2
            assert view.starting_stacks == (400, 400)


def test_fold_hides_bot_cards_and_new_hand_keeps_total(served_policy, monkeypatch):
    monkeypatch.setattr(PolicyAgent, "act", lambda self, obs: int(Action.CHECK_CALL))
    store = SessionStore(served_policy)
    initial = store.create()
    final = store.act(initial.session_id, 0, initial.revision)
    assert final.terminated and final.bot_cards is None
    assert final.outcome.reason == "fold"
    assert final.human_total_bb == -0.5
    next_hand = store.new_hand(final.session_id, final.revision)
    assert next_hand.hand_number == 2 and next_hand.button == 1
    assert next_hand.completed_hands == 1 and next_hand.human_total_bb == -0.5
    assert next_hand.bot_cards is None and next_hand.outcome is None


@pytest.mark.parametrize("prefix,expected", [
    ("AcKcAdKd2c3h7s9d2dJh2hQs", (-1.0, 1.0)),
    ("2c3d4h5s6cThJhQh7cKh8cAh", (0.0, 0.0)),
])
def test_showdown_and_tie_reveal_only_terminal_cards(served_policy, monkeypatch, fixed_deck, prefix, expected):
    monkeypatch.setattr(PolicyAgent, "act", lambda self, obs: int(Action.CHECK_CALL))
    store = store_for_deck(served_policy, fixed_deck(prefix))
    initial = store.create()
    assert initial.bot_cards is None
    final = finish_by_calling(store, initial)
    assert final.outcome.reason == "showdown" and final.outcome.rewards_bb == expected
    assert len(final.bot_cards) == 2 and len(final.board_cards) == 5
    assert final.human_total_bb == expected[0]


def test_all_in_runout_and_legal_amounts(served_policy, monkeypatch):
    monkeypatch.setattr(PolicyAgent, "act", lambda self, obs: int(Action.CHECK_CALL))
    store = SessionStore(served_policy)
    initial = store.create()
    options = {option.action_id: option for option in initial.legal_actions}
    assert options[1].label == "Call" and options[1].amount == 1
    assert options[8].raise_to == 400 and options[8].amount == 399
    targets = [option.raise_to for option in options.values() if option.raise_to is not None]
    assert len(targets) == len(set(targets))
    final = store.act(initial.session_id, 8, initial.revision)
    assert final.terminated and final.outcome.reason == "showdown"
    assert final.history[-1].player == 1
    assert final.human_total_bb == final.outcome.rewards_bb[0]
    assert len(final.board_cards) == 5 and final.legal_actions == ()
    assert sum(final.stacks) == 800


def test_bot_fold_credits_human_without_revealing_cards(served_policy, monkeypatch):
    monkeypatch.setattr(PolicyAgent, "act", lambda self, obs: int(Action.FOLD))
    store = SessionStore(served_policy)
    initial = store.create()
    final = store.act(initial.session_id, 6, initial.revision)
    assert final.history[-1].player == 1 and final.outcome.reason == "fold"
    assert final.bot_cards is None and final.human_total_bb == 1.0


def test_public_view_does_not_serialize_private_state(served_policy):
    view = SessionStore(served_policy).create()
    payload = asdict(view)
    assert payload["bot_cards"] is None
    assert not {"seed", "rng", "deck", "agent", "env", "state", "observation", "checkpoint"} & payload.keys()
    assert len(payload["human_cards"]) == 2


def test_invalid_actions_and_lifecycle_leave_state_unchanged(served_policy, monkeypatch):
    monkeypatch.setattr(PolicyAgent, "act", lambda self, obs: int(Action.CHECK_CALL))
    store = SessionStore(served_policy)
    view = store.create()
    for action in (True, "1", -1, 9):
        with pytest.raises(SessionError) as error:
            store.act(view.session_id, action, view.revision)
        assert error.value.status_code == 422
        assert store.get(view.session_id) == view
    with pytest.raises(SessionError, match="Finish"):
        store.new_hand(view.session_id, view.revision)
    view = store.act(view.session_id, 1, view.revision)
    assert 0 not in [option.action_id for option in view.legal_actions]
    with pytest.raises(SessionError) as error:
        store.act(view.session_id, 0, view.revision)
    assert error.value.code == "illegal_action"
    assert store.get(view.session_id) == view
    with pytest.raises(SessionError) as error:
        store.act(view.session_id, 1, view.revision - 1)
    assert error.value.code == "stale_revision"
    final = finish_by_calling(store, view)
    with pytest.raises(SessionError) as error:
        store.act(final.session_id, 1, final.revision)
    assert error.value.code == "not_human_turn"


def test_concurrent_duplicate_actions_apply_once(served_policy):
    store = SessionStore(served_policy)
    view = store.create()
    def submit(_):
        try:
            return store.act(view.session_id, 0, view.revision)
        except SessionError as error:
            return error
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(submit, range(2)))
    assert sum(isinstance(result, SessionError) for result in results) == 1
    assert next(result for result in results if isinstance(result, SessionError)).code == "stale_revision"
    final = store.get(view.session_id)
    assert final.revision == 1 and final.completed_hands == 1


def test_expiration_capacity_and_deletion(served_policy):
    now = [0.0]
    store = SessionStore(served_policy, clock=lambda: now[0], ttl_seconds=10, max_sessions=1)
    first = store.create()
    with pytest.raises(SessionError) as error:
        store.create()
    assert error.value.code == "session_capacity"
    now[0] = 9
    store.get(first.session_id)
    now[0] = 18
    store.get(first.session_id)  # GET refreshes idle timeout.
    now[0] = 28
    second = store.create()  # Expired slots are reclaimed before capacity checks.
    with pytest.raises(SessionError) as error:
        store.get(first.session_id)
    assert error.value.status_code == 404
    store.delete(second.session_id)
    with pytest.raises(SessionError):
        store.get(second.session_id)
    third = store.create()
    now[0] = 40
    with pytest.raises(SessionError) as error:
        store.get(third.session_id)
    assert error.value.code == "session_not_found"


def test_unexpected_inference_failure_invalidates_session_without_private_logs(served_policy, monkeypatch, caplog):
    store = SessionStore(served_policy)
    view = store.create()
    def fail(self, observation):
        raise RuntimeError("secret cards and seed")
    monkeypatch.setattr(PolicyAgent, "act", fail)
    with pytest.raises(SessionError) as error:
        store.act(view.session_id, 1, view.revision)
    assert error.value.status_code == 503
    assert "secret" not in str(error.value) + caplog.text
    assert view.session_id not in caplog.text
    with pytest.raises(SessionError) as error:
        store.get(view.session_id)
    assert error.value.code == "session_failed"
    store.delete(view.session_id)


@pytest.mark.parametrize("settings", [{"ttl_seconds": 0}, {"ttl_seconds": float("nan")}, {"max_sessions": True}])
def test_invalid_store_settings(served_policy, settings):
    with pytest.raises(ValueError):
        SessionStore(served_policy, **settings)
