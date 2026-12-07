# Generated with OpenAI Codex; see ATTRIBUTION.md.
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import logging

from fastapi.testclient import TestClient
import pytest
import torch

from poker_bot.agents import PolicyAgent
import poker_bot.api.app as api_module
from poker_bot.api.app import create_app
from poker_bot.api.settings import Settings

CHECKPOINT = Path(__file__).resolve().parents[1] / "models/trained_policy.pt"


@pytest.fixture
def client(torch_single_threaded):
    with TestClient(create_app(Settings(model_path=CHECKPOINT))) as client:
        yield client


def action(client, view, action_id=1):
    return client.post(f"/sessions/{view['session_id']}/actions", json={
        "action_id": action_id, "expected_revision": view["revision"],
    })


def test_startup_loads_once_and_reports_checkpoint(monkeypatch, torch_single_threaded):
    loads = []
    original = api_module.load_policy
    def load(*args, **kwargs):
        loads.append((args, kwargs))
        return original(*args, **kwargs)
    monkeypatch.setattr(api_module, "load_policy", load)
    app = create_app(Settings(model_path=CHECKPOINT))
    with TestClient(app) as client:
        health = client.get("/healthz")
        assert health.status_code == 200 and health.json()["status"] == "ready"
        assert health.json()["device"] == "cpu" and health.json()["torch_threads"] == 1
        for _ in range(3):
            view = client.post("/sessions").json()
            assert view["model_sha256"] == health.json()["model_sha256"]
            assert client.get(f"/sessions/{view['session_id']}").json() == view
        assert len(loads) == 1
    assert app.state.sessions is None and app.state.health is None


def test_complete_real_checkpoint_hands_via_http(client):
    response = client.post("/sessions")
    assert response.status_code == 201
    view = response.json()
    for hand in range(1, 5):
        for _ in range(100):
            if view["terminated"]:
                break
            assert view["player_to_act"] == view["human_seat"] == 0
            assert view["bot_cards"] is None
            assert 1 in [option["action_id"] for option in view["legal_actions"]]
            response = action(client, view)
            assert response.status_code == 200
            view = response.json()
        assert view["terminated"] and view["completed_hands"] == hand
        assert view["legal_actions"] == [] and sum(view["outcome"]["rewards_bb"]) == 0
        assert sum(view["stacks"]) == 800
        if hand < 4:
            response = client.post(f"/sessions/{view['session_id']}/hands", json={"expected_revision": view["revision"]})
            assert response.status_code == 200
            view = response.json()
            assert view["hand_number"] == hand + 1 and view["button"] == hand % 2
            assert view["starting_stacks"] == [400, 400]


def test_fold_privacy_and_capability_lifecycle(client):
    view = client.post("/sessions").json()
    path = f"/sessions/{view['session_id']}"
    assert client.get("/sessions/unknown").status_code == 404
    response = action(client, view, 0)
    final = response.json()
    assert final["bot_cards"] is None and final["outcome"]["reason"] == "fold"
    assert final["human_total_bb"] == -0.5
    assert response.headers["Cache-Control"] == "no-store"
    assert not {"seed", "rng", "deck", "env", "agent", "observation", "state"} & final.keys()
    assert client.delete(path).status_code == 204
    assert client.get(path).status_code == 404
    assert client.delete(path).status_code == 404


def test_all_in_showdown_uses_bot_turn_and_reveals_cards(client, monkeypatch):
    monkeypatch.setattr(PolicyAgent, "act", lambda self, obs: 1)
    view = client.post("/sessions").json()
    response = action(client, view, 8)
    final = response.json()
    assert response.status_code == 200 and final["terminated"]
    assert final["outcome"]["reason"] == "showdown"
    assert len(final["board_cards"]) == 5 and len(final["bot_cards"]) == 2
    assert final["history"][-1]["player"] == 1
    assert final["human_total_bb"] == final["outcome"]["rewards_bb"][0]


@pytest.mark.parametrize("body", [
    {}, {"action_id": 1}, {"action_id": True, "expected_revision": 0},
    {"action_id": "1", "expected_revision": 0}, {"action_id": 1.0, "expected_revision": 0},
    {"action_id": -1, "expected_revision": 0}, {"action_id": 9, "expected_revision": 0},
    {"action_id": 1, "expected_revision": True}, {"action_id": 1, "expected_revision": -1},
    {"action_id": 1, "expected_revision": 0, "player": 1},
])
def test_malformed_actions_are_rejected_without_state_changes(client, body):
    view = client.post("/sessions").json()
    path = f"/sessions/{view['session_id']}"
    response = client.post(path + "/actions", json=body)
    assert response.status_code == 422 and response.json()["error"]["code"] == "invalid_request"
    assert client.get(path).json() == view


def test_revision_and_lifecycle_conflicts(client, monkeypatch):
    monkeypatch.setattr(PolicyAgent, "act", lambda self, obs: 1)
    view = client.post("/sessions").json()
    path = f"/sessions/{view['session_id']}"
    assert client.post(path + "/hands", json={"expected_revision": 0}).json()["error"]["code"] == "hand_in_progress"
    progressed = action(client, view).json()
    assert action(client, view).json()["error"]["code"] == "stale_revision"
    assert action(client, progressed, 0).json()["error"]["code"] == "illegal_action"
    assert client.get(path).json() == progressed
    while not progressed["terminated"]:
        progressed = action(client, progressed).json()
    assert action(client, progressed).json()["error"]["code"] == "not_human_turn"
    assert client.post(path + "/hands", json={"expected_revision": 0}).status_code == 409


def test_concurrent_http_actions_apply_once(client):
    view = client.post("/sessions").json()
    with ThreadPoolExecutor(max_workers=2) as executor:
        responses = list(executor.map(lambda _: action(client, view, 0), range(2)))
    assert sorted(response.status_code for response in responses) == [200, 409]
    final = client.get(f"/sessions/{view['session_id']}").json()
    assert final["revision"] == 1 and final["completed_hands"] == 1


def test_http_capacity_and_expiration(torch_single_threaded):
    app = create_app(Settings(model_path=CHECKPOINT, max_sessions=1, session_ttl_seconds=10))
    with TestClient(app) as client:
        now = [0]
        app.state.sessions.clock = lambda: now[0]
        view = client.post("/sessions").json()
        assert client.post("/sessions").json()["error"]["code"] == "session_capacity"
        now[0] = 10
        assert client.get(f"/sessions/{view['session_id']}").status_code == 404
        assert client.post("/sessions").status_code == 201


def test_logs_use_route_templates_and_never_echo_input(client, caplog):
    caplog.set_level(logging.INFO, logger="poker_bot.api")
    view = client.post("/sessions").json()
    client.get(f"/sessions/{view['session_id']}")
    client.post(f"/sessions/{view['session_id']}/actions", json={"secret": "hidden_seed_and_cards"})
    action(client, view)
    records = "\n".join(record.getMessage() for record in caplog.records if record.name == "poker_bot.api")
    assert "/sessions/{session_id}" in records and "duration_ms=" in records
    assert "policy_inference" in records
    assert view["session_id"] not in records and "hidden_seed_and_cards" not in records
    assert "human_cards" not in records and "bot_cards" not in records


def test_internal_failure_is_safe_and_requires_a_new_session(client, monkeypatch):
    view = client.post("/sessions").json()
    def fail(self, obs):
        raise RuntimeError("private engine state")
    monkeypatch.setattr(PolicyAgent, "act", fail)
    response = action(client, view)
    assert response.status_code == 503 and "private" not in response.text
    assert client.get(f"/sessions/{view['session_id']}").json()["error"]["code"] == "session_failed"
    assert client.delete(f"/sessions/{view['session_id']}").status_code == 204


@pytest.mark.parametrize("kind", ["missing", "corrupt", "schema", "hash"])
def test_bad_checkpoint_prevents_startup(tmp_path, torch_single_threaded, kind):
    path = tmp_path / "bad.pt"
    expected_hash = None
    if kind == "corrupt":
        path.write_bytes(b"invalid checkpoint")
    elif kind == "schema":
        payload = torch.load(CHECKPOINT, weights_only=True)
        payload["schemas"]["observation"] = 999
        torch.save(payload, path)
    elif kind == "hash":
        path = CHECKPOINT
        expected_hash = "0" * 64
    with pytest.raises(ValueError):
        with TestClient(create_app(Settings(model_path=path, model_sha256=expected_hash))):
            pytest.fail("invalid checkpoint was served")


def test_settings_read_environment(monkeypatch):
    for name, value in {
        "POKER_MODEL_PATH": str(CHECKPOINT), "POKER_MODEL_SHA256": "a" * 64,
        "POKER_TORCH_THREADS": "2", "POKER_MAX_SESSIONS": "5", "POKER_SESSION_TTL_SECONDS": "60",
    }.items():
        monkeypatch.setenv(name, value)
    settings = Settings.from_env()
    assert settings.model_path == CHECKPOINT and settings.model_sha256 == "a" * 64
    assert settings.torch_threads == 2 and settings.max_sessions == 5 and settings.session_ttl_seconds == 60


@pytest.mark.parametrize("settings", [
    {"model_sha256": "bad"}, {"torch_threads": 0}, {"max_sessions": -1},
    {"session_ttl_seconds": float("inf")},
])
def test_settings_reject_invalid_configuration(settings):
    with pytest.raises(ValueError):
        Settings(**settings)


def test_openapi_documents_public_contract(client):
    schema = client.get("/openapi.json").json()
    assert set(schema["paths"]) == {
        "/healthz", "/sessions", "/sessions/{session_id}",
        "/sessions/{session_id}/actions", "/sessions/{session_id}/hands",
    }
    assert schema["components"]["schemas"]["ActionRequest"]["additionalProperties"] is False
    assert schema["components"]["schemas"]["SessionView"]["properties"]["bot_cards"]


def test_webpage_and_modules_are_served_without_creating_sessions(client):
    home = client.get("/")
    assert home.status_code == 200 and "text/html" in home.headers["content-type"]
    assert '<title>PPO Poker' in home.text
    assert home.headers["Cache-Control"] == "no-store"
    for name, content_type in (("style.css", "text/css"), ("app.js", "javascript"), ("client.mjs", "javascript")):
        response = client.get("/static/" + name)
        assert response.status_code == 200 and content_type in response.headers["content-type"]
    assert not client.app.state.sessions._sessions
    assert client.get("/static/missing.js").status_code == 404
    assert client.get("/static/%2e%2e/models/trained_policy.pt").status_code == 404
