# Generated with OpenAI Codex; see ATTRIBUTION.md.
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from poker_bot.api.app import create_app
from poker_bot.api.limits import TokenBucket
from poker_bot.api.settings import Settings

CHECKPOINT = Path(__file__).resolve().parents[1] / "models/trained_policy.pt"


def test_token_bucket_refill_and_concurrent_burst():
    now = [0.0]
    bucket = TokenBucket(60, 3, clock=lambda: now[0])
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: bucket.retry_after(), range(8)))
    assert results.count(0) == 3
    assert results.count(1) == 5
    now[0] = .5
    assert bucket.retry_after() == 1
    now[0] = 1
    assert bucket.retry_after() == 0
    now[0] = 100
    assert [bucket.retry_after() for _ in range(4)] == [0, 0, 0, 1]


def test_creation_limit_does_not_block_readiness_or_recovery(torch_single_threaded):
    app = create_app(Settings(model_path=CHECKPOINT, create_per_minute=60, create_burst=1))
    with TestClient(app) as client:
        now = [0.0]
        app.state.create_limit = TokenBucket(60, 1, clock=lambda: now[0])
        view = client.post("/sessions").json()
        rejected = client.post("/sessions")
        assert rejected.status_code == 429 and rejected.headers["Retry-After"] == "1"
        assert rejected.headers["Cache-Control"] == "no-store"
        assert rejected.json()["error"]["code"] == "rate_limited"
        assert len(app.state.sessions._sessions) == 1
        assert client.get("/healthz").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get(f"/sessions/{view['session_id']}").json() == view
        assert client.delete(f"/sessions/{view['session_id']}").status_code == 204
        now[0] = 1
        assert client.post("/sessions").status_code == 201


def test_mutation_limit_leaves_state_unchanged_and_reads_work(torch_single_threaded, force_bot_action):
    force_bot_action(1)
    app = create_app(Settings(model_path=CHECKPOINT, mutation_per_minute=60, mutation_burst=1))
    with TestClient(app) as client:
        view = client.post("/sessions").json()
        session = app.state.sessions._sessions[view["session_id"]]
        now = [0.0]
        session.mutation_limit = TokenBucket(60, 1, clock=lambda: now[0])
        path = f"/sessions/{view['session_id']}"
        final = client.post(path + "/actions", json={"action_id": 0, "expected_revision": 0}).json()
        rejected = client.post(path + "/hands", json={"expected_revision": final["revision"]})
        assert rejected.status_code == 429 and rejected.headers["Retry-After"] == "1"
        assert client.get(path).json() == final
        now[0] = 1
        assert client.post(path + "/hands", json={"expected_revision": final["revision"]}).status_code == 200
        assert client.delete(path).status_code == 204


@pytest.mark.parametrize("field", ["create_per_minute", "create_burst", "mutation_per_minute", "mutation_burst"])
def test_bad_limits_rejected(field):
    with pytest.raises(ValueError):
        Settings(**{field: 0})
