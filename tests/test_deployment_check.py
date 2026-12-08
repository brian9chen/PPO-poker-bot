# Generated with OpenAI Codex; see ATTRIBUTION.md.
from pathlib import Path
import json

from fastapi.testclient import TestClient
import pytest

from poker_bot.api.app import create_app
from poker_bot.api.settings import Settings
from scripts.deployment.check_deployment import CheckFailed, check_deployment

CHECKPOINT = Path(__file__).resolve().parents[1] / "models/trained_policy.pt"


def test_deployment_probe_plays_restores_and_deletes_without_saving_secrets(torch_single_threaded, force_bot_action):
    force_bot_action(1)
    app = create_app(Settings(model_path=CHECKPOINT, mutation_burst=1000))
    with TestClient(app) as client:
        ids = []
        def transport(method, path, body):
            response = client.request(method, path, **({"json": body} if body is not None else {}))
            if method == "POST" and path == "/sessions":
                ids.append(response.json()["session_id"])
            return response.status_code, response.headers, response.content
        report = check_deployment("http://localhost:8000", app.state.health.model_sha256,
                                  transport=transport, require_review=True)
        assert report["completed_hands"] == 3 and report["post_hand_review_supported"]
        assert "smoke session deleted" in report["checks"]
        assert not app.state.sessions._sessions
        assert ids[0] not in json.dumps(report)
        assert "human_cards" not in json.dumps(report)


def test_probe_failure_still_deletes_session(torch_single_threaded):
    app = create_app(Settings(model_path=CHECKPOINT))
    with TestClient(app) as client:
        def transport(method, path, body):
            response = client.request(method, path, **({"json": body} if body is not None else {}))
            if path.endswith("/actions") and response.status_code == 422:
                return 500, response.headers, response.content
            return response.status_code, response.headers, response.content
        with pytest.raises(CheckFailed, match="invalid action"):
            check_deployment("http://localhost:8000", app.state.health.model_sha256, transport=transport)
        assert not app.state.sessions._sessions


@pytest.mark.parametrize("url", ["http://example.com", "https://user:password@example.com", "https://example.com/path"])
def test_probe_rejects_unsafe_origins(url):
    with pytest.raises(ValueError):
        check_deployment(url, "0" * 64)
