#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Play a bounded smoke session and retain timings without cards or session IDs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


class CheckFailed(Exception):
    pass


def check_deployment(base_url, expected_sha256, *, hands=3, require_review=False, transport=None):
    origin = urlsplit(base_url)
    if (origin.username or origin.password or origin.query or origin.fragment or origin.path not in ("", "/")
            or not origin.hostname or origin.scheme not in ("http", "https")
            or (origin.scheme == "http" and origin.hostname not in ("localhost", "127.0.0.1", "::1"))):
        raise ValueError("Use a public HTTPS origin or a loopback HTTP origin without credentials or paths")
    if type(hands) is not int or not 1 <= hands <= 10:
        raise ValueError("hands must be between 1 and 10")
    base_url = base_url.rstrip("/")
    timings = []
    checks = []

    def send(method, path, *, expected=200, body=None, label=None, api=True):
        # Stay within the default mutation budget even on a zero-latency host.
        if transport is None and method == "POST" and path != "/sessions":
            sleep(.5)
        start = perf_counter()
        if transport is not None:
            status, headers, raw = transport(method, path, body)
        else:
            payload = None if body is None else json.dumps(body).encode()
            request = Request(base_url + path, data=payload, method=method,
                              headers={"Accept": "application/json", "Content-Type": "application/json"})
            try:
                response = urlopen(request, timeout=20)
            except HTTPError as error:
                response = error
            except (URLError, TimeoutError, OSError):
                raise CheckFailed(f"Connection failed during {label}") from None
            with response:
                status, headers, raw = response.status, response.headers, response.read()
        elapsed = (perf_counter() - start) * 1000
        if status != expected:
            raise CheckFailed(f"{label}: expected HTTP {expected}, received {status}")
        if api and headers.get("cache-control", "").lower() != "no-store":
            raise CheckFailed(f"{label}: missing no-store policy")
        if api:
            timings.append(elapsed)
        if status == 204:
            return None
        if api:
            try:
                return json.loads(raw)
            except (ValueError, TypeError):
                raise CheckFailed(f"{label}: expected JSON") from None
        return raw

    def expect(condition, label):
        if not condition:
            raise CheckFailed(label)
        checks.append(label)

    health = send("GET", "/healthz", label="readiness")
    expect(health.get("status") == "ready" and health.get("device") == "cpu"
           and health.get("model_sha256") == expected_sha256, "ready with expected CPU checkpoint")
    home = send("GET", "/", label="homepage", api=False)
    expect(b"PPO Poker" in home, "homepage served")
    for asset in ("app.js", "client.mjs", "style.css"):
        expect(bool(send("GET", "/static/" + asset, label="static asset", api=False)), f"{asset} served")
    missing = send("GET", "/sessions/deployment-check-missing", expected=404, label="unknown session")
    expect(missing == {"error": {"code": "session_not_found", "message": "Session not found or expired."}}, "safe missing-session error")
    path = None
    review_supported = False
    try:
        view = send("POST", "/sessions", expected=201, label="create session")
        path = "/sessions/" + view["session_id"]
        invalid = send("POST", path + "/actions", expected=422,
                       body={"action_id": -1, "expected_revision": view["revision"]}, label="invalid action")
        expect(invalid.get("error", {}).get("code") == "invalid_request", "safe validation error")
        for number in range(1, hands + 1):
            expect(send("GET", path, label="session recovery") == view, f"hand {number} restores without advancing")
            for _ in range(100):
                if view["terminated"]:
                    break
                expect(view.get("bot_cards") is None and view.get("bot_decisions") is None,
                       f"hand {number} protects active bot state")
                options = {option["action_id"] for option in view["legal_actions"]}
                action = 1 if 1 in options else min(options)
                view = send("POST", path + "/actions", body={"action_id": action, "expected_revision": view["revision"]}, label="play action")
            expect(view["terminated"] and view["completed_hands"] == number
                   and sum(view["outcome"]["rewards_bb"]) == 0, f"hand {number} completes and settles")
            review_supported = "bot_decisions" in view and view["bot_decisions"] is not None
            if require_review:
                expect(review_supported, f"hand {number} exposes terminal review")
            if number < hands:
                view = send("POST", path + "/hands", body={"expected_revision": view["revision"]}, label="next hand")
    finally:
        if path is not None:
            send("DELETE", path, expected=204, label="delete smoke session")
    send("GET", path, expected=404, label="deleted session")
    checks.append("smoke session deleted")
    ordered = sorted(timings)
    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(), "base_url": base_url,
        "model_sha256": expected_sha256, "completed_hands": hands,
        "post_hand_review_supported": review_supported, "checks": list(dict.fromkeys(checks)),
        "api_requests": len(timings), "request_median_ms": median(timings),
        "request_p95_ms": ordered[max(0, ceil(.95 * len(ordered)) - 1)],
        "timing_scope": "Sequential client-observed smoke requests, including network; not a load benchmark",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="https://poker-bot-plum.vercel.app")
    parser.add_argument("--expected-sha256", default=hashlib.sha256((ROOT / "models/recovery_policy.pt").read_bytes()).hexdigest())
    parser.add_argument("--hands", type=int, default=3)
    parser.add_argument("--require-review", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = check_deployment(args.base_url, args.expected_sha256, hands=args.hands, require_review=args.require_review)
    except (CheckFailed, ValueError) as error:
        parser.exit(1, f"Deployment check failed: {error}\n")
    except (KeyError, TypeError):
        parser.exit(1, "Deployment check failed: unexpected API response shape.\n")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
