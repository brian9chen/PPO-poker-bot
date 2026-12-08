# Interactive backend

The FastAPI backend plays humans against `models/recovery_policy.pt` through the
same encoder, masked inference, actions, and PokerKit environment used in evaluation.
The checkpoint is loaded once at startup on CPU. No training or remote service is
needed. The same process serves the webpage locally; production uses Vercel static
hosting with API rewrites to Railway. Setup and verification steps are in
[SETUP.md](../../SETUP.md#railway-backend-and-vercel-frontend).

## Run

From the repository root:

```sh
python -m pip install -e '.[api,dev]'
python -m poker_bot.api
```

Open `http://127.0.0.1:8000/` to play, or `/docs` for the API explorer. The server starts
only if its checkpoint loads successfully. `/healthz` reports the served SHA-256,
CPU device, and Torch thread count. To bind a hosting interface later, use
`python -m poker_bot.api --host 0.0.0.0`; `--port` overrides `PORT` (default 8000).
The launcher uses one worker and disables URL-bearing access logs.

| Environment variable | Default / meaning |
|---|---|
| `POKER_MODEL_PATH` | `models/recovery_policy.pt`, relative to the working directory |
| `POKER_MODEL_SHA256` | Optional lowercase SHA-256; mismatch prevents startup |
| `POKER_TORCH_THREADS` | `1` |
| `POKER_SESSION_TTL_SECONDS` | `1800` seconds idle |
| `POKER_MAX_SESSIONS` | `100` |
| `POKER_CREATE_PER_MINUTE` / `POKER_CREATE_BURST` | `10` / `3`, shared new-session token bucket |
| `POKER_MUTATION_PER_MINUTE` / `POKER_MUTATION_BURST` | `120` / `20`, token bucket per session for actions/new hands |

The current checkpoint SHA-256 is
`817f0a12058742970e98579143626db870dff306dd24d490940e500dc315f8b5`.
Changing weights on disk does not change a running server. Promote a compatible
checkpoint deliberately, update any configured expected hash, and restart.

## Client contract

| Method and path | Request / result |
|---|---|
| `GET /` / `GET /static/{asset}` | Poker webpage / local CSS and JavaScript |
| `GET /healthz` | Readiness and served model identity |
| `POST /sessions` | No body; create session and first hand (`201`) |
| `GET /sessions/{session_id}` | Current snapshot; does not advance play |
| `POST /sessions/{session_id}/actions` | `{"action_id": 1, "expected_revision": 0}` |
| `POST /sessions/{session_id}/hands` | `{"expected_revision": 1}`; previous hand must be complete |
| `DELETE /sessions/{session_id}` | Delete session (`204`) |

Creation and successful action/new-hand requests return a complete `SessionView`.
Use its current `revision` on the next mutation. Fetch again after a stale-revision
error; never blindly replay the original action. Revisions increase once per
accepted client mutation, including any resulting bot actions. Request integers
are strict; booleans, strings, and extra mutation fields are rejected.

The human is seat 0, the bot seat 1. Hands start at 400 chips each with blinds 1/2
(200 BB), and the button alternates starting at seat 0. Stacks reset each hand;
`completed_hands` and `human_total_bb` retain net results across the session.
Responses stop at a human decision or terminal outcome; clients never submit
bot actions. `legal_actions` contains only available presets, with action ID,
label, additional chip `amount`, and street-total `raise_to` when applicable.
Sizing and card IDs follow [the environment contract](ENVIRONMENT.md).

Snapshots contain human cards, public board/history, stacks, bets, pot, legal
options, hand number, revision, model hash, and session results. `outcome` is null
during play; afterward it includes the reason and seat-ordered net `rewards_bb`.
`bot_cards` is null during play; every completed hand reveals both bot cards,
including when either player folds. Starting the next hand hides them again.
Seeds, future/burn cards, engine objects, and raw actor observations are excluded.
Responses use `Cache-Control: no-store`.

`bot_decisions` is null during play and an array after termination (empty if the
bot never acted). Each record contains `history_index` (zero-based, including
blind records), `street`, `chosen_action_id`, and `actions`. Each legal option in
`actions` has `action_id`, `label`, `amount`, `raise_to`, and `probability`.
Probabilities are captured from the same inference that sampled the chosen action;
they sum to one up to floating-point error. Unavailable actions are omitted.
Records contain no bot cards, encoded observations, values, or future deck state.
GET restores the same completed-hand records; the next hand clears them.

Domain/validation errors return `{"error": {"code": "...", "message": "..."}}`:
`422` for malformed inputs, `409` for stale/illegal actions or lifecycle conflicts,
`404` for unknown/expired sessions, `429` for rate limits (with `Retry-After`
seconds), and `503` for capacity or internal failures. Limit rejection does not
advance the game. GET, DELETE, readiness, and static assets are exempt. Limits are
in-process and reset on restart; no forwarded IP header is trusted.
After an internal game failure, the affected session becomes unusable (`409`)
and can be deleted; create another session to resume play.

Session IDs are unguessable access tokens: there are no accounts. Do not share
them or record raw request URLs. Application logs use route templates, status,
request duration, and individual inference duration without private cards or IDs.

## Verification and hosting handoff

```sh
python -m pytest -q
python scripts/benchmarks/benchmark_api.py --output runs/api_timing.json
```

The tests cover checkpoint startup, complete real-model hands, settlement after
bot actions, all-ins/ties, filtered state, legal presets, revisions/concurrent
submissions, expiration/capacity, safe errors, and independent session state.

[Recorded HTTP measurements](../deployment/data/api_timing.json), December 6, 2026: M3 Pro, one
backend process, one Torch thread, 500 measured operations per case after ten
warm-up operations per session. The client reuses loopback HTTP/1.1 connections
and check/calls, starting another hand after termination. Session creation is
excluded; serialization, game progression/inference, transfer, and decoding are included.

| Concurrent sessions | Median request | p95 request |
|---|---:|---:|
| 1 | 1.61 ms | 3.31 ms |
| 10 | 15.75 ms | 26.54 ms |

The backend process peaked at 232.45 MiB RSS. These are local measurements on an
11-logical-CPU machine, not a cloud benchmark. Railway uses the CPU-only Docker
image, one worker/thread, and ten sessions. Start with one CPU/1 GB resource limits
and measure actual hosted memory/latency. Vercel receives only static assets and
forwards uncached API requests; the model stays on Railway.

Sessions live in process memory and expire after inactivity. Run one worker on
one instance; a restart/deployment loses active sessions. Multiple instances or
durable games require a shared session design. See [operations and verification](../deployment/README.md)
for dated hosted evidence, local measurements, and remaining host-account checks.
