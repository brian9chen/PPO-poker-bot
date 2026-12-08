# Deployment operations and verification

The public table is [poker-bot-plum.vercel.app](https://poker-bot-plum.vercel.app/). Vercel serves static assets and proxies same-origin `/sessions` and `/healthz` requests to Railway. Railway loads the frozen CPU policy once. [Setup](../../SETUP.md#railway-backend-and-vercel-frontend) describes deployment, and [the API contract](../architecture/API.md) defines configuration.

## Current evidence

- [Public smoke check](data/public_validation.json): public model identity, assets, safe errors, complete hands, session recovery, deletion, and sequential client-observed latency. Its feature flag records whether that deployed version supports post-hand review.
- [Local finish-up verification](data/finishup_validation.json): clean installation, tests, post-hand distributions, limiter behavior, and browser checks for this branch. New features require deployment before they can be claimed as hosted.
- [Earlier split-hosting checks](data/hosting_checks.json): local Docker/proxy verification, not a public-host measurement.
- [API benchmark](data/api_timing.json): historical localhost latency and memory; [Render-era check](data/render_validation.json): historical constrained Linux emulation.

The current model is the [validated recovery policy](../training/RECOVERY.md), SHA-256 `817f0a12058742970e98579143626db870dff306dd24d490940e500dc315f8b5`. The dated public smoke record identifies the model actually served when checked. Do not infer Railway CPU/RAM utilization, configured health-check policy, replica count, or alerting from a successful public request. Those account settings and dashboard metrics require a separate host inspection.

## Rate limits and errors

The finish-up backend uses bounded, thread-safe token buckets: new sessions share a global 10/minute allowance with burst 3; each session allows 120 mutations/minute with burst 20. Configure `POKER_CREATE_PER_MINUTE`, `POKER_CREATE_BURST`, `POKER_MUTATION_PER_MINUTE`, and `POKER_MUTATION_BURST`. All values must be positive integers. Limits reset on process restart. No client-supplied IP header is trusted.

Rejected requests receive uncached `429` JSON with `Retry-After` seconds. The browser waits for a deliberate retry and never automatically repeats a bet. GET recovery, deletion, readiness, and static assets remain available. Expiration and the ten-session Docker capacity bound memory independently of request limits.

Validation/lifecycle errors use safe JSON. Unexpected failures invalidate the affected game and return a generic message; the client deletes failed sessions or lets them expire. Checkpoint/schema/hash errors prevent startup rather than serving another policy.

## Operational checks

Run `python scripts/deployment/check_deployment.py --base-url https://poker-bot-plum.vercel.app` for a bounded health/play/recovery check. Add `--require-review` after deploying this branch. The command exits nonzero on failure and deletes its smoke game. It is an on-demand probe; no recurring monitor or alert service is configured by this repository.

In Railway logs, verify `model_ready` and the expected hash. Review `request` status and `duration_ms`, `policy_inference`, `request_failed`, and `session_failed`. Investigate repeated 5xx errors, sustained latency increases, and capacity rejections; frequent 429 responses indicate the configured request budget is being reached. Platform CPU/RAM/restart metrics distinguish resource pressure from network delay. Keep URL-bearing access logs disabled because session IDs grant access to games; do not log cards, seeds, raw payloads, or capability URLs.

For a failed readiness check, inspect startup logs and the pinned model hash first. For session capacity, allow idle expiry or delete unused games. For an individual failed game, start a new session. Keep one worker/replica because sessions live in process memory; restarts end games. Persistent games and horizontal scaling require a separate shared-storage design.

## Releases and model changes

Deploy the backend first, then the frontend. Confirm model identity and complete smoke hands after each release. Keep the previous deployment available for rollback. A model replacement must include compatible encoder/action metadata, updated `POKER_MODEL_SHA256` and Docker hash, independent evaluation evidence, and a restart. The overnight experiment branches must not silently replace the submitted policy or reuse the existing final-test results as new-model evidence.
