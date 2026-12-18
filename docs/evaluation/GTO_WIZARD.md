# GTO Wizard benchmark

The research API runner evaluates a frozen policy at 200 BB using
stochastic CPU inference and one Torch thread. It defaults to five concurrent hands. It does
not train or select a checkpoint. Keep the API key exclusive to this runner.

Install in the implementation checkout and supply an ignored credentials file:

```sh
python -m pip install -e '.[gto,dev,api]'
python scripts/benchmarks/benchmark_gto_wizard.py --env-file /path/to/.env --output-dir runs/gto-wizard --concurrency 1 --stop-after 20
python scripts/benchmarks/benchmark_gto_wizard.py --env-file /path/to/.env --output-dir runs/gto-wizard --resume --stop-after 100
# After inspecting the pilot, continue toward 10,000 total hands on macOS:
python scripts/benchmarks/benchmark_gto_wizard.py --env-file /path/to/.env --output-dir runs/gto-wizard --resume --detach
```

`GTO_WIZARD_API_KEY` in the process environment takes precedence over the file.
`--detach` starts an independent session under `caffeinate -is`; keep the Mac
plugged in, lid open, and online. Read `progress.json` for current counts,
heartbeat, PID, retry count, and ETA. `runner.log` records failures and progress;
`launcher.pid` identifies the detached launch process. The same command without `--detach` runs
in the foreground. Send SIGTERM to the Python PID in `progress.json` to stop
starting hands and drain active hands. Resume with the same settings and directory.
`--deadline 2026-12-18T17:00:00Z` stops API activity at the cutoff and exports partial
results, retaining unfinished hands and unresolved requests without replaying them.
For a different model, use `--checkpoint` and a fresh output directory after the
previous run has drained. The startup account baseline is subtracted from totals;
the local hand journal and metrics remain separate even when the key is reused.

The SQLite journal records requests before sending, decisions and sampling state,
responses, and unique hand completions. Resume verifies the model, policy source, key,
seed, and target. Concurrency and pilot stopping points may change. An unchanged action after a transport timeout, or an unresolved hand creation,
stops the run: this API has no
idempotency token or completed-hand lookup, so blindly retrying could alter the
benchmark or exceed its target. Accepted actions with advanced states and lost
terminal responses are reconciled against unfinished hands and aggregate totals.
Missing terminal details remain explicitly marked. Aggregate scoring may lag confirmed
terminal responses; final reconciliation waits for it. Operational source updates
are accepted only when committed history proves the policy code is unchanged. Do not edit the journal to
force a retry.

HTTP 502/503/504 are retried after state reconciliation, following the official
client; transport timeouts without evidence of acceptance remain conservative.
Retries have separate per-hand deadlines so an unavailable hand does not pause
healthy hands. Transient failures use backoff and respect `Retry-After`; authentication, state
translation, and unresolved reconciliation errors stop with saved evidence.
GTO Wizard currently limits usage to 10,000 hands daily, 25,000 weekly, and 50,000
monthly per user/game, with UTC resets. Pilot hands count toward the target.
See the [API contract](https://researcher.gtowizard.com/docs) and
[published limits](https://benchmark.gtowizard.com/).

At a pilot stop or completion, `report.md` and `summary.json` contain raw/AIVAT
returns, independent-hand confidence intervals, position and ending breakdowns,
and API aggregates. `hands.jsonl` and `decisions.jsonl` retain response and action
evidence; `manifest.json` identifies source, model, seed, runtime, and libraries.
Intervals from observed hands exclude missing terminal records. API AIVAT standard
error is reported separately when its aggregate covers exactly this run. External
deals cannot be reproduced from the policy sampling seed.

The earlier simulator evaluation remains separate, including its historical failed
GTO Wizard authentication. Avoid interpreting a small pilot as a performance result.

The [100-hand pilot audit](data/gto_wizard_pilot.json) verifies all recorded requests
against the frozen model, including both positions and all four streets.
Production uses concurrency 20 within the official client limit after the
five-concurrent pilot showed API-limited throughput.

## Original model

The author stopped the target run at **2,020 of 10,000 hands**, with no unfinished
hands or missing terminal records. Frequent upstream HTTP 503 responses limited
throughput. [Partial results](data/gto_wizard_results.json) retain returns,
uncertainty, model identity, and record coverage. This is a partial external
benchmark of the original policy; the draw-feature model was not used.

## Recovery model

The author stopped a separate recovery run at **1,639 of 10,000 hands** on
December 18, 2026 UTC. All hands have terminal records, and none remain unfinished.
The run used `models/recovery_policy.pt`, SHA-256
`817f0a12058742970e98579143626db870dff306dd24d490940e500dc315f8b5`, seed 23,000,000,
and concurrency 20. Frequent upstream HTTP 503 responses limited throughput.
The model stayed frozen throughout the run.

| Model | Hands | Raw bb/100 [95% interval] | AIVAT bb/100 [95% interval] |
|---|---:|---:|---:|
| Original | 2,020 | -54.20 [-101.49, -6.92] | -90.81 [-116.84, -64.79] |
| Recovery | 1,639 | -211.92 [-346.21, -77.63] | -164.93 [-200.22, -129.64] |

The AIVAT difference (recovery minus original) is **-74.12 bb/100**, with an
approximate independent-run 95% interval of **[-117.97, -30.27]**. External deals
are independent rather than paired, and both runs stopped short of their target.
This partial comparison favors the original policy against GTO Wizard, despite
recovery's improvement against the local heuristic and random baselines.

[Recovery results and provenance](data/gto_wizard_recovery_results.json) retain
the run's metrics, coverage, checkpoint identity, and account baseline.
[Per-hand returns](data/gto_wizard_recovery_returns.csv.gz) reproduce its means
and independent-hand intervals using `100 * (mean +/- 1.96 * sample_sd / sqrt(n))`.
Both models used the same API key; the previous 2,020 hands are excluded from the
recovery journal and metrics. The original results remain unchanged.
