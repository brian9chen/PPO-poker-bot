# Setup

Run these commands from the repository root with Python 3.11 or newer available.

1. Create and activate a virtual environment:

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the editable package and test dependencies:

   ```sh
   python -m pip install -e '.[api,dev]'
   ```

3. Verify the package can be imported:

   ```sh
   python -c "import poker_bot; print(poker_bot.__name__)"
   ```

4. Run correctness tests:

   ```sh
   python -m pytest -q
   ```

For training/evaluation without API or test dependencies, use
`python -m pip install -r requirements.txt`. For API serving alone, install `.[api]`.
Runtime versions are PokerKit 0.7.8, NumPy 2.3.5, PyTorch 2.15.0, and Gymnasium 1.4.0.
Verified in Python 3.12.12: 270 Python tests pass with
pytest 9.2.0, and `python -m pip check` reports no conflicts.
The browser client and deployment build have 19 dependency-free tests: with
Node 20+, run `node --test tests/web_client.test.mjs tests/web_build.test.mjs`.
Node is needed for the Vercel build/tests, not for local play or backend serving.

## Play locally

```sh
python -m poker_bot.api
```

Open [the poker table](http://127.0.0.1:8000/), select **Start game**, and use the
legal action buttons. **Next hand** resets stacks to 200 BB while keeping your
session result. Refreshing restores the table within the same browser tab. Bot
cards remain hidden until showdown. The checkpoint loads once on CPU.
The API explorer remains at `http://127.0.0.1:8000/docs`.

Use `--host 0.0.0.0` when a host requires an external bind address and `--port`
or `PORT` for its assigned port. The launcher uses one worker because sessions
are in memory; restarting loses active games. Do not enable URL-bearing access
logs: session IDs grant access to their game.

Configuration, endpoints, model replacement, and latency reproduction are in
[API.md](docs/API.md).

## Railway backend and Vercel frontend

Use the same GitHub repository for both projects. Merge the deployment commits
into `main` before importing it, or explicitly deploy their feature branch.
Public deployment verification remains pending until both services are live.

### 1. Deploy Railway first

1. Sign in to [Railway](https://railway.com/), enable Hobby, and select
   **New Project → Deploy from GitHub repo**. Choose this repository and the branch
   containing `Dockerfile`. Keep the service root at the repository root.
2. Railway detects `Dockerfile` and runs the included start command. No build or
   start command override is needed. The launcher reads Railway's `PORT`.
3. In service settings, set the health-check path to `/healthz`, keep **one replica**,
   and leave **Serverless/App Sleeping disabled**. Start with resource limits of
   one CPU and 1 GB RAM; these are limits, not reserved usage.
4. Under **Settings → Networking**, select **Generate Domain**. Open the generated
   HTTPS URL followed by `/healthz`. It should report `ready`, `device=cpu`, and
   the checkpoint hash listed in [API.md](docs/API.md).
5. Copy the backend's HTTPS origin, such as `https://your-service.up.railway.app`.
   Use the origin alone, without `/healthz` or another path.

The Docker image pins Python 3.12.12, CPU-only PyTorch 2.15.0, the current model
hash, one Torch thread, a ten-session cap, and a 30-minute idle session timeout.
`scripts/build_backend.sh` verifies the checkpoint and assets during the build.
The restricted Docker context excludes credentials and training outputs.
[Railway Docker deployment](https://docs.railway.com/builds/dockerfiles).

Hobby starts at $5/month with $5 of usage included; usage above that is extra.
Paid always-on hosting still loses in-memory games during restarts/redeploys.
Do not enable multiple workers or replicas without shared session storage.
[Pricing](https://docs.railway.com/pricing/plans),
[Serverless behavior](https://docs.railway.com/deployments/serverless).

### 2. Deploy the frontend on Vercel

1. Sign in to [Vercel](https://vercel.com/), select **Add New → Project**, and import
   the same repository and deployment branch.
2. Use **Other** as the framework preset and leave **Root Directory** at the
   repository root. Keep the commands from `vercel.json`; leave Output Directory
   override off. This deploys static assets, not the Python application.
3. Add **RAILWAY_BACKEND_URL** as an environment variable for **Production and
   Preview**, using the HTTPS origin copied from Railway.
4. Select **Deploy**, open the generated frontend URL, and play several hands.
   Refresh to confirm session restoration, then open `/healthz` on the Vercel
   URL to confirm that the proxy reaches the expected model.
5. Record the verified frontend URL in the README and retain the backend URL for
   operational checks. Changing `RAILWAY_BACKEND_URL` requires a Vercel redeploy.

The dependency-free Node build copies only the webpage, CSS, and JavaScript into
`.vercel/output` and generates API proxy routes using that environment variable.
The install command checks Node without installing Python dependencies. Missing
or invalid backend origins fail the build. API requests keep the same browser
origin, preserve their methods/bodies, and use `Cache-Control: no-store`; no CORS
configuration or frontend runtime functions are required.
[Vercel Build Output configuration](https://vercel.com/docs/build-output-api/configuration).

To inspect the frontend build locally, with Node 20+:

```sh
RAILWAY_BACKEND_URL=https://your-service.up.railway.app node scripts/build_frontend.mjs
node --test tests/web_client.test.mjs tests/web_build.test.mjs
```

The normal local table at `http://127.0.0.1:8000/` does not require this build or
an environment URL: FastAPI still serves the frontend locally.

Check backend logs for `model_ready` with the expected hash. Application logs use
route templates, status, and timings; raw session URLs and private cards are
omitted. Verify platform logs, readiness, session recovery, and complete hands on
the public deployments before claiming hosted operational results. The earlier
[0.1-CPU/512-MiB local check](docs/render_validation.json) remains historical
Linux-emulation evidence; it is not a Railway performance measurement.
[Split-hosting checks](docs/hosting_checks.json) record the new Dockerfile running
on a non-default port with one CPU/1 GiB limits, five complete real-model hands
through the generated routes, session restoration, cache headers, deletion, and
browser module loading/fold/refresh checks. These are local checks, not a public
Vercel or Railway deployment.

## Fixed-opponent PPO

```sh
python scripts/train.py --config configs/ppo_fixed.json --updates 4 --rollout-steps 256 --output-dir runs/part3_smoke
python scripts/evaluate.py --agent-a neural --checkpoint-a runs/part3_smoke/policy_latest.pt --agent-b heuristic --hands 100 --seed 10000 --output runs/part3_smoke/match.json
python scripts/train.py --resume runs/part3_smoke/training_latest.pt --updates 8
```

`--updates` is the total target, including completed updates on resume. Defaults
are 100 updates, 2,048 learner decisions per batch, eight synchronous environments,
100 BB, heuristic opponent, seed 0, CPU, and one Torch thread. Collection finishes
active hands after reaching the decision target, so batch sizes can exceed it.
Use `--opponent random`, `--stack-bb 200`, or an available `--device cuda` as needed.
CPU/CUDA self-play smoke execution is verified on Duke; see [SELF_PLAY.md](docs/SELF_PLAY.md).

Each run saves `run_config.json`, `metrics.jsonl`, `training_latest.pt` for resume,
and `policy_latest.pt` for evaluation/serving. A fresh run requires an empty output
directory. Resume can continue in the checkpoint directory or an empty new one;
only device and target updates may change. Exact CPU replay requires the same
code, dependencies, hardware behavior, and thread count. See [TRAINING.md](docs/TRAINING.md).

## Parallel self-play on Duke

The completed campaign and included `models/trained_policy.pt` are described in
[the overnight handoff](docs/OVERNIGHT_TRAINING.md). Duke access is needed to run
new training, not to load or evaluate that CPU-portable export.

The `duke` SSH alias must already authenticate without a password prompt. Sync
the current source before submitting; output prints a content-addressed release.
Setup installs Python 3.12.12 and the pinned CUDA-capable dependencies in scratch,
then executes the initial CPU/GPU smoke checks on a compute node. Run setup once,
and avoid replacing its shared environment during active jobs.

```sh
python scripts/duke.py sync
python scripts/duke.py setup --workers 4 --gpu-type a6000 --hours 1
python scripts/duke.py smoke --workers 4 --gpu-type a6000 --hours 1
python scripts/duke.py benchmark --workers 16 --gpu-type a6000 --hours 3
python scripts/duke.py pilot --workers 16 --gpu-type a6000 --hours 2
python scripts/duke.py status
```

Wait for each correctness gate before proceeding to the next. GPU types are
selected explicitly (`a5000` is also supported); availability and queue estimates
change. Use `--test-only` for scheduler estimates without submitting. Every job
uses one node, one task, `workers + 1` CPUs, 32 GB RAM, and at most one GPU.
Slurm CPU units can include SMT threads; scaling is measured by worker count.
The benchmark keeps a 17-CPU allocation; the pilot verifies production resources.

Fetch completed runs using the printed job ID:

```sh
python scripts/duke.py fetch integrated-JOBID
python scripts/duke.py fetch benchmark-JOBID
python scripts/duke.py fetch pilot-JOBID
python scripts/estimate_training.py --benchmark runs/duke/benchmark-JOBID/benchmark.json --pilot runs/duke/pilot-JOBID --workers 16 --output runs/duke/estimate.json
python -m pip install -e '.[analysis]'
python scripts/plot_training.py runs/duke/pilot-JOBID --output runs/duke/pilot_curves.png
```

The estimate includes checkpoint/validation overhead and a conservative margin;
queue time is reported separately. After reviewing it, submit the three-seed
array explicitly, choosing updates/resources from that report:

```sh
python scripts/duke.py train --workers 16 --gpu-type a6000 --updates 916 --hours 4 --test-only
# Remove --test-only only when ready to launch the main campaign.
python scripts/duke.py fetch main-ARRAYJOBID
python scripts/duke.py resume --checkpoint /usr/xtmp/NETID/ppo-poker-bot/runs/RUN/training_latest.pt --workers 16 --gpu-type a6000 --updates 916 --hours 4
```

After the campaign, confirm each seed's top two retained checkpoints on 10,000
common validation hands and write `models/selected/`:

```sh
python scripts/select_policy.py runs/duke/main-ARRAYJOBID/seed-{0,1,2}
```

This is model selection, not Part 5's independent final test.
The helper ranks by heuristic score alone. The completed campaign's cross-opponent
check led to the balanced selection documented in the handoff; use
`models/trained_policy.pt` as the frozen starting model for Part 5.

Use `--device cpu` for CPU-only production if its measured runtime plus queue
delay is preferable. The self-play configuration fixes 200 BB and uses a bounded
pool; two resume generations and periodic exports bound disk use. Rollouts stay
in memory. Retrieve important results because Duke scratch is not backed up.
See [SELF_PLAY.md](docs/SELF_PLAY.md) for checkpoint and sampling behavior.

## Held-out evaluation

The frozen protocol in `configs/evaluation.json` compares four retained policies
against heuristic/random opponents at 200 BB, with 10,000 hands per matchup.
Run locally, or submit CPU-only Slurm jobs using the existing Duke environment:

```sh
python scripts/evaluate_suite.py --output-dir runs/evaluation
python scripts/duke.py sync
python scripts/duke.py evaluate --pilot
# After checking the pilot, submit the eight-match array:
python scripts/duke.py evaluate
python scripts/duke.py fetch evaluation-ARRAYJOBID
python -m pip install -e '.[analysis]'
python scripts/report_evaluation.py runs/duke/evaluation-ARRAYJOBID --output-dir docs
```

Use either the local or Slurm run; the local command runs the whole suite.
Each Slurm task requests one CPU, 4 GiB, and ten minutes, with at most four tasks
at once. Completed outputs are hash-verified and skipped on rerun. Use
`--case-index 0` through `7` to repeat a single local matchup. See
[results and failure analysis](docs/EVALUATION.md) for metric definitions and evidence.
No key or external service is needed to reproduce this simulator evaluation.
See the separate [GTO Wizard runner](docs/GTO_WIZARD.md) for external benchmarking.

## Individual matches and checkpoints

```sh
python scripts/evaluate.py --agent-a heuristic --agent-b random --hands 1000 --output runs/match.json
python scripts/evaluate.py --agent-a neural --agent-b heuristic --stack-bb 200 --hands 1000 --output runs/neural_match.json
```

The second command uses an untrained neural policy. Each deal is played twice
with the agents swapping seats; hand counts must be positive and even. Defaults
are 100 BB, seed 0, CPU, and one Torch thread. `--seed` controls deals and agent
sampling; `--model-seed` controls untrained initialization. `--deterministic`
uses argmax actions for neural agents. Reports include returns, paired confidence
intervals, variance, showdown rates/counts, and position/action breakdowns.
`--record-actions` retains terminal cards and decision traces for offline analysis.
Terminal evaluator records contain both players' cards and must not be exposed
directly as a human-player API response.

To verify checkpoint-backed play with initial, untrained weights:

```sh
python -c "from poker_bot.agents import PolicyAgent, save_policy; save_policy(PolicyAgent.untrained(), 'runs/initial_policy.pt')"
python scripts/evaluate.py --agent-a neural --checkpoint-a runs/initial_policy.pt --hands 100 --output runs/checkpoint_match.json
```

Load PPO exports through the same checkpoint arguments.
See [the policy contract](docs/POLICY.md) for batch inference and checkpoint APIs.

## Simulation timing and profiling

```sh
python scripts/benchmark_env.py --output runs/environment_timing.json
python scripts/benchmark_env.py --hands 200 --trials 1 --profile runs/environment.prof
python scripts/benchmark_policy.py --checkpoint models/trained_policy.pt --output runs/selected_policy_timing.json
python -c "import pstats; pstats.Stats('runs/environment.prof').strip_dirs().sort_stats('cumulative').print_stats(20)"
```

The default timing uses 100 warm-up hands and three trials of 2,000 hands per
workload (random-legal/check-call) at 100/200 BB. Output includes hardware,
versions, seeds, elapsed time, hands/second, and decisions/second. Profile collection
is a separate pass, excluded from reported throughput. Adjust `--stack-bb`,
`--workload`, `--hands`, `--warmup`, `--trials`, and `--seed` as needed.

## Policy inference timing

```sh
python scripts/benchmark_policy.py --output runs/policy_timing.json
```

This measures forward-only and encoding-plus-inference for batches 1/32/128,
using 100 warm-up iterations and three trials of 1,000 iterations. Observations
are collected before timing; the latter mode includes masking, sampling, and
output conversion. Use `--iterations`, `--warmup`, `--trials`, `--batch-sizes`,
`--threads`, `--device`, and `--seed` to change settings. GPU timings synchronize
the selected device. Results are separate from complete-hand throughput.
