# Setup

## Install and play

The [public app](https://poker-bot-plum.vercel.app/) needs no account. To run locally, clone the repository and use Python 3.11+ from its root (verified with Python 3.12.12):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m poker_bot.api
```

Open [localhost:8000](http://127.0.0.1:8000/) and select **Start game**. Choose an available action, then **Next hand** after settlement. Refresh restores the current game in the same tab. Expand bot actions in **Hand history** after a hand to see their sampling probabilities.

The included `models/recovery_policy.pt` loads once on CPU. No API key, GPU, cluster account, or Node build is needed. `/healthz` identifies the checkpoint; `/docs` exposes the API contract. Sessions are held in memory, so restarting the server ends active games.

## Run checks

```sh
python -m pip install -e '.[dev,analysis]'
python -m pytest -q
node --test tests/web_client.test.mjs tests/web_build.test.mjs
```

Node 20+ is only needed for frontend tests and the Vercel build. `requirements.txt` installs the package and API dependencies; `pyproject.toml` pins runtime versions. Training/evaluation without the API can use `python -m pip install -e .`.

## Reproduce evaluation

A short match against the heuristic:

```sh
python scripts/evaluation/evaluate.py --agent-a neural --checkpoint-a models/recovery_policy.pt --agent-b heuristic --stack-bb 200 --hands 1000 --output runs/trained_match.json
```

The full recorded recovery comparison (200,000 hands):

```sh
python scripts/evaluation/evaluate_suite.py --protocol docs/training/data/recovery_final_protocol.json --output-dir runs/recovery-evaluation
```

The [recovery report](docs/training/RECOVERY.md#final-results) contains results and protocol details. [Evaluation reproduction](docs/evaluation/RUNNING.md) covers the original 80,000-hand suite, error-analysis figures, and inference timing. Only the optional [GTO Wizard benchmark](docs/evaluation/GTO_WIZARD.md) requires an external API key; it is separate from local evaluation and training.

## Reproduce training

[Training commands](docs/training/RUNNING.md) cover local CPU PPO, checkpoint resume, self-play, and Duke/Slurm. Cluster commands require an authenticated `duke` SSH alias. Training is optional: the submitted model and evaluation evidence are included.

## Deploy with Railway and Vercel

1. Deploy the root `Dockerfile` on Railway. The launcher reads `PORT`.
2. Use `/healthz` for readiness, one replica/worker, one Torch thread, and no app sleeping. Start with 1 CPU/1 GiB and review actual usage. The image caps sessions at ten with 30-minute idle expiry.
3. Generate an HTTPS backend domain and verify the checkpoint hash at `/healthz`.
4. Import the repository into Vercel with framework **Other** and repository root. Keep the `vercel.json` build settings.
5. Set `RAILWAY_BACKEND_URL` to the backend HTTPS origin, without a path, then redeploy.
6. Run the smoke check below. Deploy backend changes before a frontend that needs them.

```sh
python scripts/deployment/check_deployment.py --base-url https://poker-bot-plum.vercel.app --require-review --output runs/public-check.json
```

This creates, plays, and deletes one temporary game. See [deployment operations](docs/deployment/README.md) for logging, rate limits, recovery, and release checks.
