# Setup

## Grader access

Play [the public app](https://poker-bot-plum.vercel.app/) without an account. The repository includes the trained model and all local evaluation dependencies; no Duke account, GTO Wizard key, or paid service is needed to run it locally. Public hosting uses Vercel and Railway, but graders do not need their own hosting accounts.

## Install and play locally

From the repository root, with Python 3.11 or newer (verified with Python 3.12.12):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m poker_bot.api
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) and select **Start game**. Use legal actions, then **Next hand** after settlement. Refresh restores the session in the same tab. After a hand, expand bot actions in **Hand history** to inspect their sampling probabilities. Bot cards are revealed after every completed hand, including folds.

The model loads once on CPU from `models/recovery_policy.pt`. The API explorer is available locally at `/docs`, and `/healthz` reports the served checkpoint hash. No Node build is needed for local play. A restart ends in-memory sessions; select **Start game** again.

## Verify the installation

```sh
python -m pip install -e '.[dev,analysis]'
python -m pytest -q
node --test tests/web_client.test.mjs tests/web_build.test.mjs
```

Node 20+ is only needed for browser-client tests and the Vercel static build. Python runtime dependencies are pinned in `pyproject.toml`; `requirements.txt` installs the package with API dependencies. Training/evaluation alone can use `python -m pip install -e .`.

## Held-out evaluation

```sh
python scripts/evaluation/evaluate.py --agent-a neural --checkpoint-a models/recovery_policy.pt --agent-b heuristic --stack-bb 200 --hands 1000 --output runs/trained_match.json
```

For the current-model comparison (200,000 hands, already recorded in the recovery report):

```sh
python scripts/evaluation/evaluate_suite.py --protocol docs/training/data/recovery_final_protocol.json --output-dir runs/recovery-evaluation
```

For the historical eight-match, 80,000-hand suite using the unchanged original checkpoints:

```sh
python scripts/evaluation/evaluate_suite.py --output-dir runs/evaluation
python scripts/evaluation/report_evaluation.py runs/evaluation --output-dir runs/evaluation-report
```

The report writes `data/` and `figures/` under its output directory. See [evaluation reproduction](docs/evaluation/RUNNING.md) for frozen settings, paired deals, individual matches, and timing commands. The tracked [results](docs/evaluation/README.md) distinguish validation from final testing. The separate [GTO Wizard runner](docs/evaluation/GTO_WIZARD.md) uses an API key only for external benchmarking.

## Training and cluster access

Training is optional for testing the project. [Training reproduction](docs/training/RUNNING.md) covers fixed-opponent PPO, self-play, Duke/Slurm setup, checkpoint retrieval, and resume. Duke commands require an authenticated `duke` SSH alias; CPU training runs locally. The included CPU-portable inference export requires neither cluster access nor a GPU. The [draw-feature continuation](docs/training/DRAW_WARMSTART.md) documents warm start, schema compatibility, and the completed experiment.

## Railway backend and Vercel frontend

1. Deploy the repository’s `Dockerfile` on Railway, with the repository root as service root. The included launcher reads `PORT`; no start-command override is needed.
2. Configure `/healthz` as the health check. Use one replica, one worker, one Torch thread, no app sleeping, and initially 1 CPU/1 GiB limits. Verify actual usage in the host dashboard.
3. Generate a Railway HTTPS domain and confirm `/healthz` reports the expected model hash. The Docker image caps active sessions at ten with a 30-minute idle timeout.
4. Import the same branch into Vercel using framework **Other** and repository root. Keep `vercel.json` build settings; do not install Python on Vercel.
5. Set `RAILWAY_BACKEND_URL` to the Railway HTTPS origin, without a path, for the relevant Vercel environments. Redeploy after changing it.
6. Verify the frontend’s `/healthz`, play complete hands, refresh, and run the smoke command below. Deploy the backend before a frontend that depends on new API fields.

```sh
python scripts/deployment/check_deployment.py --base-url https://poker-bot-plum.vercel.app --output runs/public-check.json
# Verify the post-hand probability field after the backend deployment finishes:
python scripts/deployment/check_deployment.py --base-url https://poker-bot-plum.vercel.app --require-review --output runs/public-review-check.json
```

The probe creates one temporary game, plays three hands, and deletes it. It retains no session IDs or cards. API responses are uncached; static assets use platform caching. The [operations guide](docs/deployment/README.md) covers rate limits, logs, monitoring checks, safe recovery, and deployment evidence. Configuration and response fields are in [the API contract](docs/architecture/API.md).
