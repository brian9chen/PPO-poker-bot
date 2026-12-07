# Neural Heads-Up Poker Agent

A heads-up No-Limit Texas Hold'em project with custom PyTorch PPO, parallel checkpoint-pool self-play, held-out evaluation, and a playable human-versus-model web app. Vercel frontend and Railway CPU backend deployment are configured; public verification remains pending.

## What it Does

This project investigates whether a neural network trained through PPO self-play can learn an effective heads-up poker strategy, and how it compares with conventional agents and an external poker AI benchmark. PokerKit simulates seeded hands with protected observations, nine discrete actions, and net returns in big blinds. Custom PPO trains a shared policy/value network against fixed baselines or a frozen checkpoint pool. CPU workers collect experience; optimization runs on CPU or CUDA, with resumable state and portable policy exports. Duke/Slurm tools submit jobs and retrieve verified checkpoints. Held-out CPU evaluation compares four checkpoints against random and heuristic opponents. A browser poker table connects to the FastAPI backend for human-versus-model hands at 200 BB using CPU inference, legal preset actions, protected cards, and cumulative results. Vercel/Railway deployment configuration is included; the public URL is pending. A separate resumable GTO Wizard benchmark runner supports external evaluation.

## Quick Start

From the repository root, using Python 3.11+ in a virtual environment:

```sh
python -m pip install -e '.[api,dev]'
python -m poker_bot.api
```

Open [the local table](http://127.0.0.1:8000/) and select **Start game**.
No training, account, Node build, or external API key is needed for local play.
Deploy Railway first, then configure Vercel with its backend URL; see
[SETUP.md](SETUP.md#railway-backend-and-vercel-frontend).

A trained 200 BB policy is included at `models/trained_policy.pt`:

```sh
python scripts/evaluate.py --agent-a neural --checkpoint-a models/trained_policy.pt --agent-b heuristic --stack-bb 200 --hands 1000 --output runs/trained_match.json
```

The API explorer is available at `http://127.0.0.1:8000/docs`. See [the API
contract](docs/API.md) for model identity and single-worker hosting constraints.

See [SETUP.md](SETUP.md) for setup, evaluation, and timing commands; the
[environment contract](docs/ENVIRONMENT.md), [policy contract](docs/POLICY.md),
and [training contract](docs/TRAINING.md) describe shared interfaces.

## Video Links

- Demo (3–5 minutes): pending.
- Technical walkthrough (5–10 minutes): pending.

## Evaluation

The Python and JavaScript suites cover rules/privacy, PPO, API behavior, safe
recovery, and static deployment/proxy routing.
Run `python -m pytest -q` and, with Node 20+,
`node --test tests/web_client.test.mjs tests/web_build.test.mjs`.
Three GPU/self-play runs completed **91.13 million learner decisions**; training curves and validation
selection are retained in the [trained-model handoff](docs/OVERNIGHT_TRAINING.md).
A separate [draw-feature continuation](docs/DRAW_WARMSTART.md) warm-starts from that selected model.

The frozen selected policy was then tested on **10,000 fresh hands per opponent**
at 200 BB. Results include paired-deal 95% confidence intervals:

| Opponent | Selected model bb/100 | 95% interval | Showdown win rate |
|---|---:|---:|---:|
| Heuristic | -4.41 | [-27.04, +18.22] | 38.93% (280 showdowns) |
| Random | +213.12 | [+100.34, +325.89] | 58.98% (757 showdowns) |

The random result is positive; the heuristic interval includes zero. The complete
**80,000-hand comparison** of initial/selected/specialist/final checkpoints,
return variance, position breakdowns, failure cases, plots, and reproduction
commands are in [held-out evaluation and error analysis](docs/EVALUATION.md).
The CPU-only Slurm array completed in 91 seconds including queue time.
GTO Wizard was skipped in that original evaluation after authentication failed.
A separate [resumable external benchmark](docs/GTO_WIZARD.md) now uses the frozen model.

## Repository Structure

The environment, agents, parallel self-play PPO, checkpoints, Duke launch tools,
held-out evaluation, game/session API, responsive frontend, tests, and timing
scripts are implemented. Vercel/Railway configuration is ready; hosted verification remains pending.

```text
PPO-poker-bot/
├── README.md                # Project overview, usage, videos, and results
├── SETUP.md                 # Installation and run instructions
├── ATTRIBUTION.md           # AI assistance and external resources
├── requirements.txt         # Editable installation of the Python package
├── pyproject.toml           # Package metadata and dependencies
├── .gitignore               # Local files and generated outputs
├── src/
│   ├── poker_bot/
│   │   ├── env/             # PokerKit environment, Gymnasium learner adapter
│   │   ├── agents/          # Baselines, policy/value network, shared inference
│   │   ├── training/        # Learner rollouts, PPO, reproducible training resume
│   │   ├── evaluation/      # Paired matches, metrics, offline decision traces
│   │   └── api/             # Game sessions and model-serving backend
│   └── web/                 # Human-versus-agent frontend
├── configs/                 # Reproducible training and evaluation settings
├── scripts/                 # Train, evaluate, profile, and launch entry points
├── tests/                   # Correctness and integration tests
├── data/                    # Data files or data-access utilities
├── models/                  # Selected checkpoints and model metadata
├── notebooks/               # Exploration and analysis
├── videos/                  # Demo and technical walkthrough
├── docs/                    # Submitted explanations, figures, and results
├── runs/                    # Generated logs and intermediate checkpoints; ignored
└── context/                 # Local project context, grading and session plans; ignored
```
