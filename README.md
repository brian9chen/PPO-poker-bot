# Neural Heads-Up Poker Agent

A heads-up No-Limit Texas Hold'em project targeting custom PyTorch PPO and checkpoint-based self-play. Current status: tested environment, baseline agents, untrained policy/value network, checkpoints, and match runner. Training and the application remain to be implemented.

## What it Does

This project investigates whether a neural network trained through PPO self-play can learn an effective heads-up poker strategy, and how it compares with conventional agents and an external poker AI benchmark. The implemented PokerKit environment simulates seeded hands with protected observations, nine discrete actions, and net returns in big blinds. Random, rule-based, and untrained neural agents can play reproducible matches; neural inference and checkpoints are ready for PPO. Next steps are training the policy and exposing it through a human-playable web application. GTO Wizard is reserved for independent evaluation.

## Quick Start

From the repository root, using Python 3.11+ in a virtual environment:

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/evaluate.py --hands 100 --output runs/match.json
```

See [SETUP.md](SETUP.md) for setup, evaluation, and timing commands; the
[environment contract](docs/ENVIRONMENT.md) and [policy contract](docs/POLICY.md)
describe shared interfaces.

## Video Links

- Demo (3–5 minutes): pending.
- Technical walkthrough (5–10 minutes): pending.

## Evaluation

The suite passes 157 tests, covering environment rules/privacy, baseline legality,
masked neural decisions and gradients, checkpoint round-trips, and paired-seat
matches. See [initial agent results and inference timing](docs/AGENT_RESULTS.md)
and the [simulation timing baseline](docs/ENVIRONMENT_PERFORMANCE.md).
Neural agents remain untrained; the initial comparisons are diagnostic references.
Formal trained-agent evaluation and the independent GTO Wizard benchmark remain pending.

## Repository Structure

The environment, agents, checkpoints, diagnostic match runner, tests, and timing
scripts are implemented. Training, formal evaluation, API, and frontend are scaffolded.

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
│   │   ├── env/             # PokerKit environment, observations, legal actions
│   │   ├── agents/          # Baselines, policy/value network, shared inference
│   │   ├── training/        # Rollouts, PPO, self-play, checkpoint management
│   │   ├── evaluation/      # Match runner, metrics, external benchmark adapter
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
