# Neural Heads-Up Poker Agent

A heads-up No-Limit Texas Hold'em project targeting custom PyTorch PPO and checkpoint-based self-play. Current status: tested PokerKit environment; agents, training, and application remain to be implemented.

## What it Does

This project investigates whether a neural network trained through PPO self-play can learn an effective heads-up poker strategy, and how it compares with conventional agents and an external poker AI benchmark. The implemented PokerKit environment simulates seeded hands with protected player observations, nine discrete actions, and net returns in big blinds. Next steps are training the policy and exposing it through a human-playable web application. GTO Wizard is reserved for independent evaluation.

## Quick Start

From the repository root, using Python 3.11+ in a virtual environment:

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
```

See [SETUP.md](SETUP.md) for setup and timing/profiling commands, and the
[environment contract](docs/ENVIRONMENT.md) for usage, observations, actions, and rewards.

## Video Links

- Demo (3–5 minutes): pending.
- Technical walkthrough (5–10 minutes): pending.

## Evaluation

Environment verification passes 66 tests, including 1,000 seeded random-legal hands,
fixed-deck outcomes, and hidden-information isolation. See the
[simulation timing baseline](docs/ENVIRONMENT_PERFORMANCE.md) for measured throughput.
No agents have been trained or strategically evaluated yet. Planned evaluation covers
bb/100 against local baselines and checkpoints, independent GTO Wizard results,
and inference latency.

## Repository Structure

The environment, tests, and timing script are implemented; other components are scaffolded.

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
