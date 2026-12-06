# Neural Heads-Up Poker Agent

A heads-up No-Limit Texas Hold'em project with custom PyTorch PPO against fixed opponents, resumable training, and checkpoint-backed matches. Self-play and the application remain to be implemented.

## What it Does

This project investigates whether a neural network trained through PPO self-play can learn an effective heads-up poker strategy, and how it compares with conventional agents and an external poker AI benchmark. The PokerKit environment simulates seeded hands with protected observations, nine discrete actions, and net returns in big blinds. A Gymnasium adapter feeds learner decisions to custom PPO; training updates the shared policy/value network against a fixed heuristic or random opponent and saves resumable state plus portable policies. Random, rule-based, and checkpoint-backed neural agents can play reproducible matches. Next steps are checkpoint-pool self-play and a human-playable web application. GTO Wizard is reserved for independent evaluation.

## Quick Start

From the repository root, using Python 3.11+ in a virtual environment:

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/train.py --updates 4 --rollout-steps 256 --output-dir runs/quickstart
python scripts/evaluate.py --agent-a neural --checkpoint-a runs/quickstart/policy_latest.pt --agent-b heuristic --hands 100 --output runs/match.json
```

See [SETUP.md](SETUP.md) for setup, evaluation, and timing commands; the
[environment contract](docs/ENVIRONMENT.md), [policy contract](docs/POLICY.md),
and [training contract](docs/TRAINING.md) describe shared interfaces.

## Video Links

- Demo (3–5 minutes): pending.
- Technical walkthrough (5–10 minutes): pending.

## Evaluation

The suite passes 204 tests, covering environment rules/privacy, masked policies,
PPO objectives and gradients, exact CPU training resume, CLI exports, and paired-seat
matches. The [training smoke record](docs/training_smoke.json) contains four updates,
1,064 learner decisions, and 1,162 completed hands. Weights changed and the exported
policy completed a 100-hand diagnostic match; this establishes correctness rather
than strategic improvement. See [initial agent results and inference timing](docs/AGENT_RESULTS.md)
and the [simulation timing baseline](docs/ENVIRONMENT_PERFORMANCE.md).
The Part 2 comparisons used untrained neural agents and remain diagnostic references.
Formal trained-agent evaluation and the independent GTO Wizard benchmark remain pending.

## Repository Structure

The environment, agents, fixed-opponent PPO, checkpoints, diagnostic match runner,
tests, and timing scripts are implemented. Self-play, formal evaluation, API, and frontend remain pending.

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
