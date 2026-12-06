# Neural Heads-Up Poker Agent

A heads-up No-Limit Texas Hold'em project with custom PyTorch PPO, parallel checkpoint-pool self-play, Duke/Slurm CPU/GPU launch tools, and resumable checkpoints. Formal evaluation and the application remain pending.

## What it Does

This project investigates whether a neural network trained through PPO self-play can learn an effective heads-up poker strategy, and how it compares with conventional agents and an external poker AI benchmark. PokerKit simulates seeded hands with protected observations, nine discrete actions, and net returns in big blinds. Custom PPO trains a shared policy/value network against fixed baselines or a frozen checkpoint pool. CPU workers collect experience; optimization runs on CPU or CUDA, with resumable state and portable policy exports. Duke/Slurm tools submit jobs and retrieve verified checkpoints. Formal evaluation and a human-playable web application remain pending. GTO Wizard is reserved for independent evaluation.

## Quick Start

From the repository root, using Python 3.11+ in a virtual environment:

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/train.py --updates 4 --rollout-steps 256 --output-dir runs/quickstart
python scripts/evaluate.py --agent-a neural --checkpoint-a runs/quickstart/policy_latest.pt --agent-b heuristic --hands 100 --output runs/match.json
```

A trained 200 BB policy is included at `models/trained_policy.pt`:

```sh
python scripts/evaluate.py --agent-a neural --checkpoint-a models/trained_policy.pt --agent-b heuristic --stack-bb 200 --hands 1000 --output runs/trained_match.json
```

See [SETUP.md](SETUP.md) for setup, evaluation, and timing commands; the
[environment contract](docs/ENVIRONMENT.md), [policy contract](docs/POLICY.md),
and [training contract](docs/TRAINING.md) describe shared interfaces.

## Video Links

- Demo (3–5 minutes): pending.
- Technical walkthrough (5–10 minutes): pending.

## Evaluation

The suite passes 219 tests, covering environment rules/privacy, masked policies,
PPO objectives and gradients, exact CPU training resume, CLI exports, and paired-seat
matches. The [training smoke record](docs/training_smoke.json) contains four updates,
1,064 learner decisions, and 1,162 completed hands. Weights changed and the exported
policy completed a 100-hand diagnostic match; this establishes correctness rather
than strategic improvement. See [initial agent results and inference timing](docs/AGENT_RESULTS.md)
and the [simulation timing baseline](docs/ENVIRONMENT_PERFORMANCE.md).
The Part 2 comparisons used untrained neural agents and remain diagnostic references.
Formal trained-agent evaluation and the independent GTO Wizard benchmark remain pending.
The [Duke self-play smoke record](docs/duke_smoke.json) verifies CPU/CUDA updates,
pool promotion/eviction, resume, and CPU loading of GPU exports. See the
[self-play contract](docs/SELF_PLAY.md) and [Duke measurements](docs/DUKE_RESULTS.md).
The three main GPU/self-play runs completed 91.13 million learner decisions.
The selected earlier checkpoint scores +5.19 bb/100 against the heuristic
(95% interval -17.94 to +28.31) and +133.83 against random (+24.21 to +243.45),
using 10,000 validation hands per opponent at 200 BB. These data were used for
selection, so they are not independent final tests. See the
[trained-model handoff](docs/OVERNIGHT_TRAINING.md) for the checkpoint, curves,
selection tradeoff, reproducible settings and remaining evaluation work.

## Repository Structure

The environment, agents, parallel self-play PPO, checkpoints, Duke launch tools,
diagnostic matches, tests, and timing scripts are implemented. Formal evaluation,
API, and frontend remain pending.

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
