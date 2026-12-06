# Neural Heads-Up Poker Agent

A heads-up No-Limit Texas Hold'em project using a custom PyTorch PPO agent and checkpoint-based self-play. Current status: repository scaffold.

## What it Does

This project investigates whether a neural network trained through PPO self-play can learn an effective heads-up poker strategy, and how it compares with conventional agents and an external poker AI benchmark. The planned system uses PokerKit for game mechanics, trains on simulated hands using only player-visible information, and exposes the trained policy through a human-playable web application. GTO Wizard is reserved for independent evaluation.

## Quick Start

From the repository root, install the package scaffold:

```sh
python -m pip install -r requirements.txt
```

See [SETUP.md](SETUP.md) for virtual environment setup. Training and application commands will be added with their implementations.

## Video Links

- Demo (3–5 minutes): pending.
- Technical walkthrough (5–10 minutes): pending.

## Evaluation

No experiments have been run. Planned evaluation covers returns in bb/100 against local baselines and previous checkpoints, independent GTO Wizard results, and inference latency and simulation throughput.
