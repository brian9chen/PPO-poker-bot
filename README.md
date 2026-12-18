# PokerBot: A Compact Neural Network for Heads-Up Poker

A compact neural network learns heads-up poker through PPO self-play, with recorded evaluations and a web app for playing against it.

[Play the app](https://poker-bot-plum.vercel.app/) · [Setup](SETUP.md) · [Results and figures](docs/README.md)

## What it Does

Can a compact neural network learn useful heads-up No-Limit Texas Hold’em strategy through self-play? This project trains a PyTorch policy with a custom PPO implementation and frozen opponent pool, then tests it against heuristic and random agents. PokerKit handles poker rules; the project supplies protected observations, derived card and betting features, nine legal action presets, and chip-return rewards. A browser app lets people play the selected model at 200 BB and inspect its action probabilities after each hand. Vercel hosts the frontend and Railway serves the model on CPU. Training data comes from simulated play.

## Quick Start

Try [the hosted table](https://poker-bot-plum.vercel.app/), or run locally with Python 3.11+:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m poker_bot.api
```

Open [localhost:8000](http://127.0.0.1:8000/) and select **Start game**. No account, API key, GPU, or training run is needed. The included model is `models/recovery_policy.pt`. Stacks reset each hand; results accumulate for the session. See [SETUP.md](SETUP.md) for tests and reproduction.

## Video Links

- [Demo](https://www.youtube.com/watch?v=aP62L08mXo4)
- [Technical walkthrough](https://www.youtube.com/watch?v=clCudsg6cSc)

Both links and key timestamps are also in [`videos/`](videos/README.md).

## Evaluation

The selected recovery model uses 410 features, separate actor/critic networks, scaled learning rewards, and exploration over fold/call/raise types. It learned from 100,000 project-heuristic examples followed by **1,982,956 PPO decisions**. Validation selected the checkpoint before final testing.

The original and recovery models each played **50,000 fresh hands per opponent** at 200 BB: 200,000 hands total. Each deal was replayed with seats swapped.

| Opponent | Original bb/100 | Recovery bb/100 | Paired improvement [95% interval] |
|---|---:|---:|---:|
| Heuristic | -1.53 | +124.76 | +126.29 [+99.73, +152.85] |
| Random | +144.51 | +1,082.24 | +937.73 [+865.67, +1,009.79] |

The [recovery report](docs/training/RECOVERY.md) includes training curves, failure diagnosis, behavioral probes, return variance, showdown win rates, and reproduction commands. These simple opponents do not establish general poker strength or near-GTO play. Several changes were combined, so the comparison does not isolate their individual effects.

Earlier experiments remain available: [original training](docs/training/README.md), [80,000-hand evaluation and error analysis](docs/evaluation/README.md), and [draw-feature continuation](docs/training/DRAW_WARMSTART.md). The [partial GTO Wizard benchmarks](docs/evaluation/GTO_WIZARD.md) compare both models against the external opponent; recovery performed worse despite improving against the local baselines. [Inference timing](docs/evaluation/data/selected_policy_timing.json) describes the original model. [Current public checks](docs/deployment/README.md) verify the recovery model and app.

Poker research such as [DeepStack](https://arxiv.org/abs/1701.01724) motivates learning under hidden information. This project uses [PPO](https://arxiv.org/abs/1707.06347) to study a simpler direct policy-learning approach.

## Individual Contributions

This is Brian Chen’s individual project. I directed the design, experiments, and evaluation and recorded both videos. [ATTRIBUTION.md](ATTRIBUTION.md) describes substantial Codex assistance and external resources.

## Repository Structure

| Path | Contents |
|---|---|
| `src/poker_bot/`, `src/web/` | Environment, agents, PPO/self-play, evaluation, API, browser table |
| `configs/`, `scripts/`, `tests/` | Experiment settings, runnable tools, correctness checks |
| `models/` | Current policy, metadata, and historical evaluation checkpoints |
| `docs/` | Architecture, results, reproduction, deployment, and [figure index](docs/README.md#figures) |
| `videos/` | Links to both recordings |
