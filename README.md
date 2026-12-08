# Neural Heads-Up Poker Agent

[Play the public app](https://poker-bot-plum.vercel.app/) · [Setup](SETUP.md) · [Documentation](docs/README.md)

## What it Does

This project asks whether a compact neural network trained with PPO self-play can learn an effective heads-up No-Limit Texas Hold’em strategy against conventional agents. A custom PokerKit environment generates protected player observations, derived poker features, nine legal action presets, and rewards in big blinds. A custom PyTorch PPO trainer learns against a frozen checkpoint pool; validation selects a portable policy for independent evaluation and human-versus-model play at 200 BB. The browser table uses a Vercel frontend and Railway CPU backend. Completed hands expose the bot’s sampled action distributions through expandable history. No account, training run, or external API key is needed to play locally.

## Quick Start

Try [the hosted table](https://poker-bot-plum.vercel.app/), or run from the repository root with Python 3.11+:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m poker_bot.api
```

Open [the local table](http://127.0.0.1:8000/) and select **Start game**. The current checkpoint is `models/recovery_policy.pt`. Sessions reset stacks to 200 BB each hand and retain cumulative results; server restarts end active sessions. See [SETUP.md](SETUP.md) for verification and deployment.

## Video Links

- Demo, 3–5 minutes: **pending recording and direct link**.
- Technical walkthrough, 5–10 minutes: **pending recording and direct link**.

The [submission checklist and recording outline](docs/submission/CHECKLIST.md) track these remaining deliverables.

## Evaluation

The recovery policy adds explicit hand-strength features, separate actor/critic networks, and exploration over fold/call/raise types. It starts with project-heuristic supervision, then self-play PPO and a short calibration phase: **1,982,956 PPO decisions contributed to the selected weights**. The old model supplied neither initialization nor opponents.

The candidate was frozen using validation, then compared with the old model on **50,000 fresh hands per opponent and model** at 200 BB: 200,000 hands total, using seat-swapped deal pairs.

| Opponent | Old bb/100 | Current bb/100 | Paired improvement, 95% interval |
|---|---:|---:|---:|
| Heuristic | -1.53 | +124.76 | +126.29 [+99.73, +152.85] |
| Random | +144.51 | +1,082.24 | +937.73 [+865.67, +1,009.79] |

The [recovery report](docs/training/RECOVERY.md) includes formulas, losses, failure diagnosis, behavioral probes, variance, showdown rates, and reproduction. The model responds to cards and board context and uses calling; these toy opponents do not establish general poker strength or near-GTO play.

Historical evidence remains reproducible: the [original three-seed campaign](docs/training/README.md), [80,000-hand evaluation/error analysis](docs/evaluation/README.md), and unsuccessful [draw-feature continuation](docs/training/DRAW_WARMSTART.md). The [GTO Wizard benchmark](docs/evaluation/GTO_WIZARD.md) covers the old model only (2,020 hands before the author stopped it). [Earlier timing](docs/evaluation/data/selected_policy_timing.json) also describes the old model; current hosted checks are in [deployment operations](docs/deployment/README.md).

Poker is a meaningful imperfect-information learning problem: [DeepStack](https://arxiv.org/abs/1701.01724) provides related poker research, while [PPO](https://arxiv.org/abs/1707.06347) supplies the optimization method used here. This project evaluates a simpler direct policy-learning approach and does not reproduce DeepStack.

## Repository Structure

| Path | Purpose |
|---|---|
| `src/poker_bot/` | Environment, agents, PPO/self-play, evaluation, API |
| `src/web/` | Browser table and recoverable session client |
| `configs/`, `scripts/`, `tests/` | Reproduction settings, entry points, verification |
| `models/` | Served policy, metadata, evaluation reference checkpoints |
| `docs/` | Architecture, training, evaluation, deployment, submission evidence |
| `data/`, `notebooks/`, `videos/` | Course artifact locations; no external training dataset |
| `runs/`, `context/` | Ignored local outputs and planning; not grader evidence |

This is an individual project. See [ATTRIBUTION.md](ATTRIBUTION.md) for AI assistance and external resources, and the [rubric evidence matrix](docs/submission/SELF_ASSESSMENT.md) for the 103/100 target and remaining submission work.
