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

Open [the local table](http://127.0.0.1:8000/) and select **Start game**. The trained checkpoint is included at `models/trained_policy.pt`. Sessions reset stacks to 200 BB each hand and retain cumulative results; server restarts end active sessions. See [SETUP.md](SETUP.md) for verification and deployment.

## Video Links

- Demo, 3–5 minutes: **pending recording and direct link**.
- Technical walkthrough, 5–10 minutes: **pending recording and direct link**.

The [submission checklist and recording outline](docs/submission/CHECKLIST.md) track these remaining deliverables.

## Evaluation

Three CUDA/self-play runs completed **91,125,822 learner decisions**. Seed 1, update 250 was selected using validation against both heuristic and random opponents; later checkpoints regressed. The frozen model then played **10,000 fresh hands per opponent** at 200 BB:

| Opponent | Model bb/100 | Paired-deal 95% interval | Showdown win rate |
|---|---:|---:|---:|
| Heuristic | -4.41 | [-27.04, +18.22] | 38.93% (280 showdowns) |
| Random | +213.12 | [+100.34, +325.89] | 58.98% (757 showdowns) |

The model beats random play on this test; the heuristic interval includes zero. The [80,000-hand evaluation](docs/evaluation/README.md) compares four checkpoints and reports return variance, position/action plots, failure cases, and uncertainty. The [training report](docs/training/README.md) explains opponent specialization and checkpoint selection. These results do not establish convergence or near-GTO strength. The original evaluation skipped GTO Wizard after authentication failed. A later [external benchmark](docs/evaluation/GTO_WIZARD.md) recorded 2,020 hands before the author stopped the 10,000-hand target run.

A separate [draw-feature continuation](docs/training/DRAW_WARMSTART.md) added flush/straight inputs and trained for 30.16 million additional decisions. Its final validation regressed; the original served checkpoint remains unchanged.

Selected-policy encoding and inference measured **0.0945 ms/state** on an M3 Pro CPU with one Torch thread; this excludes simulation and HTTP. [Timing evidence](docs/evaluation/data/selected_policy_timing.json) records the workload. Public deployment checks are recorded separately in [deployment operations](docs/deployment/README.md).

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
