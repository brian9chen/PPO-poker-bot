# Trained model and evaluation handoff

The ready-to-load model is [`models/trained_policy.pt`](../models/trained_policy.pt), with [metadata](../models/trained_policy.json). It is seed 1, update 250, after 8,239,474 learner decisions. It is an earlier validation-selected checkpoint, not the final update.

## Completed training

Three independent 200 BB self-play runs completed 916 updates each: **91,125,822 learner decisions total**. All updates had finite losses/gradients; Slurm reported successful completion. CPU workers collected experience and CUDA performed PPO updates. No extra training experiment was launched.

| Seed | Learner decisions | Training minutes | Peak job memory (GiB) |
|---|---:|---:|---:|
| 0 | 30,166,695 | 91.3 | 7.29 |
| 1 | 30,729,336 | 88.6 | 6.82 |
| 2 | 30,229,791 | 92.1 | 6.76 |

[Run settings and provenance](main_training_runs.json), [all update metrics](main_training_metrics.csv), and [training curves](figures/main_training.png) are retained. Full resumable states and periodic exports are also downloaded under ignored `runs/duke/main-14097167/`. The inference export is portable to CPU.

## Local validation

Each row uses **10,000 hands / 5,000 paired deals** at 200 BB. Initial and trained policies use the same deals and sampling seeds. Intervals are approximate 95% normal intervals computed over paired-deal mean returns. These are **validation/model-selection results**, not independent final tests. Selection can make these estimates optimistic.

| Opponent | Initial bb/100 (95% CI) | Trained bb/100 (95% CI) | Trained per-hand variance (BB²) |
|---|---:|---:|---:|
| heuristic | -312.24 [-383.20, -241.27] | +5.18 [-17.94, +28.31] | 139.98 |
| random | +8.87 [-181.03, +198.77] | +133.83 [+24.21, +243.45] | 3289.72 |

The selected policy is approximately break-even against the heuristic on validation and positive against random play; its heuristic interval includes zero. The before/after improvement against the heuristic is clear on these validation deals. The random-opponent improvement over initialization is less certain; inspect its paired difference interval in [the raw validation evidence](model_validation.json).

The original heuristic-only selection (seed 1, update 400) scored +43.34 bb/100 against the heuristic but -162.03 against random play. To avoid serving that specialist, selection was revised using the highest worst-opponent score across the two-baseline 2,000-hand screens, then confirmed at 10,000 hands per opponent. This selected update 250. The criterion changed using validation data; held-out testing remains untouched.

Later checkpoints regressed and seed 1 became nearly deterministic (final mean entropy about 0.02). Retaining earlier exports mattered. These observations support checkpoint selection and a discussion of self-play instability; they do not establish strategic convergence. More training was not clearly justified, so the campaign stopped with the stronger retained model.

## Evidence to explain

| Work | Evidence and explanation |
|---|---|
| Custom PPO | `training/rollouts.py` and `training/ppo.py`: learner-only complete-hand trajectories, GAE, clipped probability ratios, value regression, entropy and gradient clipping. |
| Self-play | Frozen opponent snapshots, 20% heuristic / 40% newest / 40% older sampling, promotions every 25 updates, bounded pool of eight; actual opponent IDs/counts are in the run manifest. |
| GPU training | Runtime records identify CUDA and A6000 GPUs; weights changed and gradients/updates executed on GPU. CPU rollout parallelism supplies the main speedup; do not claim CUDA beat CPU optimization. |
| Training curves | Policy/value losses, entropy, KL, clipping and validation are plotted across three seeds. Losses can rise when the opponent distribution changes; validation assesses playing results. |
| Baseline comparison | Trained and initial policies evaluated against fixed heuristic/random agents with stated stacks, seeds, sample counts and uncertainty. |

These support the corresponding rubric discussions; final claims should follow the course rubric and its overlap rules. Three random seeds are replication, not three hyperparameter configurations. Formal error analysis, independent testing, showdown win rate and external benchmarking are still pending.

## Reproduce the selected-model validation

```sh
python -m pip install -e '.[dev,analysis]'
python scripts/evaluate.py --agent-a neural --checkpoint-a models/trained_policy.pt --agent-b heuristic --stack-bb 200 --hands 10000 --seed 11000000 --output runs/selected_heuristic.json
python scripts/evaluate.py --agent-a neural --checkpoint-a models/trained_policy.pt --agent-b random --stack-bb 200 --hands 10000 --seed 11100000 --output runs/selected_random.json
```

Use stochastic policy sampling (the default), one Torch thread, and the recorded dependencies. Load for inference with `poker_bot.agents.load_policy("models/trained_policy.pt")`. The checkpoint SHA-256 is:

```text
70301d4776380582276c5f6b1328bf8889ba71f9549c98b0bb480dc5fc7dc67d
```

## Start Part 5

1. Freeze this checkpoint and define fresh held-out deal seeds/sample counts before testing. Keep validation and final testing separate.
2. Report bb/100, per-hand return variance and a correctly defined showdown win rate with denominators. The current two metrics and paired uncertainty are already recorded; showdown instrumentation remains to be added.
3. Compare across positions, prior checkpoints and concrete failure situations; distinguish folding from showdown outcomes.
4. Inspect the GTO Wizard API specification and terms before integration. Keep all external benchmark data independent of training and calibration.
5. Use the selected checkpoint for the later backend/app and keep the same encoder/action mapping.
