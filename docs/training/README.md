# Original training campaign

The current app uses [`models/recovery_policy.pt`](../../models/recovery_policy.pt);
see [recovery training and independent comparison](RECOVERY.md). The original
campaign below remains a historical reference.

The original [`models/trained_policy.pt`](../../models/trained_policy.pt), with
[metadata](../../models/trained_policy.json), is seed 1/update 250 after 8,239,474
learner decisions. Its weights remain unchanged for reproducing the earlier tests.

## Completed training

Three independent 200 BB self-play runs completed 916 updates each: **91,125,822 learner decisions total**. All updates had finite losses/gradients; Slurm reported successful completion. CPU workers collected experience and CUDA performed PPO updates.

| Seed | Learner decisions | Training minutes | Peak job memory (GiB) |
|---|---:|---:|---:|
| 0 | 30,166,695 | 91.3 | 7.29 |
| 1 | 30,729,336 | 88.6 | 6.82 |
| 2 | 30,229,791 | 92.1 | 6.76 |

[Run settings and provenance](data/main_training_runs.json), [all update metrics](data/main_training_metrics.csv), and [training curves](figures/main_training.png) are retained. The inference export is portable to CPU.

## Local validation

Each row uses **10,000 hands / 5,000 paired deals** at 200 BB. Initial and trained policies use the same deals and sampling seeds. Intervals are approximate 95% normal intervals computed over paired-deal mean returns. These are **validation/model-selection results**, not independent final tests. Selection can make these estimates optimistic.

| Opponent | Initial bb/100 (95% CI) | Trained bb/100 (95% CI) | Trained per-hand variance (BB²) |
|---|---:|---:|---:|
| heuristic | -312.24 [-383.20, -241.27] | +5.18 [-17.94, +28.31] | 139.98 |
| random | +8.87 [-181.03, +198.77] | +133.83 [+24.21, +243.45] | 3289.72 |

The selected policy is approximately break-even against the heuristic on validation and positive against random play; its heuristic interval includes zero. The before/after improvement against the heuristic is clear on these validation deals. The random-opponent improvement over initialization is less certain; inspect its paired difference interval in [the raw validation evidence](data/model_validation.json).

The original heuristic-only selection (seed 1, update 400) scored +43.34 bb/100 against the heuristic but -162.03 against random play. To avoid serving that specialist, selection was revised using the highest worst-opponent score across the two-baseline 2,000-hand screens, then confirmed at 10,000 hands per opponent. This selected update 250. The criterion changed using validation data; held-out testing remains untouched.

Later checkpoints regressed and seed 1 became nearly deterministic (final mean entropy about 0.02). Retaining earlier exports mattered. These observations support checkpoint selection and a discussion of self-play instability; they do not establish strategic convergence. More training was not clearly justified, so the campaign stopped with the stronger retained model.

## Reproduce the selected-model validation

```sh
python -m pip install -e '.[dev,analysis]'
python scripts/evaluation/evaluate.py --agent-a neural --checkpoint-a models/trained_policy.pt --agent-b heuristic --stack-bb 200 --hands 10000 --seed 11000000 --output runs/selected_heuristic.json
python scripts/evaluation/evaluate.py --agent-a neural --checkpoint-a models/trained_policy.pt --agent-b random --stack-bb 200 --hands 10000 --seed 11100000 --output runs/selected_random.json
```

Use stochastic policy sampling (the default), one Torch thread, and the recorded dependencies. Load for inference with `poker_bot.agents.load_policy("models/trained_policy.pt")`. The checkpoint SHA-256 is:

```text
70301d4776380582276c5f6b1328bf8889ba71f9549c98b0bb480dc5fc7dc67d
```

## Independent evaluation

The [held-out evaluation](../evaluation/README.md) uses fresh seeds, 80,000
comparison hands, paired uncertainty, showdown metrics, position/action analysis,
and concrete failure cases. The [later partial GTO Wizard benchmark](../evaluation/GTO_WIZARD.md)
also evaluates this original checkpoint. The app now serves the recovery model.
