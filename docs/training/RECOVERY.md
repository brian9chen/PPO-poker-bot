# Recovery training: card sensitivity and critic interference

The selected [policy](../../models/recovery_policy.pt) and
[metadata](../../models/recovery_policy.json) are the backend default.
It improved against both baselines in a fresh, frozen-candidate final test;
see [final results](#final-results).

## Failure diagnosis

Interactive play exposed a policy that almost always folded to aggression and
rarely called. The API already uses stochastic sampling, so this was not an
accidental argmax setting. The selected policy's recorded training entropy was
0.163; the original campaign eventually reached 0.020. Low entropy alone is not
an error, but ignoring meaningful differences in hand strength is a problem.

A counterfactual probe held the board, betting history, stacks, and legal actions
fixed while changing the learner's hole cards. On `Qh 7c 2d`, facing a half-pot
bet, the original policy folded **98.10% with a set of queens** and **97.71% with
five-high**. Its call probabilities were approximately 0.04% in both cases.
These are illustrative validation diagnostics, not estimates over all poker
states or optimal-action labels. See `scripts/evaluation/policy_health.py`.

The previous draw-feature continuation preserved the initial policy's decisions,
then added 30.16 million decisions with the old opponent distribution. Its final
random-opponent validation score regressed from +408.35 to -472.95 bb/100.
Learning the draw-input weights did not establish useful poker behavior.

## Gradient diagnosis

On 4,110 newly collected on-policy decisions from the original checkpoint:

| Measurement before gradient clipping | Value |
|---|---:|
| Actor plus entropy gradient into the shared trunk | 0.0892 |
| Weighted critic gradient into the shared trunk | 418.34 |
| Critic/actor trunk-gradient ratio | 4,690.8 |
| Critic loss | 1,932.03 |

The critic predicted returns in big blinds, including outcomes near +/-200 BB.
Its squared-error objective shared the actor's representation and the global
gradient-clipping budget. This is evidence of a substantial imbalance, not proof
that it was the sole cause of collapse. Adam and subsequent batches also affect
the optimization dynamics.

Reproduce with:

```sh
python scripts/training/diagnose_gradients.py --output runs/recovery_gradients.json
python scripts/evaluation/policy_health.py models/trained_policy.pt --output runs/original_health.json
```

## Changes

- **Separate actor and critic trunks.** Each has two 128-unit Tanh layers.
  Critic gradients cannot enter the actor, and each network is clipped
  independently. The new initialization's measured critic-to-actor-trunk
  gradient is exactly zero; tests check this and resume behavior.
- **Scale learning rewards by 0.01.** A 200 BB loss becomes -2 for GAE and the
  critic. Reported game returns and evaluation metrics remain in BB. With
  gamma=1 and lambda=1, complete-hand critic targets are scaled terminal returns.
  Advantage standardization remains enabled. The fresh recovery diagnostic's
  critic loss was 0.641 on its own rollout; this is not a controlled performance
  comparison with the old policy.
- **Explicit visible-card strength.** Existing inputs contained raw cards, pot
  odds, log SPR, and betting summaries. The optional draw encoder added two draw
  flags, but there were no explicit made-hand strength inputs. We append 20
  strength features to that 390-input encoder, producing **410 inputs**.
- **Fresh initialization.** The old model supplied neither weights nor training
  opponents; it remains unchanged as an evaluation reference.
- **Broader opponents and exploration.** The new mixture is 30% heuristic,
  25% uniform random legal actions, 25% loose/passive, 15% newest frozen policy,
  and 5% older frozen policies from this new run. With only one new snapshot,
  both neural portions use it. Entropy coefficient is 0.03 instead of 0.01.

The 20 strength features are normalized high/low hole rank `(rank-2)/12`, pocket
pair, suited, rank gap `/12`, both ranks at least ten; nine one-hot best-visible
hand categories; PokerKit's visible hand-order index `/7461`; river improvement
over playing the board; overpair; top pair; and paired board. Postflop-only
features are zero preflop. Top pair requires exactly one pair, a hole card matching
the highest board rank, and that board rank occurring once. Overpair means a
pocket pair above every board rank. River improvement compares the best visible
hand with the board's five-card hand. The evaluator's ordinal rank is **not an
equity estimate**. No opponent cards or future deck information enter features.
Pure card calculations use an 8,192-entry bounded cache per process.

Legacy 388/390-input checkpoints remain loadable. The new encoder is schema 3;
the game observations and nine-action interface are unchanged. A serving backend
needs the updated loader when adopting a schema-3 checkpoint.

## Training and exploration

The supervised start used 100,000 generated public-information observations and
independent supervised validation deals. Sample collection mixed 65% check/call,
20% heuristic, and 15% random legal actions to reach later streets. Twelve epochs
with 0.1 legal-action label smoothing taught the project's heuristic, followed by
PPO with fresh Adam state. No external solver labels were used.

Flat action entropy can favor raising because seven of nine action IDs are raise
sizes. A follow-up instead maximized entropy over fold, check/call, and raise:
`H_type = -sum(P(type) * log(P(type)))`, with raise probability summed across
legal sizes. The smoothing prior similarly divides its mass among available
action types before distributing raise mass across sizes. Neither forces equal
probabilities during play. Logged `action_entropy` retains ordinary categorical
entropy for comparison; action IDs and inference sampling stay unchanged.

Both self-play variants used seed 42, 128 environments, eight CPU rollout workers,
32,768 decisions per batch, 16 GiB RAM, and CUDA updates. Configurations are
[`ppo_recovery.json`](../../configs/ppo_recovery.json) and
[`ppo_recovery_types.json`](../../configs/ppo_recovery_types.json).
Validation against heuristic/random opponents used deal blocks beginning at
30,000,000 / 30,100,000, separate from final testing. Periodic exports preserved
earlier candidates when later updates regressed.

```sh
python scripts/slurm/duke.py sync
python scripts/slurm/duke.py recovery --bootstrap --grouped-prior --config configs/ppo_recovery_types.json --workers 8 --memory-gb 16 --gpu-type any --device auto --updates 100 --hours 1
python scripts/slurm/duke.py fetch recovery-JOBID
```

The gradient record is in [recovery_gradients.json](data/recovery_gradients.json).
Several changes were combined; these runs do not isolate their individual effects.

## Calibration and checkpoint selection

Larger 10,000-hand validation exposed regressions against the heuristic that the
2,000-hand screens had missed: action-type update 25 scored -106.87 bb/100 and
update 50 scored -95.27, despite strong random-opponent returns. We therefore
ran job **14142832**, a short calibration against the heuristic, initialized from
the new action-type update 50. It used fresh Adam, seed 43, learning rate 0.0001,
25 updates, and 5,000-hand two-baseline checks every five updates. The original
collapsed model remained excluded. Configuration is
`configs/ppo_recovery_calibrate.json`; source release is `60e03c5b36be4515`.

Calibration update **10** was the first confirmed checkpoint improving both
baseline means with positive paired 95% intervals while preserving card/board
sensitivity and calling. On separate 10,000-hand validation deals, it scored
+89.48 against heuristic and +980.20 against random, compared with the original's
+11.85 and +48.08. Paired improvement intervals were [+21.84, +133.42] and
[+769.10, +1,095.14]. This checkpoint was frozen before final-test inspection;
later calibration weights were not substituted after seeing final outcomes.

Selected weights contain **1,652,726** self-play PPO decisions plus **330,230**
calibration decisions, following 100,000 heuristic-labeled observations and twelve
supervised epochs. The final 25-update calibration completed, but its final
checkpoint is not the selected artifact.

| Job | Updates / PPO decisions | Slurm duration | Peak job RAM |
|---|---:|---:|---:|
| 14142033, flat entropy | 100 / 3,306,683 | 20m18s | 4.72 GiB |
| 14142501, action-type entropy | 100 / 3,306,450 | 19m28s | 5.22 GiB |
| 14142832, calibration | 25 / 825,701 | 5m39s | 5.50 GiB |

All three exited `COMPLETED`, code `0:0`, using CUDA optimization and CPU
collection. All final artifacts passed hash verification and CPU resume loading.
RAM stayed below the 16 GiB allocations; all 225 logged updates show zero critic
gradient into the actor trunk. The bounded
retention scheme remained suitable for longer runs.

![Recovery losses, exploration, throughput, and validation](figures/recovery_training.png)

The horizontal axis resets within each phase. Calibration starts from action-type
update 50. The entropy panel shows ordinary nine-action entropy for comparison;
the later objective uses action-type entropy. Value loss uses scaled rewards,
and its magnitude alone is not evidence of stronger play. Raw
[metrics](data/recovery_training_metrics.csv) and
[validation screens](data/recovery_validation_screens.json) are retained.

## Final results

The existing `evaluate_suite.py` / `run_match` implementation compared the frozen
candidate with the unchanged original: **50,000 hands per model/opponent**, or
200,000 total, with 25,000 seat-swapped independent deal pairs per matchup.
Stacks are 200 BB with no rake. New deal blocks begin at 40,000,000 and 40,100,000;
neither was used to train or select the candidate. The final sample size was fixed
before inspecting final outcomes to improve precision over the smaller screens.

| Model | Opponent | bb/100 [95% interval] | Return variance (BB²) | Showdown win rate |
|---|---|---:|---:|---:|
| Original | Heuristic | -1.53 [-12.81, +9.74] | 169.50 | 42.25% / 1,554 showdowns |
| Recovery | Heuristic | +124.76 [+100.33, +149.19] | 937.81 | 50.05% / 2,842 |
| Original | Random | +144.51 [+94.66, +194.37] | 3,331.37 | 57.15% / 3,628 |
| Recovery | Random | +1,082.24 [+1,026.01, +1,138.48] | 4,766.38 | 72.73% / 5,716 |

Paired improvements are **+126.29 bb/100** [+99.73, +152.85] against heuristic
and **+937.73** [+865.67, +1,009.79] against random. Intervals use
`100 * (mean(pair differences) +/- 1.96 * sample_sd / sqrt(pair count))`.
Variance uses individual-hand returns and denominator `hands - 1`; showdown
win rate is `(wins + 0.5 * ties) / showdowns`. Greater return comes with greater
per-hand variance; this is not evidence of optimal or general poker strength.

![Frozen old/new comparison with 95% intervals](figures/recovery_evaluation.png)

The fixed-board half-pot probe now produces:

| Hole cards on Qh 7c 2d | Fold | Call | Raise |
|---|---:|---:|---:|
| Qs Qd, set | 0.0002% | 1.98% | 98.02% |
| Ac Qd, top pair | 1.29% | 78.85% | 19.86% |
| 8s 8h, underpair | 12.50% | 68.07% | 19.44% |
| 5s 4d, five-high | 98.59% | 0.72% | 0.70% |

Changing the board while holding the same pocket queens also changes its action
distribution. Facing a preflop shove, it calls aces 99.99% and folds seven-deuce
99.95%. These illustrate conditional behavior, not overall action frequencies
or solver correctness. Full [behavior probes](data/recovery_behavior.json),
[results/provenance](data/recovery_results.json), and
[200,000 retained hand returns](data/recovery_final_returns.csv.gz) are available.
A later [partial GTO Wizard comparison](../evaluation/GTO_WIZARD.md#recovery-model)
recorded 1,639 recovery hands. Recovery's AIVAT return was -164.93 bb/100 versus
-90.81 for the original model; the local-baseline improvement did not transfer
to this external opponent in the recorded samples.

Reproduce the comparison with the portable checkpoint locations:

```sh
python scripts/evaluation/evaluate_suite.py --protocol docs/training/data/recovery_final_protocol.json --output-dir runs/recovery-evaluation
python scripts/evaluation/policy_health.py models/recovery_policy.pt
```

The [executed protocol](data/recovery_final_protocol_executed.json) retains the
original run-directory location and hash. The public reproduction protocol only
relocates that same checksum-verified checkpoint. Backend startup and Docker now
select `models/recovery_policy.pt`, SHA-256
`817f0a12058742970e98579143626db870dff306dd24d490940e500dc315f8b5`.
