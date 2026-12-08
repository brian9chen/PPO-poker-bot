# Recovery training: card sensitivity and critic interference

**Completed:** the selected [policy](../../models/recovery_policy.pt) and
[metadata](../../models/recovery_policy.json) are now the backend default.
It improved against both baselines in a fresh, frozen-candidate final test;
see [final results](#final-results).

## Why another run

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
- **Fresh initialization.** Neither pilot loads the collapsed model. It is also
  excluded from all training opponents. The original export stays unchanged
  until a replacement earns promotion.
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

## Submitted pilots

Submitted December 7, 2026, Eastern time:

| Slurm job | Start | PPO target |
|---|---|---:|
| 14142033 | Fresh network, then heuristic-supervised bootstrap | 100 updates |
| 14142037 | Fresh network, direct PPO | 100 updates |

Both use seed 42, 128 environments, 32,768 decisions per batch, eight CPU rollout
workers, nine allocated CPUs, and 16 GiB RAM. The supervised job requests an A6000
and two hours; the direct PPO job was moved to an RTX 5000 and one hour to improve
backfill availability. The installed Torch build supports both GPU architectures.
Eight workers were chosen because larger allocations had much longer queue
estimates. Each pilot targets about 3.3 million learner decisions, with normal
hand-draining overshoot. The first two updates are a smoke test, followed by a
resume to update 100. No existing policy supplies weights or opponent snapshots.
Source release: `946eefc89b246c0a`; configuration: `configs/ppo_recovery.json`.
The [gradient record](data/recovery_gradients.json) preserves the initial measurements.

The supervised arm first learns the existing heuristic from 100,000 generated
public-information observations, with independently generated supervised
validation deals. Dataset behavior is 65% check/call, 20% heuristic, 15% random
legal action, to reach later streets. Twelve supervised epochs use 0.1 legal-action
label smoothing. This supplies basic card-dependent behavior before PPO; it is
heuristic imitation, not solver training or an external poker benchmark. Both
pilots use the same PPO configuration afterward, with fresh Adam state.

## Follow-up: balance exploration by action type

The first pilot restored card sensitivity and useful calling. Its update-25
screen scored +2,124.80 bb/100 against random, but -152.62 against the heuristic;
update 75 improved to +2,438.40 and -70.42 respectively. These small validation
screens do not establish final performance or justify automatic promotion.

Flat categorical entropy treats up to seven raise sizes as separate choices,
beside one fold and one call. Its maximum can therefore allocate 7/9 probability
to raising. This is a plausible contributor to excessive aggression, not an
isolated causal finding. A follow-up uses
`H_type = -sum(P(type) * log(P(type)))`, where the types are fold, check/call,
and raise, and `P(raise)` sums all legal raise sizes. Its maximum treats the
three available types equally. It does not force equal probabilities during play.
Supervised label smoothing similarly allocates its 0.1 prior mass equally among
available types, then uniformly across legal raise sizes. Masks remain enforced.

The queued fresh-only comparison **14142037 was cancelled before starting**.
It was replaced with **14142501**, a supervised-start plus action-type-entropy
pilot using `configs/ppo_recovery_types.json`, source release `d8fd4ab84671cad7`.
This pilot requests any GPU to reduce queue delay; it uses CUDA on supported
devices and CPU optimization if assigned an older GPU unsupported by the
installed Torch build. Actual optimization hardware is recorded in `runtime.json`.
Its limit is one hour, with the same eight rollout workers, 16 GiB allocation,
and 100-update target. The updated full suite passes **341 tests**.

For this variant, the logged `entropy` is over action types; `action_entropy`
retains the ordinary nine-action entropy for comparison. The action IDs, neural
output dimension, and inference sampling are unchanged.

## How we judge the result

Validation runs initially and every 25 updates, against heuristic and random
opponents on new deal ranges beginning at 30,000,000 and 30,100,000. Evaluate
card sensitivity, response to bet size, and action frequencies alongside paired
BB returns and uncertainty. Entropy or increased calling alone does not establish
improvement. Retain the supervised starting policy and periodic PPO checkpoints
so a worse final update cannot erase a stronger earlier candidate.

Select using validation and reserve fresh paired deals for final testing.
Several recovery changes were combined, so gains cannot be attributed to one
component. The initial full local suite passed **340 tests**; the final serving
integration suite passes **342 Python tests** and **21 browser-client/build tests**.

Run outputs are under `/usr/xtmp/bc305/ppo-poker-bot/runs/recovery-JOBID/`.
Rollouts and bootstrap samples stay in memory; checkpoints retain two resume
generations, a bounded opponent pool, and small periodic policy exports.
Scratch usage before submission was about 5.8 GiB against a 20 TiB quota.
Important outputs must be fetched because [Duke scratch is not backed up](https://computing.cs.duke.edu/storage/disk_usage/).

```sh
python scripts/slurm/duke.py recovery --bootstrap --workers 8 --memory-gb 16 --gpu-type a6000 --updates 100 --hours 2
python scripts/slurm/duke.py recovery --workers 8 --memory-gb 16 --gpu-type a6000 --updates 100 --hours 2
python scripts/slurm/duke.py recovery --bootstrap --grouped-prior --config configs/ppo_recovery_types.json --workers 8 --memory-gb 16 --gpu-type any --device auto --updates 100 --hours 1
python scripts/slurm/duke.py fetch recovery-JOBID
```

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
No training job remains running. RAM stayed below the 16 GiB allocations; all
225 logged updates show zero critic gradient into the actor trunk. The bounded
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
The older GTO Wizard results apply only to the old model; this recovery was not
externally benchmarked.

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
