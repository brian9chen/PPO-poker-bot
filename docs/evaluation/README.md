# Held-out evaluation and error analysis

This report describes the original policy. The current app's recovery policy has
a separate [200,000-hand old/new comparison](../training/RECOVERY.md#final-results).
The original checkpoints, protocol, and results below remain unchanged.

## Protocol and metrics

The checkpoint was frozen before final testing. [The protocol](../../configs/evaluation.json)
records hashes for seed 1's initial, selected (update 250), specialist (400), and
final (916) policies. Each plays 10,000 hands against the fixed heuristic and
uniform-random legal-action baselines: **80,000 hands total**. Earlier validation
selected update 250; these final results did not change that selection.

Hands use 200 BB stacks, blinds 1/2, no rake, fresh stacks, stochastic policy
sampling, CPU inference, and one Torch thread. Each shuffled deal is played twice
with seats swapped: 5,000 independent deal pairs per matchup. The policies share
deals against each opponent, using new seed ranges 20,000,000–20,004,999
(heuristic) and 21,000,000–21,004,999 (random). Agent RNG streams continue across
hands and their starting seeds are recorded. Timing pilots use separate deals.

- **bb/100:** 100 times mean net hand return in big blinds. Approximate 95%
  intervals use `100 * (mean(pair returns) ± 1.96 * sample_sd(pair returns) / sqrt(5000))`.
  The paired-deal mean, rather than each seat separately, is the sampling unit.
- **Return variance:** sample variance of individual hand returns, in BB², using
  denominator `hands - 1`. This measures volatility rather than playing strength.
- **Showdown win rate:** `(wins + 0.5 * ties) / showdowns`. Folded hands are excluded;
  wins/losses/ties and the denominator are retained. It is null when no hands reach showdown.

## Results

| Policy | Opponent | bb/100 [95% interval] | Variance (BB²) | Showdown win rate | Showdowns |
|---|---|---:|---:|---:|---:|
| Initial | Heuristic | -358.71 [-428.42, -289.00] | 1,291.52 | 25.00% | 320 |
| Selected | Heuristic | -4.41 [-27.04, +18.22] | 133.73 | 38.93% | 280 |
| Specialist | Heuristic | +46.49 [+38.26, +54.72] | 17.82 | 48.78% | 41 |
| Final | Heuristic | -81.11 [-100.51, -61.70] | 99.41 | 42.63% | 536 |
| Initial | Random | +18.52 [-172.53, +209.57] | 12,547.15 | 50.10% | 2,867 |
| Selected | Random | +213.12 [+100.34, +325.89] | 3,424.41 | 58.98% | 757 |
| Specialist | Random | -194.86 [-221.05, -168.66] | 178.84 | 30.23% | 43 |
| Final | Random | +137.64 [+0.18, +275.10] | 5,315.06 | 48.92% | 1,062 |

![Held-out policy comparisons](figures/evaluation_results.png)

The selected model is positive against random play; its heuristic interval
includes zero. Its improvement over initialization is **+354.30 bb/100** against
the heuristic (paired-difference interval +283.35 to +425.25). Against random,
the improvement is +194.60, with interval -28.73 to +417.92, so that before/after
difference remains uncertain despite the selected model's positive absolute result.

The specialist earns more against the heuristic but loses against random. The
final checkpoint regresses against the heuristic. These results support retaining
earlier checkpoints and checking more than one opponent; they do not establish
convergence or general poker strength. The [training curves](../training/figures/main_training.png)
and [handoff](../training/README.md) show the later entropy collapse and validation
regression. Three training seeds are replication, not hyperparameter tuning.

## Failure analysis

| Selected policy | Button/SB bb/100 | Big blind bb/100 |
|---|---:|---:|
| Against heuristic | -2.26 | -6.56 |
| Against random | +310.65 | +115.58 |

Each position has 5,000 hands. These are descriptive subgroup estimates; the
overall paired intervals above quantify the main performance claims.

![Selected-policy actions by street](figures/evaluation_actions.png)

The policy mostly raises/bets or folds, with little passive play against the
heuristic. Against random it folds on **1,131 of 1,832 flop decisions (61.7%)**.
Only 13 river decisions occur against random, so that bar should not be treated
as a stable river strategy estimate. Among 110 decisions against random offering
pot odds of at most 5%, the policy folds 59 times, including three flop/turn flush
draws. These are post-test diagnostics, not a new model-selection criterion;
cheap folds alone do not establish that every decision was wrong.

[Saved cases](data/evaluation_cases.json) contain terminal cards and the exact decision
sequence. Examples were selected by largest showdown loss and largest postflop
fold pot, so they illustrate failures rather than estimate their frequency:

- **Excessive preflop commitment:** against the heuristic, deal **20,000,033**,
  button/SB, the model holds **Ad 7d** and repeatedly reraises, finally committing
  200 BB against **Ah Qd**. It loses 200 BB. Committing a weak-kicker ace against
  this tight baseline's repeated raises exposes a plausible weakness in adapting
  aggression to hand strength and opponent behavior.
- **Ignoring a cheap draw:** against random, deal **21,003,220**, big blind, the
  model holds **Ad 6d** on **Jd 8d 5s**. After investing 187.5 BB preflop, it
  folds its ace-high flush draw to a 12.5 BB shove into 387.5 BB. Calling requires
  only **3.125% equity**; the draw gives substantial ways to win against the
  actual **Kh Qh**. This is a concrete failure to combine pot odds and card strength.
- **A loss is not automatically an error:** against random, deal **21,000,004**,
  **As 4d** loses a preflop all-in to **Qh 7d** on **Jd 5s 7h 7s 9c**. The
  -200 BB outcome alone does not prove the call had negative expected value.
  Similarly, the saved Qh 6h fold against quad aces was sensible on the flop;
  its earlier 180 BB preflop investment is the concern.

The encoder provides card identities, pot odds, stack-to-pot ratio, and history,
but no explicit made-hand strength or draw feature. Weak card/history interactions
and specialization to the changing self-play pool are plausible causes; no
ablation establishes causation. Testing stronger card features or a broader
opponent mix would be future work. No additional training was performed.

## Runtime and reproduction

CPU-only Slurm array **14117976** completed all eight tasks successfully on
December 6, 2026. Each task requested one CPU and 4 GiB; at most four ran at once.
The array took **91 seconds from submission to final completion**, including an
initial 30-second queue wait; the execution span was 61 seconds. Selected-model
simulation took 10.63 seconds against heuristic and 17.20 against random for
10,000 hands. Hostnames, versions, and throughput are in the result records;
[Slurm accounting](data/evaluation_slurm.json) separates queue and execution time.

On an Apple M3 Pro, macOS 15.5, one Torch thread, selected-policy encode/mask/sample
inference took a median **0.0945 ms per state** at batch size 1. This used 100
warm-up iterations and three trials of 1,000 iterations on precollected 200 BB
random-legal observations. It excludes simulation and network/server overhead.
[Timing evidence](data/selected_policy_timing.json) includes batches 1/32/128.

[Summary records](data/evaluation_results.json) retain all three metrics, counts,
position/action breakdowns, checkpoint hashes, and paired improvements.
[Compressed hand returns](data/evaluation_returns.csv.gz) reproduce the statistics;
full local traces are under ignored `runs/duke/evaluation-14117976/`. Retained
reference checkpoints and [setup commands](../../SETUP.md#held-out-evaluation) allow
the whole suite to be rerun. The report command verifies the input artifacts.

GTO Wizard authentication returned **401 Invalid API Key**. At the author's
request the integration and external benchmark were skipped entirely. No external
hands, leaderboard result, or near-GTO claim is included. Evidence here supports
simulation-based evaluation, error analysis, and three appropriate evaluation
metrics; rubric credit remains subject to the course's claim and overlap rules.
