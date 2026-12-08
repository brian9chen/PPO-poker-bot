# Recovery training: card sensitivity and critic interference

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
states or optimal-action labels. See `scripts/policy_health.py`.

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
python scripts/diagnose_gradients.py --output runs/recovery_gradients.json
python scripts/policy_health.py models/trained_policy.pt --output runs/original_health.json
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
workers, one A6000 GPU, nine allocated CPUs, 16 GiB RAM, and a two-hour job limit.
Eight workers were chosen because larger allocations had much longer queue
estimates. Each pilot targets about 3.3 million learner decisions, with normal
hand-draining overshoot. The first two updates are a smoke test, followed by a
resume to update 100. No existing policy supplies weights or opponent snapshots.
Source release: `946eefc89b246c0a`; configuration: `configs/ppo_recovery.json`.

The supervised arm first learns the existing heuristic from 100,000 generated
public-information observations, with independently generated supervised
validation deals. Dataset behavior is 65% check/call, 20% heuristic, 15% random
legal action, to reach later streets. Twelve supervised epochs use 0.1 legal-action
label smoothing. This supplies basic card-dependent behavior before PPO; it is
heuristic imitation, not solver training or an external poker benchmark. Both
pilots use the same PPO configuration afterward, with fresh Adam state.

## How we judge the result

Validation runs initially and every 25 updates, against heuristic and random
opponents on new deal ranges beginning at 30,000,000 and 30,100,000. Evaluate
card sensitivity, response to bet size, and action frequencies alongside paired
BB returns and uncertainty. Entropy or increased calling alone does not establish
improvement. Retain the supervised starting policy and periodic PPO checkpoints
so a worse final update cannot erase a stronger earlier candidate.

After comparing pilots, extend a promising arm if needed. Select using validation;
reserve fresh paired deals for final testing. Do not automatically replace the
served model, claim general poker strength, or attribute a gain to one component:
several recovery changes were made together. Results will be added after the jobs
finish. The initial full local suite passed **340 tests**.

Run outputs are under `/usr/xtmp/bc305/ppo-poker-bot/runs/recovery-JOBID/`.
Rollouts and bootstrap samples stay in memory; checkpoints retain two resume
generations, a bounded opponent pool, and small periodic policy exports.
Scratch usage before submission was about 5.8 GiB against a 20 TiB quota.
Important outputs must be fetched because [Duke scratch is not backed up](https://computing.cs.duke.edu/storage/disk_usage/).

```sh
python scripts/duke.py recovery --bootstrap --workers 8 --memory-gb 16 --gpu-type a6000 --updates 100 --hours 2
python scripts/duke.py recovery --workers 8 --memory-gb 16 --gpu-type a6000 --updates 100 --hours 2
python scripts/duke.py fetch recovery-JOBID
```
