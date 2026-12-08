# Initial agent results and policy timing

Recorded December 5, 2026, on Apple M3 Pro, macOS 15.5, Python 3.12.12,
PokerKit 0.7.8, NumPy 2.3.5, and PyTorch 2.15.0. Neural policies are untrained;
Part 2 performs no optimizer updates. These measurements establish an integration
and performance reference for PPO.

## Diagnostic matches

Each row uses 1,000 hands (500 paired deals), seed 0, blinds 1/2, fresh equal
stacks, and both agent positions per deal. Agent sampling seeds are 1/2; neural
initialization seed is 0 and actions are sampled stochastically. CPU inference
uses one Torch thread. Returns below are from Agent A's perspective.

| Stack | Agent A | Agent B | A's total BB | A's BB/100 |
|---|---|---|---:|---:|
| 100 BB | Heuristic | Random | 1,596.5 | 159.65 |
| 100 BB | Untrained neural | Random | -910.5 | -91.05 |
| 100 BB | Untrained neural | Heuristic | -1,524.5 | -152.45 |
| 200 BB | Heuristic | Random | 5,225.5 | 522.55 |
| 200 BB | Untrained neural | Random | -2,220.0 | -222.00 |
| 200 BB | Untrained neural | Heuristic | -3,399.0 | -339.90 |

[Tracked settings and summaries](data/agent_baselines.json) include schema/library
versions, position breakdowns, and agent configurations. CLI reports under ignored
`runs/part2/` also retain every hand's seed, seat assignment, decisions, and return.
Reproduce a row with:

```sh
python scripts/evaluation/evaluate.py --agent-a neural --agent-b heuristic --hands 1000 --stack-bb 100 --seed 0 --model-seed 0 --output runs/part2/neural_vs_heuristic_100bb.json
```

Use agent names `random`, `heuristic`, or `neural`, and stack 100/200, for the
other rows. Small samples and frequent large random bets produce substantial
variance. No confidence intervals or held-out final testing are included here;
paired-deal uncertainty, trained-policy comparisons, and external evaluation
belong to Part 5. The heuristic's hand-tier rules are described in
[the policy contract](../architecture/POLICY.md).

## Inference baseline

The 67,594-parameter network has two 128-unit Tanh layers. The benchmark uses
precollected valid observations, batch sizes 1/32/128, CPU with one Torch thread,
100 warm-up iterations, and three trials of 1,000 iterations per case.

| Batch | Mode | Median ms/batch | Median states/second |
|---:|---|---:|---:|
| 1 | Forward only | 0.0212 | 47,138.5 |
| 1 | Encode and infer | 0.0927 | 10,785.7 |
| 32 | Forward only | 0.0518 | 617,961.4 |
| 32 | Encode and infer | 0.3490 | 91,702.2 |
| 128 | Forward only | 0.1338 | 956,371.2 |
| 128 | Encode and infer | 1.1259 | 113,685.2 |

Forward-only timing uses tensors already on the selected device and excludes
encoding, legal-mask application, sampling, and output conversion. Encode-and-infer
includes those operations, using the same `PolicyAgent.infer_batch` as evaluation
and future serving. Creating game observations, simulation, and PPO updates are
outside both measurements. GPU runs synchronize before/after each timed trial.

[Raw timing data](data/policy_baseline.json) records hardware, versions, model settings,
and all trials. Reproduce with:

```sh
python scripts/benchmarks/benchmark_policy.py --output runs/policy_timing.json
```

Batching improves this workload's per-state cost. End-to-end training throughput
still depends on supplying batches from simulations and performing PPO updates;
measure those components together once Parts 3–4 exist. Background load and
hardware/library changes affect timing.
