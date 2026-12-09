# Initial baselines and runtime measurements

Recorded December 5, 2026 on Apple M3 Pro, macOS 15.5, Python 3.12.12,
PokerKit 0.7.8, NumPy 2.3.5, and PyTorch 2.15.0. These are initial integration
measurements. The [recovery report](../training/RECOVERY.md) evaluates the current model.

## Agent baselines

Each matchup used 1,000 hands / 500 seat-swapped deals, 200 BB stacks, seed 0,
and stochastic neural sampling with one CPU thread. Neural weights were untrained.

| Agent A | Agent B | A's bb/100 |
|---|---|---:|
| Heuristic | Random | +522.55 |
| Untrained neural | Random | -222.00 |
| Untrained neural | Heuristic | -339.90 |

These small diagnostic samples have high variance. [Raw results](data/agent_baselines.json)
also include 100 BB matches and position breakdowns. [Policy documentation](../architecture/POLICY.md#baselines)
defines the heuristic. Reproduce with:

```sh
python scripts/evaluation/evaluate.py --agent-a heuristic --agent-b random --hands 1000 --stack-bb 200 --seed 0
```

## Inference timing

The original 67,594-parameter network used two shared 128-unit Tanh layers.
Precollected observations, one CPU thread, 100 warm-up iterations, and three
trials of 1,000 iterations produced these medians:

| Batch | Forward only, ms/batch | Encode/mask/sample, ms/batch |
|---:|---:|---:|
| 1 | 0.0212 | 0.0927 |
| 32 | 0.0518 | 0.3490 |
| 128 | 0.1338 | 1.1259 |

Both exclude simulation and HTTP overhead. [Raw timings](data/policy_baseline.json)
retain all trials; [later selected-policy timings](data/selected_policy_timing.json)
measure trained original weights, also distinct from the recovery model.

```sh
python scripts/benchmarks/benchmark_policy.py --output runs/policy_timing.json
```

## Simulator timing

Single-process, 200 BB, no neural policy: 100 warm-up hands, three trials of
2,000 hands, fixed deal/action streams. Timing includes reset, observation,
legal-action handling, decisions, and settlement.

| Workload | Median hands/second | Median decisions/second |
|---|---:|---:|
| Uniform random legal actions | 1,077.7 | 4,579.1 |
| Check/call through showdown | 397.4 | 3,179.3 |

Random hands often end earlier. These workloads measure simulator throughput,
not learning quality. [Raw measurements](data/environment_baseline.json) include
100 BB trials, checksums, and profiling. PokerKit hand evaluation dominated
profiled time; cumulative function times overlap.

```sh
python scripts/benchmarks/benchmark_env.py --output runs/environment_timing.json --profile runs/environment.prof
```
