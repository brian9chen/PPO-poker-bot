# Simulation baseline

Measured December 5, 2026, on an Apple M3 Pro (11 logical CPUs), macOS 15.5,
Python 3.12.12, PokerKit 0.7.8. The simulator runs in one process without a neural
policy or GPU. [Raw trial data](data/environment_baseline.json) includes exact settings,
elapsed times, decision counts, and return checksums.

Each case used seed 0, blinds 1/2, alternating buttons, 100 warm-up hands, and
three trials of 2,000 hands. Each trial repeats the same deals and action RNG
stream; decision counts and return checksums matched. Timings include resets,
card dealing, legal masks, observation construction, action selection, stepping,
and settlement. Profiling was disabled during these measurements.

| Stack depth | Workload | Median hands/second | Median decisions/second |
|---|---|---:|---:|
| 100 BB | Uniform random legal action | 1,026.3 | 4,199.2 |
| 100 BB | Check/call through showdown | 385.1 | 3,081.0 |
| 200 BB | Uniform random legal action | 1,077.7 | 4,579.1 |
| 200 BB | Check/call through showdown | 397.4 | 3,179.3 |

Random play often ends early in folds or all-ins; check/call takes eight decisions
per hand and always reaches showdown. The difference between stack depths here
does not establish that deeper training is faster. Neither workload measures
learning speed or realistic trained-policy throughput.

## Profile findings

A separate cProfile pass covered 2,000 hands per case: 8,000 hands and 48,681
decisions in total, with 40.705 seconds of profiled function time.

| Function | Calls | Cumulative seconds |
|---|---:|---:|
| PokerKit `can_win_now` | 24,276 | 20.036 |
| PokerKit hand construction/evaluation `from_game` | 71,558 | 19.139 |
| Action translation including engine legality checks | 97,362 | 12.871 |
| Observation construction including action translation | 48,681 | 7.335 |
| Chance advancement including engine work | 56,681 | 6.311 |
| Reset including initial dealing/observation | 8,000 | 4.339 |

Cumulative times overlap and must not be added. Profiling changes execution cost;
use the unprofiled trials above for throughput. Showdown hand evaluation is a
major engine cost. Legal-action translation also warrants investigation: it runs
for each observation and again to validate each step. Observation construction
itself accounts for only 0.254 seconds of self time in this profile.

No performance optimizations were made. A later pass can test cached legal-action
tables with careful invalidation, then compare hands/decisions per second under
identical seeds and passing correctness tests. Engine evaluation and parallel
simulation should be assessed against the actual training workload before adding
complexity. Batch inference and PPO update costs require the later training code.

## Reproduction

```sh
python scripts/benchmarks/benchmark_env.py --output runs/environment_timing.json --profile runs/environment.prof
python -c "import pstats; pstats.Stats('runs/environment.prof').strip_dirs().sort_stats('cumulative').print_stats(20)"
```

Raw profile files remain under ignored `runs/`; this report and the timing JSON
are tracked. Hardware, background load, and Python/engine versions affect results.
