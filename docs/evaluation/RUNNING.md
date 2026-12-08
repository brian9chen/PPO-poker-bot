# Reproduce evaluation and benchmarks

Commands run from the repository root. No external API key is needed.

## Held-out evaluation

The frozen protocol in `configs/evaluation.json` compares four retained policies
against heuristic/random opponents at 200 BB, with 10,000 hands per matchup.
Run locally, or submit CPU-only Slurm jobs using the existing Duke environment:

```sh
python scripts/evaluation/evaluate_suite.py --output-dir runs/evaluation
python scripts/slurm/duke.py sync
python scripts/slurm/duke.py evaluate --pilot
# After checking the pilot, submit the eight-match array:
python scripts/slurm/duke.py evaluate
python scripts/slurm/duke.py fetch evaluation-ARRAYJOBID
python -m pip install -e '.[analysis]'
python scripts/evaluation/report_evaluation.py runs/duke/evaluation-ARRAYJOBID --output-dir docs/evaluation
```

Use either the local or Slurm run; the local command runs the whole suite.
Each Slurm task requests one CPU, 4 GiB, and ten minutes, with at most four tasks
at once. Completed outputs are hash-verified and skipped on rerun. Use
`--case-index 0` through `7` to repeat a single local matchup. See
[results and failure analysis](README.md) for metric definitions and evidence.
GTO Wizard was skipped after authentication failed; no key or external service is
needed to reproduce the submitted evaluation.

## Individual matches and checkpoints

```sh
python scripts/evaluation/evaluate.py --agent-a heuristic --agent-b random --hands 1000 --output runs/match.json
python scripts/evaluation/evaluate.py --agent-a neural --agent-b heuristic --stack-bb 200 --hands 1000 --output runs/neural_match.json
```

The second command uses an untrained neural policy. Each deal is played twice
with the agents swapping seats; hand counts must be positive and even. Defaults
are 100 BB, seed 0, CPU, and one Torch thread. `--seed` controls deals and agent
sampling; `--model-seed` controls untrained initialization. `--deterministic`
uses argmax actions for neural agents. Reports include returns, paired confidence
intervals, variance, showdown rates/counts, and position/action breakdowns.
`--record-actions` retains terminal cards and decision traces for offline analysis.
Terminal evaluator records contain both players' cards and must not be exposed
directly as a human-player API response.

To verify checkpoint-backed play with initial, untrained weights:

```sh
python -c "from poker_bot.agents import PolicyAgent, save_policy; save_policy(PolicyAgent.untrained(), 'runs/initial_policy.pt')"
python scripts/evaluation/evaluate.py --agent-a neural --checkpoint-a runs/initial_policy.pt --hands 100 --output runs/checkpoint_match.json
```

Load PPO exports through the same checkpoint arguments.
See [the policy contract](../architecture/POLICY.md) for batch inference and checkpoint APIs.

## Simulation timing and profiling

```sh
python scripts/benchmarks/benchmark_env.py --output runs/environment_timing.json
python scripts/benchmarks/benchmark_env.py --hands 200 --trials 1 --profile runs/environment.prof
python scripts/benchmarks/benchmark_policy.py --checkpoint models/trained_policy.pt --output runs/selected_policy_timing.json
python -c "import pstats; pstats.Stats('runs/environment.prof').strip_dirs().sort_stats('cumulative').print_stats(20)"
```

The default timing uses 100 warm-up hands and three trials of 2,000 hands per
workload (random-legal/check-call) at 100/200 BB. Output includes hardware,
versions, seeds, elapsed time, hands/second, and decisions/second. Profile collection
is a separate pass, excluded from reported throughput. Adjust `--stack-bb`,
`--workload`, `--hands`, `--warmup`, `--trials`, and `--seed` as needed.

## Policy inference timing

```sh
python scripts/benchmarks/benchmark_policy.py --output runs/policy_timing.json
```

This measures forward-only and encoding-plus-inference for batches 1/32/128,
using 100 warm-up iterations and three trials of 1,000 iterations. Observations
are collected before timing; the latter mode includes masking, sampling, and
output conversion. Use `--iterations`, `--warmup`, `--trials`, `--batch-sizes`,
`--threads`, `--device`, and `--seed` to change settings. GPU timings synchronize
the selected device. Results are separate from complete-hand throughput.
