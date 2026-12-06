# Setup

Run these commands from the repository root with Python 3.11 or newer available.

1. Create and activate a virtual environment:

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the editable package and test dependencies:

   ```sh
   python -m pip install -e '.[dev]'
   ```

3. Verify the package can be imported:

   ```sh
   python -c "import poker_bot; print(poker_bot.__name__)"
   ```

4. Run correctness tests:

   ```sh
   python -m pytest -q
   ```

For a runtime-only install, use `python -m pip install -r requirements.txt`.
Runtime versions are PokerKit 0.7.8, NumPy 2.3.5, PyTorch 2.15.0, and Gymnasium 1.4.0.
Verified in a fresh Python 3.12.12 virtual environment: 204 tests pass with
pytest 9.2.0, and `python -m pip check` reports no conflicts.

## Fixed-opponent PPO

```sh
python scripts/train.py --config configs/ppo_fixed.json --updates 4 --rollout-steps 256 --output-dir runs/part3_smoke
python scripts/evaluate.py --agent-a neural --checkpoint-a runs/part3_smoke/policy_latest.pt --agent-b heuristic --hands 100 --seed 10000 --output runs/part3_smoke/match.json
python scripts/train.py --resume runs/part3_smoke/training_latest.pt --updates 8
```

`--updates` is the total target, including completed updates on resume. Defaults
are 100 updates, 2,048 learner decisions per batch, eight synchronous environments,
100 BB, heuristic opponent, seed 0, CPU, and one Torch thread. Collection finishes
active hands after reaching the decision target, so batch sizes can exceed it.
Use `--opponent random`, `--stack-bb 200`, or an available `--device cuda` as needed.
GPU execution remains unverified; the recorded smoke run uses CPU.

Each run saves `run_config.json`, `metrics.jsonl`, `training_latest.pt` for resume,
and `policy_latest.pt` for evaluation/serving. A fresh run requires an empty output
directory. Resume can continue in the checkpoint directory or an empty new one;
only device and target updates may change. Exact CPU replay requires the same
code, dependencies, hardware behavior, and thread count. See [TRAINING.md](docs/TRAINING.md).

## Diagnostic matches and checkpoints

```sh
python scripts/evaluate.py --agent-a heuristic --agent-b random --hands 1000 --output runs/match.json
python scripts/evaluate.py --agent-a neural --agent-b heuristic --stack-bb 200 --hands 1000 --output runs/neural_match.json
```

The second command uses an untrained neural policy. Each deal is played twice
with the agents swapping seats; hand counts must be positive and even. Defaults
are 100 BB, seed 0, CPU, and one Torch thread. `--seed` controls deals and agent
sampling; `--model-seed` controls untrained initialization. `--deterministic`
uses argmax actions for neural agents. Reports include per-hand returns and bb/100.

To verify checkpoint-backed play with initial, untrained weights:

```sh
python -c "from poker_bot.agents import PolicyAgent, save_policy; save_policy(PolicyAgent.untrained(), 'runs/initial_policy.pt')"
python scripts/evaluate.py --agent-a neural --checkpoint-a runs/initial_policy.pt --hands 100 --output runs/checkpoint_match.json
```

Load PPO exports through the same checkpoint arguments.
See [the policy contract](docs/POLICY.md) for batch inference and checkpoint APIs.

## Simulation timing and profiling

```sh
python scripts/benchmark_env.py --output runs/environment_timing.json
python scripts/benchmark_env.py --hands 200 --trials 1 --profile runs/environment.prof
python -c "import pstats; pstats.Stats('runs/environment.prof').strip_dirs().sort_stats('cumulative').print_stats(20)"
```

The default timing uses 100 warm-up hands and three trials of 2,000 hands per
workload (random-legal/check-call) at 100/200 BB. Output includes hardware,
versions, seeds, elapsed time, hands/second, and decisions/second. Profile collection
is a separate pass, excluded from reported throughput. Adjust `--stack-bb`,
`--workload`, `--hands`, `--warmup`, `--trials`, and `--seed` as needed.

## Policy inference timing

```sh
python scripts/benchmark_policy.py --output runs/policy_timing.json
```

This measures forward-only and encoding-plus-inference for batches 1/32/128,
using 100 warm-up iterations and three trials of 1,000 iterations. Observations
are collected before timing; the latter mode includes masking, sampling, and
output conversion. Use `--iterations`, `--warmup`, `--trials`, `--batch-sizes`,
`--threads`, `--device`, and `--seed` to change settings. GPU timings synchronize
the selected device. Results are separate from complete-hand throughput.
