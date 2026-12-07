# Setup

Run these commands from the repository root with Python 3.11 or newer available.

1. Create and activate a virtual environment:

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the editable package and test dependencies:

   ```sh
   python -m pip install -e '.[api,dev]'
   ```

3. Verify the package can be imported:

   ```sh
   python -c "import poker_bot; print(poker_bot.__name__)"
   ```

4. Run correctness tests:

   ```sh
   python -m pytest -q
   ```

For training/evaluation without API or test dependencies, use
`python -m pip install -r requirements.txt`. For API serving alone, install `.[api]`.
Runtime versions are PokerKit 0.7.8, NumPy 2.3.5, PyTorch 2.15.0, and Gymnasium 1.4.0.
Verified in Python 3.12.12: 269 tests pass with
pytest 9.2.0, and `python -m pip check` reports no conflicts.

## Interactive API

```sh
python -m poker_bot.api
```

Open `http://127.0.0.1:8000/docs` to create a session, submit legal preset actions
with the returned revision, and start subsequent hands. The included checkpoint
loads once on CPU; bot cards remain hidden until showdown. Each hand resets to
200 BB, while the session keeps cumulative net results.

Use `--host 0.0.0.0` when a host requires an external bind address and `--port`
or `PORT` for its assigned port. The launcher uses one worker because sessions
are in memory; restarting loses active games. Do not enable URL-bearing access
logs: session IDs grant access to their game.

Configuration, endpoints, model replacement, latency reproduction, and the
Part 7 hosting handoff are in [API.md](docs/API.md). No frontend is hosted yet.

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
CPU/CUDA self-play smoke execution is verified on Duke; see [SELF_PLAY.md](docs/SELF_PLAY.md).

Each run saves `run_config.json`, `metrics.jsonl`, `training_latest.pt` for resume,
and `policy_latest.pt` for evaluation/serving. A fresh run requires an empty output
directory. Resume can continue in the checkpoint directory or an empty new one;
only device and target updates may change. Exact CPU replay requires the same
code, dependencies, hardware behavior, and thread count. See [TRAINING.md](docs/TRAINING.md).

## Parallel self-play on Duke

The completed campaign and included `models/trained_policy.pt` are described in
[the overnight handoff](docs/OVERNIGHT_TRAINING.md). Duke access is needed to run
new training, not to load or evaluate that CPU-portable export.

The `duke` SSH alias must already authenticate without a password prompt. Sync
the current source before submitting; output prints a content-addressed release.
Setup installs Python 3.12.12 and the pinned CUDA-capable dependencies in scratch,
then executes the initial CPU/GPU smoke checks on a compute node. Run setup once,
and avoid replacing its shared environment during active jobs.

```sh
python scripts/duke.py sync
python scripts/duke.py setup --workers 4 --gpu-type a6000 --hours 1
python scripts/duke.py smoke --workers 4 --gpu-type a6000 --hours 1
python scripts/duke.py benchmark --workers 16 --gpu-type a6000 --hours 3
python scripts/duke.py pilot --workers 16 --gpu-type a6000 --hours 2
python scripts/duke.py status
```

Wait for each correctness gate before proceeding to the next. GPU types are
selected explicitly (`a5000` is also supported); availability and queue estimates
change. Use `--test-only` for scheduler estimates without submitting. Every job
uses one node, one task, `workers + 1` CPUs, 32 GB RAM, and at most one GPU.
Slurm CPU units can include SMT threads; scaling is measured by worker count.
The benchmark keeps a 17-CPU allocation; the pilot verifies production resources.

Fetch completed runs using the printed job ID:

```sh
python scripts/duke.py fetch integrated-JOBID
python scripts/duke.py fetch benchmark-JOBID
python scripts/duke.py fetch pilot-JOBID
python scripts/estimate_training.py --benchmark runs/duke/benchmark-JOBID/benchmark.json --pilot runs/duke/pilot-JOBID --workers 16 --output runs/duke/estimate.json
python -m pip install -e '.[analysis]'
python scripts/plot_training.py runs/duke/pilot-JOBID --output runs/duke/pilot_curves.png
```

The estimate includes checkpoint/validation overhead and a conservative margin;
queue time is reported separately. After reviewing it, submit the three-seed
array explicitly, choosing updates/resources from that report:

```sh
python scripts/duke.py train --workers 16 --gpu-type a6000 --updates 916 --hours 4 --test-only
# Remove --test-only only when ready to launch the main campaign.
python scripts/duke.py fetch main-ARRAYJOBID
python scripts/duke.py resume --checkpoint /usr/xtmp/NETID/ppo-poker-bot/runs/RUN/training_latest.pt --workers 16 --gpu-type a6000 --updates 916 --hours 4
```

After the campaign, confirm each seed's top two retained checkpoints on 10,000
common validation hands and write `models/selected/`:

```sh
python scripts/select_policy.py runs/duke/main-ARRAYJOBID/seed-{0,1,2}
```

This is model selection, not Part 5's independent final test.
The helper ranks by heuristic score alone. The completed campaign's cross-opponent
check led to the balanced selection documented in the handoff; use
`models/trained_policy.pt` as the frozen starting model for Part 5.

Use `--device cpu` for CPU-only production if its measured runtime plus queue
delay is preferable. The self-play configuration fixes 200 BB and uses a bounded
pool; two resume generations and periodic exports bound disk use. Rollouts stay
in memory. Retrieve important results because Duke scratch is not backed up.
See [SELF_PLAY.md](docs/SELF_PLAY.md) for checkpoint and sampling behavior.

## Held-out evaluation

The frozen protocol in `configs/evaluation.json` compares four retained policies
against heuristic/random opponents at 200 BB, with 10,000 hands per matchup.
Run locally, or submit CPU-only Slurm jobs using the existing Duke environment:

```sh
python scripts/evaluate_suite.py --output-dir runs/evaluation
python scripts/duke.py sync
python scripts/duke.py evaluate --pilot
# After checking the pilot, submit the eight-match array:
python scripts/duke.py evaluate
python scripts/duke.py fetch evaluation-ARRAYJOBID
python -m pip install -e '.[analysis]'
python scripts/report_evaluation.py runs/duke/evaluation-ARRAYJOBID --output-dir docs
```

Use either the local or Slurm run; the local command runs the whole suite.
Each Slurm task requests one CPU, 4 GiB, and ten minutes, with at most four tasks
at once. Completed outputs are hash-verified and skipped on rerun. Use
`--case-index 0` through `7` to repeat a single local matchup. See
[results and failure analysis](docs/EVALUATION.md) for metric definitions and evidence.
GTO Wizard was skipped after authentication failed; no key or external service is
needed to reproduce the submitted evaluation.

## Individual matches and checkpoints

```sh
python scripts/evaluate.py --agent-a heuristic --agent-b random --hands 1000 --output runs/match.json
python scripts/evaluate.py --agent-a neural --agent-b heuristic --stack-bb 200 --hands 1000 --output runs/neural_match.json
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
python scripts/evaluate.py --agent-a neural --checkpoint-a runs/initial_policy.pt --hands 100 --output runs/checkpoint_match.json
```

Load PPO exports through the same checkpoint arguments.
See [the policy contract](docs/POLICY.md) for batch inference and checkpoint APIs.

## Simulation timing and profiling

```sh
python scripts/benchmark_env.py --output runs/environment_timing.json
python scripts/benchmark_env.py --hands 200 --trials 1 --profile runs/environment.prof
python scripts/benchmark_policy.py --checkpoint models/trained_policy.pt --output runs/selected_policy_timing.json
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
