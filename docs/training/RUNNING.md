# Reproduce training

Commands run from the repository root. Duke access is only needed for new cluster jobs.

## Fixed-opponent PPO

```sh
python scripts/training/train.py --config configs/ppo_fixed.json --updates 4 --rollout-steps 256 --output-dir runs/part3_smoke
python scripts/evaluation/evaluate.py --agent-a neural --checkpoint-a runs/part3_smoke/policy_latest.pt --agent-b heuristic --hands 100 --seed 10000 --output runs/part3_smoke/match.json
python scripts/training/train.py --resume runs/part3_smoke/training_latest.pt --updates 8
```

`--updates` is the total target, including completed updates on resume. Defaults
are 100 updates, 2,048 learner decisions per batch, eight synchronous environments,
100 BB, heuristic opponent, seed 0, CPU, and one Torch thread. Collection finishes
active hands after reaching the decision target, so batch sizes can exceed it.
Use `--opponent random`, `--stack-bb 200`, or an available `--device cuda` as needed.
CPU/CUDA self-play smoke execution is verified on Duke; see [SELF_PLAY.md](../architecture/SELF_PLAY.md).

Each run saves `run_config.json`, `metrics.jsonl`, `training_latest.pt` for resume,
and `policy_latest.pt` for evaluation/serving. A fresh run requires an empty output
directory. Resume can continue in the checkpoint directory or an empty new one;
only device and target updates may change. Exact CPU replay requires the same
code, dependencies, hardware behavior, and thread count. See [TRAINING.md](../architecture/TRAINING.md).

## Parallel self-play on Duke

The completed campaign and included `models/trained_policy.pt` are described in
[the original training report](README.md). Duke access is needed to run
new training, not to load or evaluate that CPU-portable export.

The `duke` SSH alias must already authenticate without a password prompt. Sync
the current source before submitting; output prints a content-addressed release.
Setup installs Python 3.12.12 and the pinned CUDA-capable dependencies in scratch,
then executes the initial CPU/GPU smoke checks on a compute node. Run setup once,
and avoid replacing its shared environment during active jobs.

```sh
python scripts/slurm/duke.py sync
python scripts/slurm/duke.py setup --workers 4 --gpu-type a6000 --hours 1
python scripts/slurm/duke.py smoke --workers 4 --gpu-type a6000 --hours 1
python scripts/slurm/duke.py benchmark --workers 16 --gpu-type a6000 --hours 3
python scripts/slurm/duke.py pilot --workers 16 --gpu-type a6000 --hours 2
python scripts/slurm/duke.py status
```

Wait for each correctness gate before proceeding to the next. GPU types are
selected explicitly (`a5000` is also supported); availability and queue estimates
change. Use `--test-only` for scheduler estimates without submitting. Every job
uses one node, one task, `workers + 1` CPUs, 32 GB RAM, and at most one GPU.
Slurm CPU units can include SMT threads; scaling is measured by worker count.
The benchmark keeps a 17-CPU allocation; the pilot verifies production resources.

Fetch completed runs using the printed job ID:

```sh
python scripts/slurm/duke.py fetch integrated-JOBID
python scripts/slurm/duke.py fetch benchmark-JOBID
python scripts/slurm/duke.py fetch pilot-JOBID
python scripts/training/estimate_training.py --benchmark runs/duke/benchmark-JOBID/benchmark.json --pilot runs/duke/pilot-JOBID --workers 16 --output runs/duke/estimate.json
python -m pip install -e '.[analysis]'
python scripts/visualization/plot_training.py runs/duke/pilot-JOBID --output runs/duke/pilot_curves.png
```

The estimate includes checkpoint/validation overhead and a conservative margin;
queue time is reported separately. After reviewing it, submit the three-seed
array explicitly, choosing updates/resources from that report:

```sh
python scripts/slurm/duke.py train --workers 16 --gpu-type a6000 --updates 916 --hours 4 --test-only
# Remove --test-only only when ready to launch the main campaign.
python scripts/slurm/duke.py fetch main-ARRAYJOBID
python scripts/slurm/duke.py resume --checkpoint /usr/xtmp/NETID/ppo-poker-bot/runs/RUN/training_latest.pt --workers 16 --gpu-type a6000 --updates 916 --hours 4
```

After the campaign, confirm each seed's top two retained checkpoints on 10,000
common validation hands and write `models/selected/`:

```sh
python scripts/training/select_policy.py runs/duke/main-ARRAYJOBID/seed-{0,1,2}
```

This is model selection, separate from independent final testing.
The helper ranks by heuristic score alone. The completed campaign's cross-opponent
check led to the balanced selection documented in the training report; use
`models/trained_policy.pt` as the frozen policy for the recorded evaluation.

Use `--device cpu` for CPU-only production if its measured runtime plus queue
delay is preferable. The self-play configuration fixes 200 BB and uses a bounded
pool; two resume generations and periodic exports bound disk use. Rollouts stay
in memory. Retrieve important results because Duke scratch is not backed up.
See [SELF_PLAY.md](../architecture/SELF_PLAY.md) for checkpoint and sampling behavior.
