# Parallel self-play and Duke runs

`configs/ppo_self_play.json` selects 200 BB, 128 total environments, 32,768
learner decisions per update, four PPO epochs, and a single optimizer device.
The configured 916 updates are a maximum work budget, not a convergence claim.

## Collection and opponents

Persistent spawned workers perform simulation, encoding, and inference on CPU.
Each receives the same frozen learner weights at an update boundary. Workers
finish active hands, compute per-hand GAE, and return only learner transitions.
The coordinator merges in worker order, normalizes advantages globally, and
optimizes on CPU or CUDA. No asynchronous collection or multi-GPU training is used.

Per hand, opponent sampling is 20% heuristic, 40% newest snapshot, and 40%
uniformly selected older snapshots. When only one snapshot exists it receives
the full 80% neural share. Every 25 updates a frozen learner snapshot is added;
the initial policy and latest seven promotions are retained. Opponent weights
are cached within each worker, but each hand has an independent sampling stream.
The existing adapter alternates positions and preserves terminal learner rewards.
`pool_ids` records the pool after promotion; collection's `opponent_counts`
identifies the policies actually encountered before that promotion.

Training format 2 embeds the pool, optimizer, worker sampling generators, and
environment boundary states. Fixed-opponent serial runs retain format 1 support.
Exact CPU resume requires unchanged code/runtime, workers, and configuration;
only the device and total target updates may change. Cross-device trajectories
need not match. A worker exception or timeout aborts collection and closes siblings.

The KL guard stops remaining minibatches when sampled approximate KL exceeds
1.5 times `target_kl`; it does not stop the run or roll back prior optimizer steps.
No validation plateau stopping is implemented.

## Storage and validation

Rollouts live only in memory; saved state never contains PokerKit games or replay
history. Two immutable resume generations, latest/previous hard-link aliases,
and periodic policy exports bound checkpoint storage. `artifacts.json` hashes
the committed training/policy generation. Logs grow with updates and validation
hands, not with all simulated game states. Validation stores paired returns,
not complete observations. A fresh run needs an empty directory.

`--validate` checks 2,000 paired-seat hands per baseline initially, every 50
updates, and at completion. It clones CPU policies without changing training
sampling. Fixed validation deals begin at 10,000,000 and 10,100,000; these are
model-selection data, not held-out testing. [Final evaluation](../evaluation/README.md)
uses independent seeds.

Metrics include PPO losses, entropy, KL, clipping, gradient norms, decisions,
collection/optimization/checkpoint/validation times, rollout bytes, and process
peak RSS. Worker timing sums overlap in wall time; opponent timing includes
its observation encoding. Simulation/encoding excludes timed opponent calls.
Summed worker peak RSS is a conservative bound, not simultaneous live memory.
Use Slurm accounting to cross-check job memory. CUDA optimization timing includes
device synchronization and rollout transfer.

## Duke workflow

The launcher stores environments/cache/source/releases/results in
`/usr/xtmp/<NetID>/ppo-poker-bot`, with per-job temporary files under `/var/tmp`.
Scratch is unbacked and temporary: fetch completed results locally. Keep heavy
I/O out of home directories. See [Duke storage](https://computing.cs.duke.edu/storage/disk_usage/)
and [Slurm](https://computing.cs.duke.edu/compute/slurm/).

`scripts/slurm/duke.py sync` hashes all nonignored source files and writes an immutable
release manifest including the Git revision. Jobs import that release's code;
later local edits do not alter an existing run. The environment is shared across
releases and must not be upgraded during active jobs.

Submission, status, and retrieval commands are in [training reproduction](../training/RUNNING.md). Fetch
after job completion/interruption; copying an actively changing run can require
a retry if its manifest advances. Retrieval verifies committed checkpoint hashes.
SIGUSR1/TERM/INT requests a stop after the current update. Hard termination can
lose that update; resume the previous committed boundary. Longer campaigns are
launched explicitly and are never started by setup, smoke, or benchmark commands.
