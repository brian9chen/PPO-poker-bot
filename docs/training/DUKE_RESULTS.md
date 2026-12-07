# Duke training readiness

Initial readiness checks recorded December 6, 2026. The main campaign has since
completed; see the [trained-model results](README.md).

## Correctness and pilot

219 local tests pass. Duke CPU/CUDA smoke checks verify pool promotion/eviction,
resume, exact CPU replay, and loading GPU exports for CPU inference. The
[smoke record](data/duke_smoke.json) and [pilot record](data/duke_pilot.json) retain evidence.

The GPU pilot completed 50 updates, 1,649,469 learner decisions, and 916,048 hands
in 318.3 seconds of trainer time (332 seconds including launch/import overhead).
Weights changed (L2 distance 15.68), all metrics remained finite, and the fetched
policy completed a local 100-hand 200 BB match. These establish pipeline behavior;
they do not establish convergence or strong poker play.

![Pilot diagnostics](figures/duke_pilot.png)

## Throughput

Hardware: Xeon Gold 5317 at 3.00 GHz, RTX A6000, Python 3.12.12, Torch
2.15.0+cu132. CPU workers perform simulation and all rollout inference. Each
update targets 32,768 learner decisions across 128 environments; four PPO epochs,
1,024-sample minibatches, and checkpoint writes are included. All cells shared
a 17-CPU Slurm allocation. Slurm CPU units include SMT threads.

| Optimizer | CPU workers | Decisions/second | Seconds/update |
|---|---:|---:|---:|
| CPU | 1 | 701 | 47.07 |
| CPU | 4 | 2,747 | 12.02 |
| CPU | 8 | 4,915 | 6.72 |
| CPU | 16 | 5,729 | 5.76 |
| CUDA | 8 | 4,421 | 7.47 |
| CUDA | 16 | 5,209 | 6.34 |

[Raw measurements](data/duke_benchmark.json): three warm-up updates followed by ten
timed updates per repeat, twice per parallel configuration. The serial baseline
completed one capped repeat with eight timed updates; the user cancelled its
remaining confirmation. Its partial second repeat is excluded from this table.

The hybrid configuration improves throughput about 7.4× over the serial baseline.
CPU optimization is approximately 10% faster than CUDA for this small network;
the GPU provides actual training computation, not a measured speedup here.
At the launch checks, CPU-only scheduling was several days out while A6000 jobs
could start promptly. Choose the hybrid queue for the planned campaign and refresh
availability before launch.

## Capacity and launch budget

The pilot's observed whole-job cgroup memory peak was 6.54 GiB against 32 GiB
requested. Slurm's summed-process MaxRSS was 10.53 GiB; shared mappings can inflate
that measure. Raw rollout arrays were approximately 50.1 MiB; GPU tensor memory
peaked at 62.4 MiB. Pool capacity stays fixed at eight, so extending training
does not retain additional rollout history or an unbounded number of models.

Remote pilot artifacts occupied approximately 4.2 MiB with hard-link aliases
counted once; the shared environment occupied 5.4 GB. Two resume generations and
periodic policy exports put a conservative output allowance below 100 MiB per
main run. Store these in Duke scratch and fetch completed results locally;
[scratch is temporary and unbacked](https://computing.cs.duke.edu/storage/disk_usage/).

Proposed main campaign: seeds 0/1/2, 200 BB, 16 workers, 17 requested CPUs,
one A6000, 32 GiB, and 916 updates per seed (about 30 million learner decisions).
The [measured estimate](data/duke_training_estimate.json) includes validation/checkpoint
overhead and a 20% margin: 1.69 hours typical or 2.10 hours conservative per seed.
That is approximately 2.1 hours with three concurrent jobs or 4.2 hours in two
waves, excluding queue delay. Later policy behavior can change simulation cost.
Request four hours of walltime per job and save/resume at update boundaries.

Use [training reproduction](RUNNING.md) for sync, test-only submission, three-seed launch,
retrieval, plotting, and validation-based checkpoint selection. The main
campaign is now complete; [Part 5 held-out evaluation](../evaluation/README.md) is also complete.
