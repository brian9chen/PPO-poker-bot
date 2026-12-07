# Attribution

## AI Assistance

OpenAI Codex generated the repository scaffold, package configuration, ignore rules, documentation, and implementation session plan on December 5, 2026, following the project author's instructions. Generated Python package files carry a file-level attribution comment.

OpenAI Codex implemented the heads-up environment, private seeded dealing, seat mapping, terminal rewards, nine-action betting abstraction, protected observations, derived features, pytest suite, benchmark/profiling script, and related documentation on December 5, 2026. The author approved the interface and implementation plan; generated code carries file-level attribution. Hand-calculated fixtures verify settlement and bet translation; replay, information-isolation, and seeded random-hand checks verify the wrapper. Pot odds exclude uncallable excess wagers, and own cards are retained privately across engine mucking for terminal player views. The benchmark reports local measurements without optimizing the simulator or claiming trained-agent performance.

OpenAI Codex implemented the Part 2 random/rule-based baselines, actor-relative
observation encoder, masked policy/value network, seeded batch inference,
portable checkpoint validation/loading, paired-seat matches, evaluation and
inference-benchmark commands, and their tests on December 5, 2026,
following the author's approved plan. The
heuristic is project-specific and is not borrowed poker strategy. Gradient tests
verify differentiable masked decisions without performing a training update.
Checkpoint tests cover prediction/sampling round-trips, incompatible metadata,
malformed/nonfinite weights, and preservation of an existing file after save failure.
Recorded baseline matches use project-generated hands and untrained neural
weights; no external poker dataset, model, or benchmark data was used.

OpenAI Codex implemented Part 3 on December 6, 2026, following the author's approved
plan: Gymnasium learner adapter, shared encoded inference, complete-hand batched
rollouts, custom GAE/clipped PPO, training-resume checkpoints, CLI/configuration,
tests, and smoke evidence. Generated Python files carry attribution comments.
Hand-calculated fixtures verify the objectives; CPU save/load tests compare exact
weights, Adam state, subsequent samples, and nontiming metrics with uninterrupted
training. The recorded four-update run changed weights and produced a playable
policy export; no strategic convergence, self-play, or GPU training is claimed.

OpenAI Codex implemented Part 4's parallel CPU collector, frozen opponent pool,
portable pool/worker checkpoints, minimal KL guard, bounded artifact retention,
Duke/Slurm launch and retrieval tools, timing/resource measurements, and plotting
on December 6, 2026, following the author's approved plan. Tests verify independent
opponent streams, frozen snapshots, learner-only updates, exact CPU resume,
worker failure cleanup, signals, and artifact hashes. Actual Duke CPU/CUDA smoke
runs and retrieved exports are recorded in `docs/duke_smoke.json`; longer training
and strategic conclusions require their own evidence.

OpenAI Codex supervised the three authorized Duke runs, retrieved and verified
their artifacts, generated training/validation evidence, and prepared the model
handoff on December 6, 2026. A random-opponent cross-check exposed specialization
in heuristic-only checkpoint selection; a retained earlier checkpoint was chosen
using both validation baselines. No extra training run or external benchmark data
was used. Selection/uncertainty limitations are documented in the handoff.

OpenAI Codex implemented Part 5's terminal outcome records, paired uncertainty,
showdown metrics, frozen CPU/Slurm evaluation suite, and analysis/reporting on
December 6, 2026, following the author's approved scope. Hand-calculated tests
cover metrics and settlement; replay and artifact checks protect reproducibility.
The GTO Wizard key failed authentication, so the author requested skipping that
integration. No external hands were played and no benchmark data was used.

OpenAI Codex implemented Part 6 on December 6, 2026, following the author's
approved plan: CPU checkpoint serving, isolated game sessions, protected human
views, preset actions, revision validation, FastAPI routes, operational logging,
integration tests, and a localhost HTTP latency/memory benchmark. Tests include
real-checkpoint hands and controlled folds, all-ins, and ties. No model training,
frontend, or hosted deployment was performed in this increment.

OpenAI Codex implemented Part 7's browser poker table, session restoration and
safe request recovery, static asset serving, client tests, and Render Free
Blueprint/build configuration on December 6, 2026, following the author's approved
plan. Browser checks used the actual checkpoint for folds, showdown, all-in
settlement, repeated hands, refresh recovery, and desktop/mobile layouts. Cards,
styling, and icons use local HTML/CSS/Unicode; no external image assets were used.
A fresh CPU-only Linux x86-64 build and constrained API workload are recorded in
`docs/render_validation.json`; this was Docker emulation, not a hosted measurement.
Public deployment verification remains pending.

On December 7, 2026, OpenAI Codex replaced the active Render deployment with a
Vercel static frontend build and Railway CPU Dockerfile at the author's request.
The frontend build generates same-origin API rewrites from `RAILWAY_BACKEND_URL`;
tests exercise asset isolation, configuration errors, and proxied HTTP session
methods/bodies/status. Existing model weights, rules, and API schemas were preserved.
Hosted account setup and public deployment verification remain pending.

## Project and Course Materials

The project author supplied the poker-agent design and constraints. Repository and submission requirements follow the Duke Intro to Applied Machine Learning final project instructions and rubric supplied by the author.

## External Resources

- [PokerKit 0.7.8](https://github.com/uoftcprg/pokerkit/tree/v0.7.8), MIT license: game rules, dealing, hand evaluation, and settlement. Its API/source were inspected to verify heads-up seat mapping and explicit dealing controls; the environment and tests are project-specific code.
- [pytest](https://docs.pytest.org/), MIT license: correctness tests (development dependency).
- [FastAPI](https://fastapi.tiangolo.com/), MIT license: typed HTTP routes,
  OpenAPI, validation, and startup lifespan. Its lifespan/testing documentation
  informed startup model loading and integration tests.
- [Uvicorn](https://www.uvicorn.org/), BSD license: single-process ASGI serving.
- [HTTPX 2](https://pypi.org/project/httpx2/), BSD license: Starlette's HTTP test client.
- [Render documentation](https://render.com/docs/infrastructure-as-code): Blueprint,
  Python runtime, health checks, and free-tier configuration. The Linux build uses
  [PyTorch's CPU wheel index](https://download.pytorch.org/whl/cpu/torch/).
- [Vercel Build Output API](https://vercel.com/docs/build-output-api/configuration):
  static deployment output, proxy routing, and response headers.
- [Railway Dockerfiles](https://docs.railway.com/builds/dockerfiles): deployment
  image detection and runtime setup for CPU-only model serving.
- [Node.js test runner](https://nodejs.org/api/test.html): dependency-free client
  behavior tests; Node is not a production dependency.
- [NumPy 2.3.5](https://numpy.org/), BSD license: batched feature arrays.
- [PyTorch 2.15.0](https://pytorch.org/), BSD-style license with bundled third-party
  notices: policy/value network, masked categorical probabilities, and automatic
  differentiation. Orthogonal actor/value initialization is a conventional PPO
  setup; the project-specific network/inference implementation uses PyTorch APIs.
- [Gymnasium 1.4.0](https://gymnasium.farama.org/api/env/), MIT license: standard
  environment interface, spaces, seeding, and environment checker. Its
  [time-limit guidance](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
  informed termination versus truncation bootstrapping.
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
  (2017): clipped policy objective and minibatch optimization. The project uses its
  own PyTorch implementation rather than a PPO library.
- Schulman et al., [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)
  (2015): GAE advantage estimator.
- [OpenAI Spinning Up PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html):
  reference for KL-based stopping within a PPO update; implementation is project-specific.
- [Duke CS cluster documentation](https://computing.cs.duke.edu/): Slurm submission,
  CPU/GPU resources, modules, and scratch/local storage policies.
- [Matplotlib](https://matplotlib.org/), PSF-based license: optional exported training plots.

OpenAI Codex implemented the separate GTO Wizard research API benchmark on
December 7, 2026: native-chip observation/action translation, shared preset sizing,
CPU inference, durable request/decision journaling, conservative recovery, and a
resumable Mac launcher. The official API schema/client informed the protocol;
project tests compare encoded observations with PokerEnv and simulate lost
responses, quotas, restarts, and exact target accounting. Live run evidence is
kept separately from the original simulator evaluation.

OpenAI Codex added the draw-feature continuation experiment on December 7, 2026:
visible-card flush/straight draw inputs, backward-compatible encoder schemas,
zero-column warm start from the selected model, fresh-optimizer provenance, and
single-job Duke launch/resume support. Hand-calculated fixtures, prediction
preservation, new-column gradients, and exact checkpoint resume are tested.
