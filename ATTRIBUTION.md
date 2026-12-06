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

## Project and Course Materials

The project author supplied the poker-agent design and constraints. Repository and submission requirements follow the Duke Intro to Applied Machine Learning final project instructions and rubric supplied by the author.

## External Resources

- [PokerKit 0.7.8](https://github.com/uoftcprg/pokerkit/tree/v0.7.8), MIT license: game rules, dealing, hand evaluation, and settlement. Its API/source were inspected to verify heads-up seat mapping and explicit dealing controls; the environment and tests are project-specific code.
- [pytest](https://docs.pytest.org/), MIT license: correctness tests (development dependency).
- [NumPy 2.3.5](https://numpy.org/), BSD license: batched feature arrays.
- [PyTorch 2.15.0](https://pytorch.org/), BSD-style license with bundled third-party
  notices: policy/value network, masked categorical probabilities, and automatic
  differentiation. Orthogonal actor/value initialization is a conventional PPO
  setup; the project-specific network/inference implementation uses PyTorch APIs.
