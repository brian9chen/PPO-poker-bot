# Attribution

## AI assistance

I used OpenAI Codex to generate and revise substantial portions of the Python, JavaScript, HTML/CSS, tests, deployment scripts, and documentation. Codex also ran training/evaluation jobs I authorized and helped interpret results. I supplied the project direction and approved design and experiment choices. Generated source files include attribution comments.

| Area | Generated work and substantive revisions |
|---|---|
| Environment | PokerKit wrapper, action abstraction, observations, rewards, and Gymnasium adapter. Fixes addressed heads-up seat mapping, contestable-pot odds for uncallable bets, and preservation of a player's own cards after mucking. Tests check settlement, privacy, and replay. |
| Policy and PPO | Encoders, masked inference, network, learner-only rollouts, GAE, clipped PPO, frozen opponent pool, parallel collection, and resumable checkpoints. Tests check legal probabilities, terminal rewards, gradients, schema compatibility, and exact CPU resume. |
| Experiments | Cluster scripts, checkpoint selection, paired evaluation, plots, and reports. Heuristic-only selection produced a specialist that lost to random play; selection was revised using both opponents on validation data. Final test deals remained separate. |
| Recovery model | Gradient diagnosis, separate actor/critic networks, reward scaling, visible-card strength, heuristic-supervised initialization, and action-type entropy. Checks verify privacy and critic isolation. The [report](docs/training/RECOVERY.md) records combined changes and their limits. |
| App and deployment | API, browser UI, session recovery, rate limits, and hosting configuration. Fixes prevent repeated bets after lost responses and expose the actual sampled distribution only after a hand. Integration tests use the included model. |
| External benchmark and continuation | GTO Wizard adapter/journal and draw-feature warm start. Tests check engine agreement, request probabilities, recovery, prediction preservation, and new-feature gradients. Both experiments retain their actual outcomes. |

These fixes and checks also used Codex assistance. The table describes the development process, not debugging performed independently of AI.

## Data, models, and assets

PokerKit generated training hands and validation/test deals. No external poker training dataset or pretrained model was used. The current model started from fresh weights, learned project-heuristic labels, then trained with self-play PPO and calibration. GTO Wizard was used only to evaluate the original model; none of its responses trained or selected the recovery policy.

The table uses local HTML/CSS/Unicode for cards and icons. Presentation figures were generated with Matplotlib from project results and architecture. Course instructions and rubric came from Duke ECE386/CS372.

## Libraries and services

Runtime versions are pinned in `pyproject.toml`. Implementations use these libraries rather than copied PPO training code:

- [PokerKit](https://github.com/uoftcprg/pokerkit/tree/v0.7.8), MIT: poker rules, dealing, hand evaluation, and settlement. Its source/API informed seat mapping and explicit dealing.
- [PyTorch](https://pytorch.org/), BSD-style: neural networks, masked distributions, initialization, and automatic differentiation.
- [NumPy](https://numpy.org/), BSD: feature arrays and numerical analysis.
- [Gymnasium](https://gymnasium.farama.org/api/env/), MIT: environment interface, spaces, and checker. Its [time-limit guidance](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) informed termination/truncation bootstrapping.
- [FastAPI](https://fastapi.tiangolo.com/), MIT, and [Uvicorn](https://www.uvicorn.org/), BSD: HTTP validation, routes, model startup, and serving.
- [HTTPX](https://www.python-httpx.org/) and [HTTPX 2](https://pypi.org/project/httpx2/), BSD: external API transport and HTTP integration tests.
- [pytest](https://docs.pytest.org/), MIT, and the [Node test runner](https://nodejs.org/api/test.html): Python and frontend checks.
- [Matplotlib](https://matplotlib.org/), PSF-based: training, evaluation, and presentation figures. Python standard-library tools handle CLI, concurrency, logging, serialization, and file operations.
- [GTO Wizard research API](https://researcher.gtowizard.com/docs) and [official client](https://github.com/gtowizard-ai/researcher-api-client): benchmark protocol and retry/reconciliation reference.
- [Duke CS computing](https://computing.cs.duke.edu/): Slurm, CPU/GPU resources, and scratch storage. [Railway](https://docs.railway.com/builds/dockerfiles), [Vercel](https://vercel.com/docs/build-output-api/configuration), and [PyTorch CPU wheels](https://download.pytorch.org/whl/cpu/torch/) informed deployment.

## Research references

- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (2017): clipped policy objective and minibatch optimization.
- Schulman et al., [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) (2015): advantage estimator.
- [OpenAI Spinning Up PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html): reference for KL-based stopping within an update.
- Moravčík et al., [DeepStack](https://arxiv.org/abs/1701.01724) (2017): motivation for imperfect-information poker research. No DeepStack code or weights were used.
