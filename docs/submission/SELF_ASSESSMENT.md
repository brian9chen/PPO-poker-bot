# Rubric evidence and draft self-assessment

Target: **103/100** = ML **73** + Following Directions **15** + Cohesion **15**. This is a repository evidence draft, not the submitted course self-assessment. Transfer the final selections into the official Canvas template and add the author’s reflection.

## Machine Learning

The current app uses the [recovery policy](../training/RECOVERY.md), with a separate
200,000-hand old/new final comparison and explicit strength features. Earlier
campaigns and failure analysis below remain historical evidence; earlier inference
timings and GTO Wizard results must not be presented as measurements of this model.

Select at most 15 items; each stackable add-on consumes a selection. Each distinct contribution counts once. The recommended 15 below total **94 raw points**, capped at 73. This replaces the original plan’s 5-point architecture claim with 3-point measured inference timing to reduce overlap with custom PPO. Production deployment remains conditional until its operational evidence is verified on the deployed release; without it the other 14 total **84**. Rubric acceptance is determined by course staff.

| # | Claim | Points | Evidence and limits |
|---:|---|---:|---|
| 1 | Individual project | 10 | Author’s individual-project declaration in the root README; confirm in the official self-assessment. AI assistance is attributed separately. |
| 2 | Functional deployed web UI | 10 | Public app linked in README; [public smoke](../deployment/data/public_validation.json) verifies real-model hands, restoration, and deletion. |
| 3 | Multi-agent training/self-play | 10 | `src/poker_bot/training/self_play.py`, `parallel.py`; frozen pool selection/promotion and [actual campaign records](../training/data/main_training_runs.json). Distinct from the PPO objective. |
| 4 | Substantial custom policy gradient/PPO | 10 | `training/rollouts.py`, `ppo.py`, `trainer.py`; learner-only trajectories, GAE, masked clipped objective, minibatches; [mechanism](../architecture/TRAINING.md) and loss/resume tests. Do not also claim library PPO or actor-critic for this work. |
| 5 | Production-grade deployment | 10 | **Conditional hosted follow-up:** [operations](../deployment/README.md), public safe-error/cache checks, application logs, readiness, bounded sessions, and tested rate limits. Confirm deployment of the new limits and host log/settings inspection before finalizing this claim. |
| 6 | Custom environment/reward design | 7 | `src/poker_bot/env/`; [contract](../architecture/ENVIRONMENT.md) documents privacy, actor transitions, legal betting abstraction, pot odds, rewards, and Gymnasium learner adapter. PokerKit supplies rules/settlement. |
| 7 | Simulation-based evaluation | 7 | `src/poker_bot/evaluation/matches.py`, `configs/evaluation.json`, [80,000-hand protocol/results](../evaluation/README.md); fresh paired deals, four frozen checkpoints, two opponents. |
| 8 | Error analysis with visualization | 7 | [Failure analysis](../evaluation/README.md#failure-analysis), action/position figures, [saved cases](../evaluation/data/evaluation_cases.json); cheap draw folds and excessive commitment, with uncertainty and plausible explanations. |
| 9 | Derived feature engineering | 5 | `env/environment.py`, `agents/encoding.py`; pot odds, effective stacks, log SPR, actor-relative amounts, and full-history street summaries. [Feature rationale](../architecture/POLICY.md). No hidden opponent/deck information. |
| 10 | Modular reusable code | 3 | Environment, agents, training, evaluation, API modules share observation encoding, legal masking, checkpoint loading, and inference. |
| 11 | Baseline model | 3 | `agents/baselines.py`; random legal and documented heuristic agents; [baseline comparisons](../evaluation/AGENT_RESULTS.md). Baseline implementation is distinct from evaluation orchestration. |
| 12 | Tracked and visualized training curves | 3 | [Training curves](../training/figures/main_training.png), [update metrics](../training/data/main_training_metrics.csv), and `scripts/visualization/plot_training.py`. Claim curves, not convergence. |
| 13 | GPU-accelerated training | 3 | [Run provenance](../training/data/main_training_runs.json) identifies A6000/CUDA updates and changed weights; CPU workers collected rollouts. CUDA was not faster than CPU optimization for this compact model. |
| 14 | At least three evaluation metrics | 3 | [Definitions and counts](../evaluation/README.md#protocol-and-metrics): bb/100, per-hand return variance, showdown win rate. Uncertainty intervals support the main metric rather than replacing a metric. |
| 15 | Measured inference efficiency | 3 | [Selected-policy timing](../evaluation/data/selected_policy_timing.json) and [runtime explanation](../evaluation/README.md#runtime-and-reproduction): hardware, one thread, warm-up, batch sizes, repeated trials. Separate from strategic outcomes. |

Existing backups, only as substitutions: substantive AI-use account (3; [attribution](../../ATTRIBUTION.md)); measured ML design tradeoff (3; [CPU/CUDA comparison](../training/DUKE_RESULTS.md#throughput)); exceptionally large RL training (10; recorded completed-hand counts exceed 50,000, but validate the rubric’s episode interpretation and overlap before substituting). Further experiments are unnecessary for the planned buffer.

Do not claim GTO superiority, strategic convergence, three-config hyperparameter tuning from three random seeds, or independent architecture/actor-critic credit for the same PPO work. Post-hand probability inspection does not by itself establish a separate 7-point explainability analysis.

## Following Directions — cap 15

| Item | Points | Status / evidence |
|---|---:|---|
| Official self-assessment, ≤15 ML selections, evidence | 3 | **Pending author submission** using the supplied course template; use the table above. |
| Clear SETUP | 1 | [SETUP](../../SETUP.md); clean environment verification recorded in [finish-up checks](../deployment/data/finishup_validation.json). |
| Detailed attribution, including AI | 1 | [ATTRIBUTION](../../ATTRIBUTION.md) plus generated file comments. |
| Accurate requirements | 1 | `requirements.txt` installs API runtime; pinned package dependencies and clean `pip check`. |
| README What it Does | 1 | One-paragraph overview. |
| README Quick Start | 1 | Public URL and local installation/play. |
| README Video Links | 1 | **Pending direct links to both completed videos**. |
| README Evaluation | 1 | Quantitative held-out results and limitations. |
| Individual Contributions for groups | 1 | Not applicable to this solo project. |
| Demo, correct length/audience, no code | 2 | **Pending recording**, 3–5 minutes. |
| Technical walkthrough | 2 | **Pending recording**, 5–10 minutes. |
| Personal reflection | 3 | **Pending author completion** in the self-assessment. |

The six completed documentation candidates total 6 raw points; completing videos, links, self-assessment, and reflection brings the solo-project total to 17, capped at 15. File presence alone is not proof of correct content or a completed submission.

## Cohesion and Motivation — cap 15

| Criterion | Points | Evidence / remaining work |
|---|---:|---|
| Unified goal | 3 | README research question about effective PPO self-play poker. |
| Nontechnical motivation in demo | 3 | **Pending video**; explain hidden information, uncertainty, and learning. |
| Meaningful question connected to research | 3 | README links DeepStack for poker context and PPO for the method; scope and outcome limitations are explicit. |
| Synergy explained in walkthrough | 2 | **Pending video** covering environment → encoding → PPO/pool → selection → evaluation → app. |
| Problem → approach → solution → evaluation | 2 | README, architecture contracts, training and held-out reports. |
| Justified design choices | 2 | Legal action masking, learner-only updates, bounded opponent pool, CPU/CUDA timing, cross-opponent selection. |
| Metrics match objectives | 2 | bb/100 measures return; variance/intervals qualify uncertainty; showdown rate adds behavioral context. |
| No unrelated credited components | 2 | All recommended ML claims support training, assessing, or serving the poker agent. |
| Clean readable repository | 2 | Organized evidence, concise setup, ignored local outputs, verified links and tests. |

These are evidence candidates, not an awarded score. Final videos, personal reflection, official template completion, deployment of the finish-up branch, and submission remain distinct tasks. New overnight models or external benchmark runs need their own provenance and independent results before changing this assessment.
