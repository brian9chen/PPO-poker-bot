# Results and documentation

Start with the [project overview](../README.md), [setup](../SETUP.md), and [videos](../videos/README.md). The [recovery report](training/RECOVERY.md) describes the submitted model and its independent 200,000-hand comparison.

## Reports and reproduction

| Topic | Reference |
|---|---|
| Current model | [Recovery training, diagnosis, and final results](training/RECOVERY.md) |
| Earlier experiments | [Original training](training/README.md), [draw-feature continuation](training/DRAW_WARMSTART.md) |
| Evaluation | [Original held-out tests and failure cases](evaluation/README.md), [partial GTO Wizard benchmark](evaluation/GTO_WIZARD.md) |
| Performance | [CPU/CUDA training comparison](training/DUKE_RESULTS.md), [initial baselines and runtime](evaluation/BENCHMARKS.md) |
| Architecture | [Environment](architecture/ENVIRONMENT.md), [features and policy](architecture/POLICY.md), [PPO](architecture/TRAINING.md), [self-play](architecture/SELF_PLAY.md), [API](architecture/API.md) |
| Reproduction | [Training](training/RUNNING.md), [evaluation](evaluation/RUNNING.md), [deployment operations](deployment/README.md) |

Each report links its recorded settings and measurements in the adjacent `data/` folder. Historical results identify the model they measured.

## Figures

| Figure | What it shows |
|---|---|
| [Current model comparison](training/figures/recovery_evaluation.png) | Original/recovery held-out returns and paired improvement intervals |
| [Recovery training](training/figures/recovery_training.png) | Losses, exploration, throughput, and validation across training phases |
| [Current model's three metrics](presentation/demo/selected_model_metrics.png) | Profit, return variance, and showdown win rate |
| [Original training](training/figures/main_training.png) | Three-seed losses, entropy, and validation |
| [Original evaluation](evaluation/figures/evaluation_results.png) | Four historical checkpoints against two opponents |
| [Original action analysis](evaluation/figures/evaluation_actions.png) | Action frequencies by opponent and street |
| [CPU/GPU pilot](training/figures/duke_pilot.png) | Initial training diagnostics |
| [Project motivation](presentation/demo/project_motivation.png) · [self-play cycle](presentation/demo/ppo_self_play.png) | Demo explanations |
| [Original architecture](presentation/technical/original_model_architecture.png) · [architecture comparison](presentation/technical/model_architecture_comparison.png) | Shared versus separate actor/critic networks |

Regenerate presentation figures with `python scripts/visualization/render_presentation.py`. Training/evaluation reproduction commands are linked above.
