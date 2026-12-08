# Documentation

Start with [the project overview](../README.md) and [setup](../SETUP.md).

| Topic | Read first | Supporting material |
|---|---|---|
| Architecture | [Environment](architecture/ENVIRONMENT.md), [policy](architecture/POLICY.md), [API](architecture/API.md) | [PPO](architecture/TRAINING.md), [self-play](architecture/SELF_PLAY.md) |
| Training | [Current recovery policy and comparison](training/RECOVERY.md) | [Original campaign](training/README.md), [Duke measurements](training/DUKE_RESULTS.md), [reproduction](training/RUNNING.md), [draw-feature continuation](training/DRAW_WARMSTART.md), `training/data/`, `training/figures/` |
| Evaluation | [Held-out results and failure analysis](evaluation/README.md) | [Initial baselines](evaluation/AGENT_RESULTS.md), [simulator timing](evaluation/ENVIRONMENT_PERFORMANCE.md), [reproduction](evaluation/RUNNING.md), [GTO Wizard benchmark](evaluation/GTO_WIZARD.md), `evaluation/data/`, `evaluation/figures/` |
| Deployment | [Operations and verification](deployment/README.md) | `deployment/data/` contains dated local and public checks |
| Presentation | [Demo slides](presentation/demo/), [technical slides](presentation/technical/) | 4K PNGs; regenerate with `python scripts/visualization/render_presentation.py` |
| Submission | [Rubric evidence and draft self-assessment](submission/SELF_ASSESSMENT.md) | [Checklist and recording outlines](submission/CHECKLIST.md) |

Raw measurements retain their original dates and provenance. Early smoke/pilot records describe their historical stage; final strategic results are in the evaluation report. Only tracked evidence is available to graders.
