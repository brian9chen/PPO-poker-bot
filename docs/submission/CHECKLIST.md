# Submission checklist and recording outlines

## Remaining author tasks

- [ ] Record a 3–5 minute demo for non-specialists, without showing code; add its direct link to README.
- [ ] Record a 5–10 minute technical walkthrough; add its direct link to README.
- [ ] Store/link videos according to the course submission instructions and verify grader access.
- [ ] Copy the chosen ≤15 ML claims from [the evidence draft](SELF_ASSESSMENT.md) into the official Canvas self-assessment template.
- [ ] Write the personal reflection in that template, describing actual learning, decisions, difficulties, and limitations.
- [ ] Verify the public release serves the recovery checkpoint and post-hand review; retain the review-required smoke check. Confirm host logs/resource settings before finalizing production credit.
- [ ] Verify public repository and video access, then submit the repository link and completed self-assessment on Gradescope.

The implementation evidence supports the ML cap without requiring another training experiment. Keep pending items explicit until they are actually completed.

## Demo outline — about 4 minutes

| Time | Show / explain |
|---|---|
| 0:00–0:40 | Poker involves hidden information and uncertain outcomes. Ask whether a compact network can learn useful strategy through self-play. |
| 0:40–2:30 | Open the public app, start a game, explain legal actions/play chips, complete hands, show outcomes and cumulative results. |
| 2:30–3:15 | Expand a completed bot action in Hand history; explain action probabilities are choices, not chances of winning. Refresh to show session recovery. |
| 3:15–4:00 | Show the README's old/new table: +124.76 bb/100 against heuristic and +1,082.24 against random on fresh testing. Explain these are toy opponents and individual hands remain uncertain. |

## Technical walkthrough outline — about 8 minutes

| Time | Code / evidence |
|---|---|
| 0:00–0:45 | Research question and pipeline; distinguish PokerKit’s rules from project-specific environment/training. |
| 0:45–2:00 | `agents/encoding.py`, `strength.py`, `network.py`: protected observations, 410 features, pot odds/SPR/hand categories, two separate 128×128 trunks, nine masked actions, 200 BB. |
| 2:00–3:45 | `training/rollouts.py`, `ppo.py`: learner-only trajectories, GAE, clipped ratios, 0.01 reward scale, separate gradient clipping, and fold/call/raise entropy. Explain stored old probabilities/masks. |
| 3:45–4:45 | Frozen checkpoint pool, opponent sampling, parallel CPU collection, CUDA optimization, resume verification. |
| 4:45–6:00 | Recovery report: old critic/actor gradient ratio ≈4,691; heuristic supervision → mixed-opponent PPO → short calibration; selected calibration update 10, not the last checkpoint. Show loss curves. |
| 6:00–7:00 | Frozen selection, 200,000 fresh evaluation hands, paired improvement intervals, variance/showdowns. Contrast old set-folding with current top-pair calling and weak-hand folding. |
| 7:00–8:00 | Real-model API, one-sample probability capture, protected terminal review, revisions/recovery, rate limits, deployment limits, AI attribution. |

Use actual results and explain mechanisms in the author's own words. The recovery
weights contain 1,982,956 PPO decisions after 100,000 supervised observations.
The older 91-million-decision campaign and GTO Wizard benchmark describe earlier
models. Do not call the current model near-GTO, claim convergence, or imply the
multi-change recovery isolated one cause.

## Recording references

- [Current results and diagnosis](../training/RECOVERY.md), [training curves](../training/figures/recovery_training.png), and [model metadata](../../models/recovery_policy.json).
- [Environment](../architecture/ENVIRONMENT.md), [policy](../architecture/POLICY.md), [PPO](../architecture/TRAINING.md), and [API](../architecture/API.md).
- [Attribution](../../ATTRIBUTION.md): distinguish PokerKit's rules and Codex assistance from the project-specific implementation.
