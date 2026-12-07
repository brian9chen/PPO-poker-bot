# Submission checklist and recording outlines

## Remaining author tasks

- [ ] Record a 3–5 minute demo for non-specialists, without showing code; add its direct link to README.
- [ ] Record a 5–10 minute technical walkthrough; add its direct link to README.
- [ ] Store/link videos according to the course submission instructions and verify grader access.
- [ ] Copy the chosen ≤15 ML claims from [the evidence draft](SELF_ASSESSMENT.md) into the official Canvas self-assessment template.
- [ ] Write the personal reflection in that template, describing actual learning, decisions, difficulties, and limitations.
- [ ] Deploy the finish-up backend, then frontend; run the review-required smoke check. Confirm host readiness/logs/resource settings before finalizing production credit.
- [ ] Verify public repository and video access, then submit the repository link and completed self-assessment on Gradescope.

The implementation evidence supports the ML cap without requiring another training experiment. Keep pending items explicit until they are actually completed.

## Demo outline — about 4 minutes

| Time | Show / explain |
|---|---|
| 0:00–0:40 | Poker involves hidden information and uncertain outcomes. Ask whether a compact network can learn useful strategy through self-play. |
| 0:40–2:30 | Open the public app, start a game, explain legal actions/play chips, complete hands, show outcomes and cumulative results. |
| 2:30–3:15 | After deploying the feature, expand a bot history row and show the sampled action among its probabilities; refresh to show recovery. |
| 3:15–4:00 | Show the evaluation table: positive against random, uncertain against heuristic. Explain a concrete failure and the limits of the result. |

## Technical walkthrough outline — about 8 minutes

| Time | Code / evidence |
|---|---|
| 0:00–0:45 | Research question and pipeline; distinguish PokerKit’s rules from project-specific environment/training. |
| 0:45–2:00 | Protected observations, derived features, nine actions, legal masking, 200 BB setup. |
| 2:00–3:45 | Rollout data, learner-only trajectories, GAE, PPO clipped ratios, value loss, entropy, gradient clipping; explain why old probabilities/masks are retained. |
| 3:45–4:45 | Frozen checkpoint pool, opponent sampling, parallel CPU collection, CUDA optimization, resume verification. |
| 4:45–6:00 | Curves, entropy collapse, heuristic specialization, balanced checkpoint selection; separate validation from held-out testing. |
| 6:00–7:00 | Paired-seat evaluation, bb/100 uncertainty, variance/showdowns, cheap-draw fold failure. |
| 7:00–8:00 | Real-model API, one-sample probability capture, protected terminal review, revisions/recovery, rate limits, deployment limits, AI attribution. |

Use actual results and explain mechanisms in the author’s own words. Do not present pending overnight results, a stronger new model, or benchmark success before evidence exists.

## Parallel overnight work

Use separate worktrees and branches for draw-feature/warm-start training and the external benchmark. Keep their outputs under separate ignored run directories. Do not replace `models/trained_policy.pt`, its metadata, Docker hash, or the frozen evaluation protocol from an experiment branch without an explicit promotion step. Merge the documentation reorganization before reconciling those branches’ report links. Do not share or modify a running job’s environment/output directory.
