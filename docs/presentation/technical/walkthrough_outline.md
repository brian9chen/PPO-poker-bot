# Technical walkthrough — about 7 minutes

Use these as speaking prompts. Four **CODE STOPS** are marked; the rest uses
slides and saved results. Open the linked files before recording.

## 0:00–0:25 — Orient the viewer

**Show:** The repository tree, expanded just enough to see these folders:

```text
src/poker_bot/
  env/          Poker environment and legal actions
  agents/       Features, neural network, and baselines
  training/     PPO, self-play, and resumable checkpoints
  evaluation/   Matches and metrics
  api/          Model serving and game sessions
src/web/        Browser interface
scripts/
  training/     Training, recovery, and checkpoint selection
  evaluation/   Matches, reports, and behavior probes
  benchmarks/   Environment, policy, and runtime measurements
  slurm/        Cluster submission and job launchers
  visualization/ Training curves and presentation slides
  deployment/   Build scripts and hosted smoke checks
models/         Exported policies
docs/           Recorded experiments and results
```

**Explain:** “I trained a heads-up poker agent with PPO self-play, then used
evaluation and behavioral probes to diagnose and improve it. Here is that
pipeline and what changed between my two models.”

## 0:25–1:20 — Environment and first architecture

**Show:** [Original architecture slide](original_model_architecture.png).

- PokerKit handles rules and settlement. My environment supplies observations,
  nine action presets, legal masks, and net big-blind rewards.
- Inputs contain only the player’s cards, revealed board, and public game state.

**Architecture narration — about 30 seconds:**

“The 388 input features feed two fully connected hidden layers, each with 128
units and Tanh activation. A compact network keeps repeated poker decisions
cheap, and Tanh gives smooth, bounded hidden activations. Originally, the actor
and critic share these features. The policy head is one linear layer producing
nine action scores, which become legal-action probabilities. The value head is
one linear layer producing an expected net return in big blinds.”

**Exact architecture — reference while explaining the slide:**

| Component | Layers and dimensions | Output |
|---|---|---|
| Shared hidden layer 1 | `Linear(388, 128)` → `Tanh` | 128 learned features |
| Shared hidden layer 2 | `Linear(128, 128)` → `Tanh` | 128 learned features shared by both heads |
| Policy head | `Linear(128, 9)` | Nine logits → legal mask → softmax probabilities → sampled action |
| Value head | `Linear(128, 1)` | One unrestricted scalar: expected net return in BB |

There are **two hidden layers and one output layer along either branch**;
four learned linear layers total because the two output heads are separate.
For a batch of `B` decisions, shapes are `[B, 388] → [B, 128] → [B, 128]`,
then `[B, 9]` policy logits and `[B, 1]` values. The implementation squeezes the
values to `[B]`. Total parameters, including biases: **67,594**.

**Short design-choice answers — use selectively:**

- **Why 388 inputs?** This comes from the encoder’s feature layout. It is not
  a hidden-layer width chosen by tuning.
- **Why two layers of 128?** A compact starting compromise: nonlinear feature
  interactions without making simulation-time CPU inference expensive. Two
  layers can combine cards, bets, and history into richer representations.
  The width of 128 is a chosen hyperparameter, not a poker-specific formula.
- **Why share the trunk initially?** Action choice and return prediction both
  need a representation of the same state. Sharing reuses features and reduces
  parameter count; the later diagnosis exposed a downside of that sharing.
- **Why Tanh?** It introduces nonlinearity, smoothly maps hidden activations
  between −1 and +1, and allows both positive and negative outputs centered
  around zero. Bounded hidden activations are a reasonable starting choice for
  this small network; they do not guarantee stable training.
- **Why simple heads?** The trunk learns the representation; each head only
  maps it to its task. Neither head has additional hidden layers or Tanh.
  The policy needs nine scores: fold, check/call, and seven raise presets.
  The value output stays linear because net returns can be positive or negative
  and should not be restricted to Tanh’s −1 to +1 range.

The repository does not document a width/depth or activation comparison. Present
these as practical design rationales, without claiming 128 units or Tanh were
experimentally optimal. The implementation is in
[network.py → `ModelConfig` and `ActorCritic`](../../../src/poker_bot/agents/network.py#L10).

**CODE STOP 1 — about 10 seconds:**
[environment.py → `PokerEnv.observe`](../../../src/poker_bot/env/environment.py#L137).
Highlight `hole_cards`, `board_cards`, and `legal_action_mask`. Hole cards are
indexed by the observing player. Then return to the diagram.

## 1:20–2:15 — Train the first model and select a checkpoint

**Show:** [PPO self-play slide](../demo/ppo_self_play.png), then
[original training curves](../../training/figures/main_training.png).
The original used heuristic and frozen-policy opponents; the slide’s bottom
sequence describes recovery training.

- Collect batches of learner decisions. PPO favors actions that did better than
  expected; its clipped objective discourages overly large policy changes.
- Run three seeds through Slurm on Duke: parallel CPU workers collect games;
  CUDA performs network updates. CPU collection supplies the main scaling benefit.
- Save resumable checkpoints, including optimizer and RNG state, plus small
  policy exports for evaluation and deployment.
- Select by the best worst-opponent validation score across heuristic and random,
  avoiding specialists. Choose seed 1/update 250; later checkpoints regress, so
  the last checkpoint is not the best.

**CODE STOP 2 — about 15 seconds:**
[ppo.py → `ppo_loss`](../../../src/poker_bot/training/ppo.py#L24).
Highlight `ratio.clamp(...)` and the value loss: “This objective updates the
policy, trains the return estimate, and encourages exploration.” Skip the derivation.

## 2:15–2:50 — Evaluate independently

**Show:** [Final old/new results table](../../training/RECOVERY.md#final-results).
Explain the evaluation setup here; discuss the improvement numbers near the end.

- Freeze weights, then test on fresh deals unused for training or selection.
- Swap seats and replay each deal. The final comparison uses 50,000 hands per
  model/opponent: 200,000 total.
- **bb/100** measures profitability; **return variance** measures volatility;
  **showdown win rate** measures wins when cards are revealed, excluding folds
  and giving ties half credit.
- Profit estimates include 95% confidence intervals because poker is noisy.

## 2:50–3:30 — What was wrong with the first model?

**Show:** The [recovery report’s diagnosis](../../training/RECOVERY.md#why-another-run).

- Playing exposed excessive folding and almost no calling. Hold the board, bet,
  and history fixed; change only the model’s cards.
- On a queen-high board facing a half-pot bet, it folded **98.10% with three
  queens** and **97.71% with five-high**. It barely distinguished very different hands.
- On a diagnostic batch, critic gradients into the shared trunk were roughly
  **4,691 times** the actor’s. Large chip returns also made value learning poorly scaled.
- “This motivated changes to the representation and learning signals. More
  training alone had not fixed the behavior.”

## 3:30–5:25 — Train the recovery model: three main changes

**Show:** [Original vs. recovery architecture](model_architecture_comparison.png).

“I restarted from fresh weights, learned basic behavior from heuristic examples,
then used mixed-opponent PPO self-play and short heuristic calibration. I’ll
focus on three design changes.”

### 1. One shared trunk → separate actor and critic trunks

- **Prompt:** Large critic gradients shared the actor’s representation and clipping budget.
- **Change:** Separate two-layer networks and gradient clipping budgets.
- **Expected benefit:** Critic updates cannot directly change the actor’s hidden
  features or consume its clipping budget.

**CODE STOP 3 — about 15 seconds:**
[network.py → `ActorCritic.forward`](../../../src/poker_bot/agents/network.py#L88).
Highlight `self.trunk(features)` and `self.value_trunk(features)`:
“Recovery gives each head its own hidden features.”

### 2. Scale learning rewards by 0.01

- **Prompt:** Outcomes as large as ±200 BB make squared-error value learning poorly scaled.
- **Change:** Scale rewards by 0.01 during learning: **−200 BB → −2**.
- **Expected benefit:** Smaller targets reduce the critic’s loss and gradient
  scale. Reported profits remain in big blinds.

Stay on the comparison slide; the simple **−200 → −2** example is enough.

### 3. Add explicit visible-card strength features

- **Prompt:** The probe showed little response to strong versus weak cards.
- **Change:** Add 20 features such as hand category, top pair, and overpair.
  With two draw features, inputs grow from 388 to 410.
- **Expected benefit:** Expose useful card relationships directly instead of
  requiring the network to discover them all from card IDs.

**CODE STOP 4 — about 10 seconds:**
[encoding.py → strength-feature append](../../../src/poker_bot/agents/encoding.py#L129).
Highlight `strength_features(...)`: only the player’s cards and visible board
enter this calculation. These features are not win-probability estimates.

“I selected calibration update 10 on validation before inspecting final-test results.”

## 5:25–6:10 — Did the recovery help?

**Show:** [Old/new profit comparison](../../training/figures/recovery_evaluation.png),
then briefly the [three-metric chart](../demo/selected_model_metrics.png).

- Profit improved **−1.53 → +124.76 bb/100** against heuristic and
  **+144.51 → +1,082.24** against random. Both paired improvement intervals are positive.
- The fixed-board probe now raises almost always with three queens, calls
  about **79% with top pair**, and folds about **99% with five-high**.
- “Recovery responds to card strength and earns more against both baselines,
  with higher variance. The changes were combined, so I cannot isolate their
  individual effects or claim general poker mastery.”

## 6:10–7:00 — Deployment and productionization

**Show:** The app, then the repository tree highlighting `src/web/`,
`src/poker_bot/api/`, and `Dockerfile`. No additional code walkthrough is needed.

- Vercel serves the frontend and proxies API requests to Railway’s CPU-only
  FastAPI container. The frozen model loads once.
- Serving reuses the evaluation environment, encoder, and legal-action handling.
  Startup verifies the configured model hash; readiness reports model identity.
- Pick two reliability examples: **session revisions and state recovery** prevent
  stale actions and restore the current game after refresh; **rate limits, session
  capacity, and idle expiration** bound resource use.
- Add safe errors, request/inference timing logs, tests, and smoke checks.
  Sessions live in memory: one worker; a restart ends games.

Close with: “The result is a reproducible path from simulated experience to a
measured policy that people can actually play against.”
