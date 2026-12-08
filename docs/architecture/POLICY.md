# Agents and policy inputs

Agents expose `act(observation) -> action_id` and receive only the protected
`Observation` of the player to act. Terminal/nonacting observations are rejected.
Built-in agents also expose JSON-compatible `metadata` for match records.

The current served policy uses schema 3: the 388-input base below, two draw inputs,
and 20 visible-card strength inputs, totaling **410**. Actor and critic each have
their own two 128-unit Tanh layers (139,530 parameters total). Critic values use
100-BB units; action probabilities remain the same nine masked IDs. See the
[recovery report](../training/RECOVERY.md) for feature formulas and training.

## Baselines

`RandomAgent(seed=0)` samples uniformly among legal IDs using its own RNG.
`HeuristicAgent()` uses deterministic rules, version 1:

| Tier | Preflop | Postflop |
|---|---|---|
| Strong | TT+ or AQ/AK | Two pair or better |
| Playable | Other pairs, any ace, two cards T+, suited connectors with high card ≥7; suited kings on the button | One pair |
| Weak | Everything else | High card |

Strong hands prefer pot-sized raises, minimum raises, then the smallest other
legal raise; otherwise they check/call. Playable hands open an unraised pot from
the button with the minimum raise, otherwise check/call when free or pot odds
are at most 25%, and fold larger wagers. Weak hands check free or fold.
Masks determine available fallbacks, including duplicate sizes and all-in calls.
Postflop classification uses PokerKit with only the player's cards and revealed
board. There are no opponent-card guesses or simulated runouts.

This is an intentionally simple opponent: it does not evaluate relative hand
strength, draw equity, bluffing, or whether a made hand is shared by the board.
Its results are not a measure of optimal poker play.

## Encoder schema 1

`ObservationEncoder.encode_batch(observations)` returns fresh float32 NumPy
features and a separate boolean `[batch, 9]` action mask. The default shape is
`[batch, 388]`; `input_dim = 148 + 15 * history_length`. The ordered
`feature_names` and `metadata` define checkpoint compatibility.

| Block | Size | Convention |
|---|---:|---|
| Hole and board cards | 104 | Separate 52-entry multi-hot vectors; board order is not retained |
| Street and position | 5 | Four street indicators and whether the actor is on the button |
| Chip state | 12 | Own/other initial stacks, remaining stacks, street bets; pot, contestable pot, call, min/max raise-to, effective stack |
| Derived features | 2 | Pot odds and `log1p(stack_to_pot_ratio)` |
| Legal actions | 9 | Same mask also returned separately |
| Recent history | 240 | Last 16 events, left-padded; 15 entries per event |
| Full-history summaries | 16 | For each street: own/other invested chips and own/other aggression count |

Each event has four street indicators, two relative-player indicators, six kind
indicators (`blind`, `fold`, `check`, `call`, `bet`, `raise`), amount, raise-to,
and a valid flag. Missing raise-to is zero. All chip amounts, including history,
are divided by `200 * big_blind`; aggression counts are divided by 10. Features
are not clipped, so deeper stacks remain distinguishable. Older exact action
sequences are discarded, but all events contribute to per-street summaries.

`EncoderConfig(history_length=16, chip_scale_bb=200.0)` controls these settings.
The encoder rejects empty batches, invalid decision views, and nonfinite output.
It never reads an engine or deck. Changes to layout or feature meaning require
a distinct encoder schema version.

## Optional encoder schema 2

`EncoderConfig(draw_features=True)` appends a flush-draw flag and normalized
straight-draw outs, giving 390 inputs at the default history length. Schema 1
remains the default and loads legacy checkpoints unchanged. The
[draw-feature continuation](../training/DRAW_WARMSTART.md) defines the features
and zero-column warm start; checkpoint metadata selects the matching schema.

## Neural policy and legacy defaults

`ActorCritic(ModelConfig())` has a shared two-layer 128-unit Tanh trunk, nine
policy logits, and one scalar value in net BB from the acting player's perspective.
Weights use orthogonal initialization (trunk gain √2, policy 0.01, value 1);
biases are zero. There is no dropout, batch normalization, or recurrent state.
`ActorCritic.seeded(seed, config)` isolates initialization from global CPU RNG state.

- `forward(features)` takes float32 `[batch, input_dim]` and returns raw logits
  `[batch, 9]` and values `[batch]`.
- `masked_distribution(logits, masks)` is shared by inference and differentiable
  action evaluation. Illegal logits become `-inf`, with exactly zero probability;
  every row must contain a legal action and raw logits must be finite.
- `evaluate_actions(features, masks, actions)` returns differentiable selected
  log probabilities, entropy, and values. Actions must be legal int64 `[batch]`.
  PPO retains the original encoded features and mask for reevaluation.
- `PolicyAgent.untrained(model_seed=0, seed=0, deterministic=False, device="cpu")`
  creates an initialized, untrained model. `PolicyAgent(model, encoder, ...)`
  wraps an existing model without copying it.
- `infer_batch(observations)` returns fresh NumPy arrays for probabilities,
  selected actions/log probabilities, entropy, and values. `act` uses that same
  path with batch size one. Inference disables gradients only within its context;
  the underlying model remains differentiable for the trainer.
- `infer_encoded(EncodedBatch)` accepts existing float32 features and boolean
  masks; `infer_batch` delegates to it. Gymnasium rollouts reuse this path without
  encoding each observation twice.
- Stochastic actions use a private CPU Torch generator; deterministic inference
  chooses the lowest legal ID on probability ties. Scalar/batch probabilities and
  values agree within float32 tolerance. Sampling replay requires the same seed
  and batching pattern, not equality of scalar and batch samples.

CPU is the default; explicit device selection moves model and batch tensors.
The library does not change global Torch thread counts. CLI entry points can set
them for small-model workloads. PPO updates are described in [TRAINING.md](TRAINING.md).

## Checkpoint format 1

```python
from poker_bot.agents import PolicyAgent, load_policy, save_policy

agent = PolicyAgent.untrained(model_seed=0, seed=42)
save_policy(agent, "runs/initial_policy.pt")
restored = load_policy("runs/initial_policy.pt", device="cpu", seed=42)
```

Checkpoints contain CPU float32 weights, model configuration, encoder layout and
settings, observation/action/encoder schema versions, initialization seed, and
library versions. Saving replaces the destination atomically; invalid/nonfinite
weights are rejected. Loading uses `weights_only=True`, validates exact layout
and schema compatibility, loads weights strictly on CPU, then selects the device.
Library versions are recorded rather than required to match exactly.

Loaded agent metadata includes the source path and SHA-256 of the loaded file.
Sampling seeds and deterministic mode are supplied by the caller. This is an
inference checkpoint, not a training-resume checkpoint: it has no optimizer,
rollouts, environment, or advanced sampling-RNG state. The separate training
checkpoint embeds this payload and adds resume state. Saving/loading alone does not train a model.

## Diagnostic matches

`run_match(agent_a, agent_b, hands=1000, seed=0, config=GameConfig())` plays a
positive even number of hands. For pair `i`, both hands use deal seed `seed+i`
and button seat 0; A/B swap seats for the second hand. Stacks reset each hand.
Thus each agent receives each position/card allocation once per pair. Agent RNG
streams continue between hands; create fresh seeded agents to replay a match.

The report includes game/agent settings, schema/library versions, per-hand deal
seeds, seat assignments, decision counts, and agent-relative returns. Summaries
give total BB, `100 * total_BB / hands`, and position breakdowns. Checkpoint-backed
agents retain their source identifier. Only acting-player observations reach an
agent; hand outcomes come from terminal seat-ordered rewards, including when the
opponent takes the last action or a hand terminates during reset.

`scripts/evaluation/evaluate.py` builds fresh agents with sampling seeds `seed+1` and
`seed+2`. Defaults are heuristic versus random, 1,000 hands, 100 BB, and seed 0.
Use `--agent-a neural`/`--agent-b neural`; a matching `--checkpoint-a`/`-b` loads
weights, while omission uses untrained initialization (`--model-seed`, default 0).
`--deterministic` selects argmax for neural agents. `--threads` defaults to 1 and
`--device` to CPU. JSON goes to stdout and optionally `--output`.

These matches are training diagnostics, not PPO rollout collection or the final
evaluation protocol. Formal uncertainty must account for paired deals. The match
runner never trains; the Gymnasium adapter supplies learner-facing PPO transitions.
