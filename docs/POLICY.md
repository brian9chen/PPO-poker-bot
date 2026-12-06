# Agents and policy inputs

Agents expose `act(observation) -> action_id` and receive only the protected
`Observation` of the player to act. Terminal/nonacting observations are rejected.
Built-in agents also expose JSON-compatible `metadata` for match records.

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
a new `ENCODER_SCHEMA_VERSION`.
