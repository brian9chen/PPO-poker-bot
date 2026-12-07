# Environment contract

`poker_bot.env.PokerEnv` implements one heads-up no-limit Texas Hold'em hand.
PokerKit 0.7.8 supplies betting rules, hand evaluation, and settlement. There is
no rake, ante, or multi-board runout. `GameConfig` defaults to blinds 1/2 and
stacks `(200, 200)` chips (100 BB); `(400, 400)` gives 200 BB. Amounts must be
positive integers, with small blind below big blind; unequal stacks are supported.

## Turns and returns

```python
from poker_bot.env import Action, PokerEnv

env = PokerEnv()
turn = env.reset(seed=42, button=0)
while not turn.terminated:
    observation = turn.observation  # View of turn.player_to_act.
    turn = env.step(Action.CHECK_CALL)
print(turn.rewards_bb)  # Seat 0, seat 1; net returns including blinds.
```

- `reset(seed=None, button=0)` and `step(action_id)` return immutable
  `HandTransition(player_to_act, terminated, rewards_bb, observation)` records.
- Seats 0/1 stay fixed. The button posts the small blind and acts first preflop;
  the other seat acts first postflop. Choose the button explicitly each hand.
- Chance events and settlement advance automatically. Opponent actions do not.
- Rewards are `(0, 0)` until termination, then each seat receives
  `(final_stack - starting_stack) / big_blind`. Returns sum to zero.
  A terminal action by the opponent still delivers the learner's return in its seat.
- Terminal transitions have `player_to_act=None` and `observation=None`.
  Blind all-ins can terminate during reset. No built-in time limit/truncation exists.
- `observe(seat)` is available on either turn and after termination;
  `env.stacks` is always a seat-ordered pair. Step before reset or after termination
  raises `RuntimeError`; invalid actions raise `ValueError` without changing the hand.
- Repeating a seed and actions reproduces the hand with this engine/Python setup.
  Unseeded resets continue the instance's private RNG stream. Each worker should
  use a distinct seed. Engine-global shuffle order does not determine dealt cards.

## Actions

`ACTION_SCHEMA_VERSION = 1`. Mask and target tuples always have nine entries.

| ID | Enum | Meaning |
|---|---|---|
| 0 | `FOLD` | Fold only when facing a wager |
| 1 | `CHECK_CALL` | Check or call, including short all-in calls |
| 2 | `MIN_RAISE` | Minimum legal bet/raise |
| 3 | `QUARTER_POT` | ¼-pot bet/raise |
| 4 | `HALF_POT` | ½-pot bet/raise |
| 5 | `THREE_QUARTER_POT` | ¾-pot bet/raise |
| 6 | `POT` | Pot-sized bet/raise |
| 7 | `DOUBLE_POT` | Double-pot bet/raise |
| 8 | `ALL_IN` | Raise to the actor's total remaining street capacity |

For fraction `f`, target = `own_street_bet + call + ceil(f * (pot + call))`.
Pot includes outstanding bets. Targets are street totals, not additional chips.
Clamp to PokerKit's legal minimum/maximum, then check engine legality. Duplicate
targets retain all-in first, minimum raise next, then the lowest remaining ID.
Fold/check/call have no raise target. Unavailable targets are `None` and masks
are false. `env.legal_actions()` exposes the same translation used by step.

## Observation schema

`OBSERVATION_SCHEMA_VERSION = 1`. `Observation` and its history are immutable
Python records; neural tensor encoding belongs to the agents increment.

| Fields | Convention |
|---|---|
| `player`, `player_to_act`, `button` | External seat IDs; next actor is `None` at termination |
| `street`, `terminated` | 0=preflop, 1=flop, 2=turn, 3=river; last reached street retained at termination |
| `hole_cards`, `board_cards` | Own two cards and only the revealed board; IDs `4*rank+suit`, ranks `23456789TJQKA`, suits `cdhs` |
| `starting_stacks`, `stacks`, `bets` | Seat-ordered chip pairs; bets are current street totals |
| `big_blind`, `pot`, `contestable_pot`, `call_amount` | Integer chips; contestable pot excludes the opponent's uncallable excess |
| `min_raise_to`, `max_raise_to`, `raise_to`, `legal_action_mask` | Current actor's legal bounds/targets/mask; nonacting and terminal views have no legal actions |
| `history` | Public records: player, street, kind, chips moved, optional raise-to total; includes blinds |
| `effective_stack` | `min(own_stack, max(0, other_stack + other_bet - own_bet))` |
| `pot_odds`, `stack_to_pot_ratio` | `call / (contestable_pot + call)` and `effective_stack / contestable_pot`; zero when denominator is zero |

Opponent hole cards remain excluded even at showdown. Burns, future cards,
seeds, RNG state, and engine objects never enter observations. Backend code must
select the requesting human's seat; `step` returns the next actor's view and must
not be forwarded blindly to a human client. The [API](API.md) implements preset
human actions and showdown-only card reveal; arbitrary human bet sizes are not supported.
The Gymnasium learner adapter is described
in [TRAINING.md](TRAINING.md); it preserves this engine contract.
