# Generated with OpenAI Codex; see ATTRIBUTION.md.
from pokerkit import State

from .types import Action, LegalActions


def preset_candidates(own_bet: int, call: int, pot: int, minimum: int, maximum: int) -> dict[Action, int]:
    candidates = {Action.ALL_IN: maximum, Action.MIN_RAISE: minimum}
    # Integer ceiling and insertion order preserve the trained action abstraction.
    for action, quarters in (
        (Action.QUARTER_POT, 1), (Action.HALF_POT, 2),
        (Action.THREE_QUARTER_POT, 3), (Action.POT, 4), (Action.DOUBLE_POT, 8),
    ):
        target = own_bet + call + (quarters * (pot + call) + 3) // 4
        candidates[action] = min(maximum, max(minimum, target))
    return candidates


def translate_actions(state: State) -> LegalActions:
    """Compute targets once for both the policy mask and action execution."""
    mask = [False] * len(Action)
    targets: list[int | None] = [None] * len(Action)
    pot = state.total_pot_amount
    actor = state.actor_index
    if not state.status or actor is None:
        return LegalActions(tuple(mask), tuple(targets), 0, None, None, pot)
    call = state.checking_or_calling_amount or 0
    mask[Action.FOLD] = call > 0 and state.can_fold()
    mask[Action.CHECK_CALL] = state.can_check_or_call()
    minimum = state.min_completion_betting_or_raising_to_amount
    maximum = state.max_completion_betting_or_raising_to_amount
    if minimum is not None and maximum is not None:
        candidates = preset_candidates(state.bets[actor], call, pot, minimum, maximum)
        seen = set()
        # Insertion order gives all-in, then minimum raise, then ascending ID priority.
        for action, target in candidates.items():
            if target not in seen and state.can_complete_bet_or_raise_to(target):
                mask[action] = True
                targets[action] = target
                seen.add(target)
    return LegalActions(tuple(mask), tuple(targets), call, minimum, maximum, pot)
