# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import dataclass
from typing import Literal

from poker_bot.env import Action, ActionRecord, Observation, PokerEnv


@dataclass(frozen=True, slots=True)
class ActionOption:
    action_id: int
    label: str
    amount: int
    raise_to: int | None


@dataclass(frozen=True, slots=True)
class ActionProbability(ActionOption):
    probability: float


@dataclass(frozen=True, slots=True)
class BotDecisionView:
    history_index: int
    street: int
    chosen_action_id: int
    actions: tuple[ActionProbability, ...]


@dataclass(frozen=True, slots=True)
class OutcomeView:
    reason: Literal["fold", "showdown"]
    rewards_bb: tuple[float, float]


@dataclass(frozen=True, slots=True)
class SessionView:
    session_id: str
    revision: int
    hand_number: int
    human_seat: int
    player_to_act: int | None
    button: int
    street: int
    terminated: bool
    human_cards: tuple[int, int]
    bot_cards: tuple[int, ...] | None
    board_cards: tuple[int, ...]
    starting_stacks: tuple[int, int]
    stacks: tuple[int, int]
    bets: tuple[int, int]
    small_blind: int
    big_blind: int
    pot: int
    legal_actions: tuple[ActionOption, ...]
    history: tuple[ActionRecord, ...]
    outcome: OutcomeView | None
    completed_hands: int
    human_total_bb: float
    model_sha256: str
    bot_decisions: tuple[BotDecisionView, ...] | None


_LABELS = ("Fold", "Check", "Min raise", "1/4 pot", "1/2 pot", "3/4 pot", "Pot", "2x pot", "All-in")


def action_options(observation: Observation) -> tuple[ActionOption, ...]:
    options = []
    for action_id, legal in enumerate(observation.legal_action_mask):
        if not legal:
            continue
        target = observation.raise_to[action_id]
        amount = target - observation.bets[observation.player] if target is not None else 0
        label = _LABELS[action_id]
        if action_id == Action.CHECK_CALL:
            amount = observation.call_amount
            label = "Call" if amount else "Check"
        elif action_id == Action.MIN_RAISE and not any(observation.bets):
            label = "Min bet"
        options.append(ActionOption(action_id, label, amount, target))
    return tuple(options)


def human_view(
    env: PokerEnv, *, session_id: str, revision: int, hand_number: int,
    outcome: OutcomeView | None, completed_hands: int, human_total_bb: float,
    model_sha256: str, bot_decisions: tuple[BotDecisionView, ...] | None = None,
) -> SessionView:
    # step() returns the next actor's observation, which can contain the bot's cards.
    observation = env.observe(0)
    bot_cards = None
    if outcome is not None and outcome.reason == "showdown":
        bot_cards = env.hand_outcome().hole_cards[1]
    return SessionView(
        session_id=session_id, revision=revision, hand_number=hand_number,
        human_seat=0, player_to_act=observation.player_to_act,
        button=observation.button, street=observation.street,
        terminated=observation.terminated, human_cards=observation.hole_cards,
        bot_cards=bot_cards, board_cards=observation.board_cards,
        starting_stacks=observation.starting_stacks, stacks=observation.stacks,
        bets=observation.bets, small_blind=env.config.small_blind,
        big_blind=observation.big_blind, pot=observation.pot,
        legal_actions=action_options(observation), history=observation.history,
        outcome=outcome, completed_hands=completed_hands,
        human_total_bb=human_total_bb, model_sha256=model_sha256,
        bot_decisions=bot_decisions if observation.terminated else None,
    )
