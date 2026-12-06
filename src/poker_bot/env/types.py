# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import dataclass
from enum import IntEnum


class Action(IntEnum):
    FOLD = 0
    CHECK_CALL = 1
    MIN_RAISE = 2
    QUARTER_POT = 3
    HALF_POT = 4
    THREE_QUARTER_POT = 5
    POT = 6
    DOUBLE_POT = 7
    ALL_IN = 8


@dataclass(frozen=True, slots=True)
class GameConfig:
    small_blind: int = 1
    big_blind: int = 2
    starting_stacks: tuple[int, int] = (200, 200)

    def __post_init__(self) -> None:
        if not isinstance(self.starting_stacks, tuple) or len(self.starting_stacks) != 2:
            raise ValueError("starting_stacks must be a pair of positive integer chip amounts")
        amounts = (self.small_blind, self.big_blind, *self.starting_stacks)
        if any(type(amount) is not int or amount <= 0 for amount in amounts):
            raise ValueError("blinds and stacks must be positive integer chip amounts")
        if self.small_blind >= self.big_blind:
            raise ValueError("small_blind must be smaller than big_blind")


@dataclass(frozen=True, slots=True)
class ActionRecord:
    player: int
    street: int
    kind: str
    amount: int
    raise_to: int | None = None


@dataclass(frozen=True, slots=True)
class LegalActions:
    mask: tuple[bool, ...]
    raise_to: tuple[int | None, ...]
    call_amount: int
    min_raise_to: int | None
    max_raise_to: int | None
    pot: int


@dataclass(frozen=True, slots=True)
class Observation:
    player: int
    player_to_act: int | None
    button: int
    street: int
    hole_cards: tuple[int, int]
    board_cards: tuple[int, ...]
    starting_stacks: tuple[int, int]
    stacks: tuple[int, int]
    bets: tuple[int, int]
    big_blind: int
    pot: int
    contestable_pot: int
    call_amount: int
    min_raise_to: int | None
    max_raise_to: int | None
    legal_action_mask: tuple[bool, ...]
    raise_to: tuple[int | None, ...]
    history: tuple[ActionRecord, ...]
    effective_stack: int
    pot_odds: float
    stack_to_pot_ratio: float
    terminated: bool


@dataclass(frozen=True, slots=True)
class HandTransition:
    player_to_act: int | None
    terminated: bool
    rewards_bb: tuple[float, float]
    observation: Observation | None


@dataclass(frozen=True, slots=True)
class HandOutcome:
    reason: str
    last_action_street: int
    hole_cards: tuple[tuple[int, ...], tuple[int, ...]]
    board_cards: tuple[int, ...]
    history: tuple[ActionRecord, ...]
