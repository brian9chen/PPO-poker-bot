# Generated with OpenAI Codex; see ATTRIBUTION.md.
from collections import deque
from random import Random

from pokerkit import Automation, BlindOrStraddlePosting, Card, Deck, Mode, NoLimitTexasHoldem, State

from .actions import translate_actions
from .types import Action, ActionRecord, GameConfig, HandOutcome, HandTransition, LegalActions, Observation

_CARD_IDS = {card: index for index, card in enumerate(Deck.STANDARD)}


class PokerEnv:
    """One heads-up hand, advancing chance events between explicit player turns."""

    def __init__(self, config: GameConfig | None = None) -> None:
        self.config = config or GameConfig()
        self._rng = Random()
        self._state: State | None = None

    def reset(self, seed: int | None = None, button: int = 0) -> HandTransition:
        return self._reset(seed=seed, button=button)

    def _reset(
        self, seed: int | None = None, button: int = 0, *, deck: tuple[Card, ...] | None = None
    ) -> HandTransition:
        if type(button) is not int or button not in (0, 1):
            raise ValueError("button must be seat 0 or 1")
        if seed is not None:
            self._rng.seed(seed)
        cards = list(Deck.STANDARD) if deck is None else list(deck)
        if len(cards) != 52 or set(cards) != set(Deck.STANDARD):
            raise ValueError("fixed deck must contain each of the 52 standard cards once")
        if deck is None:
            self._rng.shuffle(cards)
        self._deck = deque(cards)
        self._button = button
        # PokerKit's heads-up indices are BB=0 and button/SB=1.
        self._engine_to_seat = (1 - button, button)
        self._seat_to_engine = (self._engine_to_seat.index(0), self._engine_to_seat.index(1))
        self._hole_cards: list[list[Card]] = [[], []]
        self._board: list[Card] = []
        self._street = 0
        self._history: list[ActionRecord] = []
        self._state = NoLimitTexasHoldem.create_state(
            (
                Automation.ANTE_POSTING,
                Automation.BET_COLLECTION,
                Automation.BLIND_OR_STRADDLE_POSTING,
                Automation.RUNOUT_COUNT_SELECTION,
                Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
                Automation.HAND_KILLING,
                Automation.CHIPS_PUSHING,
                Automation.CHIPS_PULLING,
            ),
            True, 0, (self.config.small_blind, self.config.big_blind), self.config.big_blind,
            tuple(self.config.starting_stacks[seat] for seat in self._engine_to_seat),
            2, mode=Mode.CASH_GAME,
        )
        for operation in self._state.operations:
            if isinstance(operation, BlindOrStraddlePosting):
                self._history.append(ActionRecord(
                    self._engine_to_seat[operation.player_index], 0, "blind", operation.amount
                ))
        self._advance_chance()
        return self._transition()

    def _require_state(self) -> State:
        if self._state is None:
            raise RuntimeError("reset must be called before using the hand")
        return self._state

    @property
    def player_to_act(self) -> int | None:
        actor = self._require_state().actor_index
        return None if actor is None else self._engine_to_seat[actor]

    @property
    def terminated(self) -> bool:
        return not self._require_state().status

    @property
    def stacks(self) -> tuple[int, int]:
        state = self._require_state()
        return tuple(state.stacks[index] for index in self._seat_to_engine)

    def _advance_chance(self) -> None:
        state = self._require_state()
        # Every burn/deal is explicit: engine-global shuffling never determines a card.
        while state.status and state.actor_index is None:
            if state.street_index is not None:
                self._street = state.street_index
            if state.can_burn_card():
                state.burn_card(self._deck.popleft())
            elif state.can_deal_hole():
                operation = state.deal_hole((self._deck.popleft(),))
                self._hole_cards[self._engine_to_seat[operation.player_index]].extend(operation.cards)
            elif state.can_deal_board():
                count = state.board_dealing_counts[0]
                cards = tuple(self._deck.popleft() for _ in range(count))
                state.deal_board(cards)
                self._board.extend(cards)
            else:
                raise RuntimeError("engine stopped without a player decision or supported chance event")
        if state.street_index is not None:
            self._street = state.street_index

    def legal_actions(self) -> LegalActions:
        return translate_actions(self._require_state())

    def hand_outcome(self) -> HandOutcome:
        """Terminal-only evaluator record; never pass private cards to an agent."""
        if not self.terminated:
            raise RuntimeError("hand outcome is available only after termination")
        return HandOutcome(
            reason="fold" if any(record.kind == "fold" for record in self._history) else "showdown",
            last_action_street=self._history[-1].street,
            hole_cards=tuple(tuple(_CARD_IDS[card] for card in cards) for cards in self._hole_cards),
            board_cards=tuple(_CARD_IDS[card] for card in self._board),
            history=tuple(self._history),
        )

    def observe(self, player_id: int) -> Observation:
        state = self._require_state()
        if type(player_id) is not int or player_id not in (0, 1):
            raise ValueError("player_id must be seat 0 or 1")
        stacks = self.stacks
        bets = tuple(state.bets[index] for index in self._seat_to_engine)
        pot = state.total_pot_amount
        own_bet, other_bet = bets[player_id], bets[1 - player_id]
        call = min(stacks[player_id], max(0, other_bet - own_bet))
        # An opponent's wager beyond our total remaining chips is refunded, not winnable.
        excess = max(0, other_bet - own_bet - stacks[player_id])
        contestable_pot = pot - excess
        effective = min(stacks[player_id], max(0, stacks[1 - player_id] + other_bet - own_bet))
        legal = self.legal_actions() if self.player_to_act == player_id else None
        return Observation(
            player=player_id, player_to_act=self.player_to_act, button=self._button,
            street=self._street,
            hole_cards=tuple(_CARD_IDS[card] for card in self._hole_cards[player_id]),
            board_cards=tuple(_CARD_IDS[card] for card in self._board),
            starting_stacks=self.config.starting_stacks, stacks=stacks, bets=bets,
            big_blind=self.config.big_blind, pot=pot, contestable_pot=contestable_pot,
            call_amount=call,
            min_raise_to=legal.min_raise_to if legal else None,
            max_raise_to=legal.max_raise_to if legal else None,
            legal_action_mask=legal.mask if legal else (False,) * len(Action),
            raise_to=legal.raise_to if legal else (None,) * len(Action),
            history=tuple(self._history), effective_stack=effective,
            pot_odds=call / (contestable_pot + call) if contestable_pot + call else 0.0,
            stack_to_pot_ratio=effective / contestable_pot if contestable_pot else 0.0,
            terminated=self.terminated,
        )

    def step(self, action_id: int) -> HandTransition:
        state = self._require_state()
        if self.terminated:
            raise RuntimeError("hand has terminated; call reset for another hand")
        if not isinstance(action_id, int) or isinstance(action_id, bool):
            raise ValueError("action_id must be an integer Action ID")
        try:
            action = Action(action_id)
        except ValueError:
            raise ValueError("unknown action_id") from None
        legal = self.legal_actions()
        if not legal.mask[action]:
            raise ValueError("action is unavailable")
        player = self.player_to_act
        if action == Action.FOLD:
            state.fold()
            record = ActionRecord(player, self._street, "fold", 0)
        elif action == Action.CHECK_CALL:
            operation = state.check_or_call()
            record = ActionRecord(player, self._street, "call" if operation.amount else "check", operation.amount)
        else:
            actor = state.actor_index
            previous_bet = state.bets[actor]
            kind = "raise" if max(state.bets) else "bet"
            operation = state.complete_bet_or_raise_to(legal.raise_to[action])
            record = ActionRecord(player, self._street, kind, operation.amount - previous_bet, operation.amount)
        self._history.append(record)
        self._advance_chance()
        return self._transition()

    def _transition(self) -> HandTransition:
        rewards = (0.0, 0.0)
        if self.terminated:
            rewards = tuple(
                (stack - initial) / self.config.big_blind
                for stack, initial in zip(self.stacks, self.config.starting_stacks)
            )
        observation = None if self.terminated else self.observe(self.player_to_act)
        return HandTransition(self.player_to_act, self.terminated, rewards, observation)
