# Generated with OpenAI Codex; see ATTRIBUTION.md.
from random import Random

from pokerkit import Deck, StandardHighHand
from pokerkit.lookups import Label

from poker_bot.env import Action, Observation

from .base import validate_decision


class RandomAgent:
    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self._rng = Random(seed)

    @property
    def metadata(self) -> dict:
        return {"type": "random", "seed": self.seed}

    def act(self, observation: Observation) -> int:
        validate_decision(observation)
        return self._rng.choice([
            index for index, legal in enumerate(observation.legal_action_mask) if legal
        ])


class HeuristicAgent:
    """A deterministic visible-card baseline, not an equity or optimal-play estimate."""

    @property
    def metadata(self) -> dict:
        return {"type": "heuristic", "rules_version": 1, "maximum_call_pot_odds": 0.25}

    @staticmethod
    def strength(observation: Observation) -> int:
        """Return 2=strong, 1=playable, 0=weak using only visible cards."""
        if observation.street == 0:
            first, second = observation.hole_cards
            ranks = sorted((first // 4 + 2, second // 4 + 2))
            low, high = ranks
            pair, suited = low == high, first % 4 == second % 4
            if (pair and high >= 10) or (high == 14 and low >= 12):
                return 2
            playable = (
                pair or high == 14 or low >= 10
                or (suited and high - low == 1 and high >= 7)
                or (suited and high == 13 and observation.player == observation.button)
            )
            return int(playable)
        hand = StandardHighHand.from_game(
            (Deck.STANDARD[card] for card in observation.hole_cards),
            (Deck.STANDARD[card] for card in observation.board_cards),
        )
        if hand.entry.label == Label.HIGH_CARD:
            return 0
        return 1 if hand.entry.label == Label.ONE_PAIR else 2

    def act(self, observation: Observation) -> int:
        validate_decision(observation)
        mask = observation.legal_action_mask
        strength = self.strength(observation)
        opening = (
            observation.street == 0 and observation.player == observation.button
            and not any(record.kind in ("bet", "raise") for record in observation.history)
        )
        raises = [index for index in range(2, len(Action)) if mask[index]]
        if strength == 2 or (strength == 1 and opening):
            preferred = (Action.POT, Action.MIN_RAISE) if strength == 2 else (Action.MIN_RAISE,)
            for action in preferred:
                if mask[action]:
                    return int(action)
            if raises:
                return min(raises, key=lambda action: observation.raise_to[action])
            if strength == 2:
                return int(Action.CHECK_CALL)
        if observation.call_amount == 0 or (strength >= 1 and observation.pot_odds <= 0.25):
            return int(Action.CHECK_CALL)
        return int(Action.FOLD if mask[Action.FOLD] else Action.CHECK_CALL)


class LooseAgent:
    """Loose, mostly passive training opponent with occasional value raises."""
    def __init__(self, seed=0):
        self.seed = seed
        self._rng = Random(seed)

    @property
    def metadata(self):
        return {"type": "loose", "seed": self.seed, "rules_version": 1}

    def act(self, observation):
        validate_decision(observation)
        strength = HeuristicAgent.strength(observation)
        if strength == 2 and self._rng.random() < .25:
            return HeuristicAgent().act(observation)
        if observation.call_amount and strength == 0 and observation.pot_odds > .4 and self._rng.random() < .5:
            return int(Action.FOLD)
        return int(Action.CHECK_CALL)
