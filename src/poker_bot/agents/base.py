# Generated with OpenAI Codex; see ATTRIBUTION.md.
from typing import Protocol

from poker_bot.env import Action, Observation


class Agent(Protocol):
    def act(self, observation: Observation) -> int: ...


def validate_decision(observation: Observation) -> None:
    if observation.terminated or observation.player != observation.player_to_act:
        raise ValueError("agent requires a nonterminal observation of the player to act")
    if len(observation.legal_action_mask) != len(Action) or not any(observation.legal_action_mask):
        raise ValueError("decision must have a nine-entry mask with at least one legal action")
