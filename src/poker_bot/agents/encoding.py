# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import asdict, dataclass
import math
from collections.abc import Sequence

import numpy as np

from poker_bot.env import Observation

from .base import validate_decision
from .draws import draw_features
from .strength import STRENGTH_NAMES, strength_features

ENCODER_SCHEMA_VERSION = 1
_KINDS = ("blind", "fold", "check", "call", "bet", "raise")
_AMOUNTS = (
    "own_start", "other_start", "own_stack", "other_stack", "own_bet", "other_bet",
    "pot", "contestable_pot", "call", "min_raise_to", "max_raise_to", "effective_stack",
)
_EVENT_FIELDS = (
    *(f"street_{index}" for index in range(4)), "own", "other",
    *(f"kind_{kind}" for kind in _KINDS), "amount", "raise_to", "valid",
)


@dataclass(frozen=True, slots=True)
class EncoderConfig:
    history_length: int = 16
    chip_scale_bb: float = 200.0
    draw_features: bool = False
    strength_features: bool = False

    def __post_init__(self) -> None:
        if type(self.draw_features) is not bool:
            raise ValueError("draw_features must be boolean")
        if type(self.strength_features) is not bool:
            raise ValueError("strength_features must be boolean")
        if type(self.history_length) is not int or self.history_length <= 0:
            raise ValueError("history_length must be a positive integer")
        if (
            isinstance(self.chip_scale_bb, bool) or not isinstance(self.chip_scale_bb, (int, float))
            or not math.isfinite(self.chip_scale_bb) or self.chip_scale_bb <= 0
        ):
            raise ValueError("chip_scale_bb must be finite and positive")


@dataclass(frozen=True, slots=True)
class EncodedBatch:
    features: np.ndarray
    masks: np.ndarray


class ObservationEncoder:
    def __init__(self, config: EncoderConfig | None = None) -> None:
        self.config = config or EncoderConfig()
        self.feature_names = (
            *(f"hole_{index}" for index in range(52)),
            *(f"board_{index}" for index in range(52)),
            *(f"street_{index}" for index in range(4)), "on_button", *_AMOUNTS,
            "pot_odds", "log_spr", *(f"legal_{index}" for index in range(9)),
            *(f"history_{slot}_{field}" for slot in range(self.config.history_length) for field in _EVENT_FIELDS),
            *(f"street_{street}_{field}" for street in range(4)
              for field in ("own_invested", "other_invested", "own_aggression", "other_aggression")),
            *(("flush_draw", "straight_draw_outs") if self.config.draw_features else ()),
            *(STRENGTH_NAMES if self.config.strength_features else ()),
        )

    @property
    def input_dim(self) -> int:
        return len(self.feature_names)

    @property
    def schema_version(self) -> int:
        if self.config.strength_features:
            return 3
        return 2 if self.config.draw_features else ENCODER_SCHEMA_VERSION

    @property
    def metadata(self) -> dict:
        config = asdict(self.config)
        if not self.config.draw_features:
            config.pop("draw_features")
        if not self.config.strength_features:
            config.pop("strength_features")
        return {
            "schema_version": self.schema_version, "config": config,
            "feature_names": list(self.feature_names), "input_dim": self.input_dim,
        }

    def encode_batch(self, observations: Sequence[Observation]) -> EncodedBatch:
        if not observations:
            raise ValueError("cannot encode an empty batch")
        features = np.zeros((len(observations), self.input_dim), dtype=np.float32)
        masks = np.empty((len(observations), 9), dtype=np.bool_)
        history_end = 132 + self.config.history_length * len(_EVENT_FIELDS)
        for row, observation in enumerate(observations):
            validate_decision(observation)
            vector = features[row]
            own, other = observation.player, 1 - observation.player
            scale = observation.big_blind * self.config.chip_scale_bb
            vector[list(observation.hole_cards)] = 1
            vector[[52 + card for card in observation.board_cards]] = 1
            vector[104 + observation.street] = 1
            vector[108] = own == observation.button
            vector[109:121] = np.asarray((
                observation.starting_stacks[own], observation.starting_stacks[other],
                observation.stacks[own], observation.stacks[other],
                observation.bets[own], observation.bets[other], observation.pot,
                observation.contestable_pot, observation.call_amount,
                observation.min_raise_to or 0, observation.max_raise_to or 0, observation.effective_stack,
            ), dtype=np.float32) / scale
            vector[121:123] = observation.pot_odds, math.log1p(observation.stack_to_pot_ratio)
            masks[row] = observation.legal_action_mask
            vector[123:132] = masks[row]
            recent = observation.history[-self.config.history_length:]
            padding = self.config.history_length - len(recent)
            for slot, record in enumerate(recent, start=padding):
                offset = 132 + slot * len(_EVENT_FIELDS)
                vector[offset + record.street] = 1
                vector[offset + 4 + (record.player != own)] = 1
                vector[offset + 6 + _KINDS.index(record.kind)] = 1
                vector[offset + 12:offset + 15] = record.amount / scale, (record.raise_to or 0) / scale, 1
            summary = vector[history_end:history_end + 16].reshape(4, 4)
            for record in observation.history:
                relative = int(record.player != own)
                summary[record.street, relative] += record.amount / scale
                if record.kind in ("bet", "raise"):
                    summary[record.street, 2 + relative] += 0.1
            if self.config.draw_features:
                vector[history_end + 16:history_end + 18] = draw_features(
                    observation.hole_cards, observation.board_cards, observation.street)
            if self.config.strength_features:
                vector[-len(STRENGTH_NAMES):] = strength_features(observation.hole_cards, observation.board_cards)
        if not np.isfinite(features).all():
            raise ValueError("encoded features must be finite")
        return EncodedBatch(features, masks)
