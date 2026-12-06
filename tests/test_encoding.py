# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import replace

import numpy as np
import pytest

from poker_bot.agents import EncoderConfig, ObservationEncoder
from poker_bot.env import ActionRecord, PokerEnv


def test_known_features_and_batch_ownership():
    observation = PokerEnv().reset(seed=3).observation
    encoder = ObservationEncoder()
    batch = encoder.encode_batch([observation])
    assert batch.features.shape == (1, 388)
    assert batch.features.dtype == np.float32
    assert batch.masks.shape == (1, 9) and batch.masks.dtype == np.bool_
    fields = dict(zip(encoder.feature_names, batch.features[0]))
    assert sum(batch.features[0, :52]) == 2
    assert sum(batch.features[0, 52:104]) == 0
    assert fields['street_0'] == fields['on_button'] == 1
    assert fields['own_start'] == fields['other_start'] == 0.5
    assert fields['own_stack'] == np.float32(199 / 400)
    assert fields['other_stack'] == np.float32(198 / 400)
    assert fields['pot_odds'] == 0.25
    assert fields['log_spr'] == np.float32(np.log1p(199 / 3))
    assert fields['history_13_valid'] == 0
    assert fields['history_14_valid'] == fields['history_15_valid'] == 1
    assert fields['street_0_own_invested'] == np.float32(1 / 400)
    assert fields['street_0_other_invested'] == np.float32(2 / 400)
    original = batch.features.copy()
    another = encoder.encode_batch([observation])
    another.features[:] = 0
    np.testing.assert_array_equal(batch.features, original)
    assert len(set(encoder.feature_names)) == encoder.input_dim


def test_relative_seat_swap_and_card_order():
    observation = PokerEnv().reset(seed=9).observation
    swapped = replace(
        observation, player=1, player_to_act=1, button=1,
        starting_stacks=observation.starting_stacks[::-1], stacks=observation.stacks[::-1],
        bets=observation.bets[::-1], hole_cards=observation.hole_cards[::-1],
        history=tuple(replace(record, player=1 - record.player) for record in observation.history),
    )
    batch = ObservationEncoder().encode_batch([observation, swapped])
    np.testing.assert_array_equal(batch.features[0], batch.features[1])
    np.testing.assert_array_equal(batch.masks[0], batch.masks[1])


def test_history_truncation_preserves_full_summaries():
    observation = PokerEnv().reset(seed=1).observation
    records = tuple(ActionRecord(index % 2, 1, 'raise', 4, 12) for index in range(20))
    encoder = ObservationEncoder(EncoderConfig(history_length=2))
    batch = encoder.encode_batch([replace(observation, history=records)])
    fields = dict(zip(encoder.feature_names, batch.features[0]))
    assert fields['history_0_own'] == fields['history_1_other'] == 1
    assert fields['history_0_kind_raise'] == fields['history_1_valid'] == 1
    assert fields['street_1_own_invested'] == pytest.approx(40 / 400)
    assert fields['street_1_other_invested'] == pytest.approx(40 / 400)
    assert fields['street_1_own_aggression'] == pytest.approx(1)
    assert fields['street_1_other_aggression'] == pytest.approx(1)


def test_rejects_empty_nonactor_and_nonfinite_inputs():
    encoder = ObservationEncoder()
    env = PokerEnv()
    observation = env.reset(seed=1).observation
    with pytest.raises(ValueError, match="empty"):
        encoder.encode_batch([])
    with pytest.raises(ValueError, match="player to act"):
        encoder.encode_batch([env.observe(1)])
    with pytest.raises(ValueError, match="finite"):
        encoder.encode_batch([replace(observation, pot_odds=float('nan'))])


@pytest.mark.parametrize("kwargs", [
    {"history_length": 0}, {"history_length": True}, {"chip_scale_bb": 0},
    {"chip_scale_bb": float('inf')}, {"chip_scale_bb": True},
])
def test_invalid_encoder_config(kwargs):
    with pytest.raises(ValueError):
        EncoderConfig(**kwargs)
