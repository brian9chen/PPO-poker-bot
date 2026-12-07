# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import replace
from pathlib import Path

import numpy as np
from pokerkit import Card, Deck
import pytest
import torch

from poker_bot.agents import EncoderConfig, ObservationEncoder, load_policy, save_policy
from poker_bot.agents.draws import draw_features
from poker_bot.agents.warm_start import warm_start_policy
from poker_bot.env import PokerEnv

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / 'models/trained_policy.pt'
IDS = {card: i for i, card in enumerate(Deck.STANDARD)}


def cards(text):
    return tuple(IDS[c] for c in Card.parse(text))


@pytest.mark.parametrize('hole,board,street,expected', [
    ('AhKh', 'Qh7h2c', 1, (1, 0)),
    ('AhKh', 'Qh7h2h', 1, (0, 0)),
    ('AsKd', 'Qh7h2h3h', 2, (0, 0)),
    ('Th9c', '8d7s2c', 1, (0, 1)),
    ('Ah2c', '3d4sKh', 1, (0, .5)),
    ('Ah5c', '2d3s4h', 1, (0, 0)),
    ('JhTc', 'AdQs8h', 1, (0, 1)),
    ('Jh9c', 'AdQsKh', 1, (0, .5)),
    ('Ac2d', '5h6s7d8c', 2, (0, 0)),
    ('AhKh', '', 0, (0, 0)),
    ('AhKh', 'Qh7h2c3s4d', 3, (0, 0)),
])
def test_hand_calculated_draws(hole, board, street, expected):
    assert draw_features(cards(hole), cards(board), street) == expected


def test_appended_features_preserve_legacy_prefix_and_privacy():
    observation = PokerEnv().reset(seed=1).observation
    observation = replace(observation, hole_cards=cards('AhKh'), board_cards=cards('Qh7h2c'), street=1)
    old = ObservationEncoder()
    new = ObservationEncoder(EncoderConfig(draw_features=True))
    assert new.input_dim == old.input_dim + 2 == 390
    assert new.feature_names[:-2] == old.feature_names
    before, after = old.encode_batch([observation]), new.encode_batch([observation])
    np.testing.assert_array_equal(before.features, after.features[:, :-2])
    np.testing.assert_array_equal(before.masks, after.masks)
    np.testing.assert_array_equal(after.features[0, -2:], [1, 0])
    assert old.schema_version == 1 and new.schema_version == 2
    assert 'draw_features' not in old.metadata['config']


def test_warm_start_preserves_predictions_and_old_weights(tmp_path, torch_single_threaded):
    old = load_policy(CHECKPOINT)
    new, provenance = warm_start_policy(CHECKPOINT, draw_features=True, seed=3)
    assert provenance['source_checkpoint']['sha256'] == old.checkpoint['sha256']
    assert new.model.trunk[0].weight[:, -2:].count_nonzero() == 0
    for name, tensor in old.model.state_dict().items():
        actual = new.model.state_dict()[name]
        assert torch.equal(tensor, actual[:, :-2] if name == 'trunk.0.weight' else actual)
    observations = [PokerEnv().reset(seed=i).observation for i in range(20)]
    np.testing.assert_allclose(old.infer_batch(observations).probabilities,
                               new.infer_batch(observations).probabilities, rtol=2e-6, atol=1e-7)
    path = tmp_path / 'expanded.pt'
    save_policy(new, path)
    loaded = load_policy(path)
    assert loaded.encoder.schema_version == 2
    np.testing.assert_array_equal(loaded.infer_batch(observations).probabilities,
                                  new.infer_batch(observations).probabilities)
    with pytest.raises(ValueError, match='cannot remove'):
        warm_start_policy(path, draw_features=False)


def test_draw_columns_receive_gradients(torch_single_threaded):
    agent, _ = warm_start_policy(CHECKPOINT, draw_features=True)
    observation = replace(PokerEnv().reset(seed=8).observation,
                          hole_cards=cards('AhKh'), board_cards=cards('Qh7h2c'), street=1)
    encoded = agent.encoder.encode_batch([observation])
    logits, values = agent.model(torch.from_numpy(encoded.features))
    (logits.square().sum() + values.square().sum()).backward()
    assert agent.model.trunk[0].weight.grad[:, -2].abs().sum() > 0


