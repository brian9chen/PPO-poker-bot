# Generated with OpenAI Codex; see ATTRIBUTION.md.
import hashlib
from importlib.metadata import version

import numpy as np
import pytest
import torch

from poker_bot.agents import EncoderConfig, PolicyAgent, load_policy, save_policy
from poker_bot.env import Action, PokerEnv

pytestmark = pytest.mark.usefixtures("torch_single_threaded")


def test_checkpoint_roundtrip_and_sampling_replay(tmp_path):
    agent = PolicyAgent.untrained(seed=9, model_seed=13, encoder_config=EncoderConfig(history_length=8))
    env = PokerEnv()
    states = [env.reset(seed=4).observation, env.step(Action.POT).observation]
    path = tmp_path / 'nested' / 'policy.pt'
    save_policy(agent, path)
    loaded = load_policy(path, seed=9)
    assert loaded.encoder.metadata == agent.encoder.metadata
    assert loaded.model.config == agent.model.config
    assert loaded.metadata['checkpoint']['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    first, second = agent.infer_batch(states), loaded.infer_batch(states)
    for field in ('probabilities', 'actions', 'log_probabilities', 'entropy', 'values'):
        np.testing.assert_array_equal(getattr(first, field), getattr(second, field))
    payload = torch.load(path, map_location='cpu', weights_only=True)
    assert all(tensor.device.type == 'cpu' for tensor in payload['state_dict'].values())
    assert payload['library_versions']['torch'] == version('torch')
    assert not {'optimizer', 'environment', 'rollout'} & payload.keys()


@pytest.mark.parametrize("corruption,message", [
    ('format', 'format'), ('schemas', 'schemas'), ('layout', 'layout'),
    ('input_dim', 'input_dim'), ('config', 'configuration'),
    ('missing', 'missing'), ('shape', 'weights'), ('keys', 'weights'),
    ('nan', 'nonfinite'), ('dtype', 'float32'),
])
def test_bad_checkpoints_fail_clearly(tmp_path, corruption, message):
    path = tmp_path / 'policy.pt'
    save_policy(PolicyAgent.untrained(), path)
    payload = torch.load(path, weights_only=True)
    weight = next(iter(payload['state_dict']))
    if corruption == 'format':
        payload['format_version'] = 99
    elif corruption == 'schemas':
        payload['schemas']['observation'] += 1
    elif corruption == 'layout':
        payload['encoder']['feature_names'].reverse()
    elif corruption == 'input_dim':
        payload['model_config']['input_dim'] += 1
    elif corruption == 'config':
        payload['encoder']['config'] = None
    elif corruption == 'missing':
        del payload['state_dict']
    elif corruption == 'shape':
        payload['state_dict'][weight] = torch.zeros(1)
    elif corruption == 'keys':
        del payload['state_dict'][weight]
    elif corruption == 'nan':
        payload['state_dict'][weight].flatten()[0] = float('nan')
    elif corruption == 'dtype':
        payload['state_dict'][weight] = payload['state_dict'][weight].double()
    torch.save(payload, path)
    with pytest.raises(ValueError, match=message):
        load_policy(path)


def test_malformed_and_missing_files(tmp_path):
    path = tmp_path / 'bad.pt'
    path.write_bytes(b'not a checkpoint')
    with pytest.raises(ValueError, match="cannot read"):
        load_policy(path)
    with pytest.raises(ValueError, match="cannot read"):
        load_policy(tmp_path / 'missing.pt')
    torch.save([1, 2, 3], path)
    with pytest.raises(ValueError, match="malformed"):
        load_policy(path)


def test_atomic_save_preserves_previous_checkpoint_on_failure(tmp_path, monkeypatch):
    path = tmp_path / 'policy.pt'
    agent = PolicyAgent.untrained()
    save_policy(agent, path)
    original = path.read_bytes()
    def fail(*args, **kwargs):
        raise OSError('simulated write failure')
    monkeypatch.setattr(torch, 'save', fail)
    with pytest.raises(OSError, match='simulated'):
        save_policy(agent, path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_save_rejects_nonfinite_weights(tmp_path):
    agent = PolicyAgent.untrained()
    with torch.no_grad():
        next(agent.model.parameters()).flatten()[0] = float('nan')
    with pytest.raises(ValueError, match='nonfinite'):
        save_policy(agent, tmp_path / 'policy.pt')
