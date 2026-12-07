# Generated with OpenAI Codex; see ATTRIBUTION.md.
import json
from pathlib import Path
import subprocess
import sys

import torch

from poker_bot.agents import load_policy
from poker_bot.agents.warm_start import warm_start_policy
from poker_bot.training import PPOConfig, PPOTrainer, load_training, save_training

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / 'models/trained_policy.pt'


def test_parallel_draw_training_and_exact_resume(tmp_path, torch_single_threaded):
    config = PPOConfig(seed=3, opponent='self_play', num_workers=1, num_envs=2, rollout_steps=64,
                       epochs=1, updates=2, draw_features=True)
    agent, _ = warm_start_policy(CHECKPOINT, draw_features=True, seed=3)
    with PPOTrainer(config, agent=agent) as original:
        original.step()
        save_training(original, tmp_path / 'training.pt')
        with load_training(tmp_path / 'training.pt') as resumed:
            original.step()
            resumed.step()
            assert original.completed_updates == resumed.completed_updates == 2
            assert resumed.agent.encoder.schema_version == 2
            for name, value in original.agent.model.state_dict().items():
                assert torch.equal(value, resumed.agent.model.state_dict()[name])


def test_warm_start_cli_provenance_and_conflicting_initialization(tmp_path):
    output = tmp_path / 'run'
    command = [sys.executable, 'scripts/train.py', '--init-policy', str(CHECKPOINT), '--draw-features',
               '--updates', '1', '--rollout-steps', '64', '--num-envs', '2', '--epochs', '1',
               '--output-dir', str(output)]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    provenance = json.loads((output / 'initialization.json').read_text())
    assert provenance['added_features'] == ['flush_draw', 'straight_draw_outs']
    assert load_policy(output / 'policy_latest.pt').encoder.input_dim == 390
    status = json.loads((output / 'status.json').read_text())
    assert status['parameter_change_l2_this_invocation'] > 0
    conflict = subprocess.run(command + ['--resume', str(output / 'training_latest.pt')], cwd=ROOT,
                              capture_output=True, text=True, timeout=60)
    assert conflict.returncode != 0 and 'not allowed' in conflict.stderr


def test_slurm_warmstart_is_one_job_with_verified_source(tmp_path, monkeypatch):
    import hashlib
    import shutil
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    import duke
    for name in ('models/trained_policy.pt', 'configs/ppo_draw_warmstart.json'):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, tmp_path / name)
    files = {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
             for name in ('models/trained_policy.pt', 'configs/ppo_draw_warmstart.json')}
    state = tmp_path / 'release.json'
    state.write_text(json.dumps({'host': 'duke', 'root': '/scratch/poker', 'release': '/scratch/release', 'files': files}))
    monkeypatch.setattr(duke, 'REPO', tmp_path)
    monkeypatch.setattr(duke, 'STATE', state)
    calls = []
    monkeypatch.setattr(duke, 'remote', lambda host, args: calls.append(args) or '123')
    monkeypatch.setattr(sys, 'argv', ['duke.py', '--root', '/scratch/poker', 'warmstart', '--gpu-type', 'a6000'])
    duke.main()
    command = calls[0]
    assert '--cpus-per-task=17' in command
    assert '--gres=gpu:a6000:1' in command
    assert not any('array' in arg for arg in command)
    assert command[-2:] == ['--device', 'cuda']
    assert command[command.index('--init-policy') + 1] == 'models/trained_policy.pt'
    (tmp_path / 'configs/ppo_draw_warmstart.json').write_text('{}')
    with __import__('pytest').raises(SystemExit, match='2'):
        duke.main()
