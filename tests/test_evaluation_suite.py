# Generated with OpenAI Codex; see ATTRIBUTION.md.
import hashlib
import json
from pathlib import Path
import sys

import pytest

from poker_bot.agents import PolicyAgent, save_policy

ROOT = Path(__file__).resolve().parents[1]


def test_suite_checks_checkpoint_and_completed_artifacts(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    import evaluate_suite
    checkpoint = tmp_path / 'policy.pt'
    save_policy(PolicyAgent.untrained(), checkpoint)
    protocol = {
        'hands': 4, 'stack_bb': 200,
        'policies': [{'name': 'selected', 'checkpoint': str(checkpoint),
                      'sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest()}],
        'opponents': [{'name': 'heuristic', 'deal_seed': 20_000_000,
                       'agent_a_seed': 20_000_001, 'agent_b_seed': 20_000_002}],
    }
    output = tmp_path / 'results'
    evaluate_suite.run_case(protocol, 'protocol-hash', 0, output)
    report_path = output / 'selected_vs_heuristic/match.json'
    report = json.loads(report_path.read_text())
    assert report['protocol']['seed'] == 20_000_000
    assert report['protocol']['record_actions']
    assert len(report['hands']) == 4
    monkeypatch.setattr(evaluate_suite, 'run_match', lambda *a, **kw: pytest.fail('completed case was repeated'))
    evaluate_suite.run_case(protocol, 'protocol-hash', 0, output)
    with pytest.raises(ValueError, match='incompatible or corrupted'):
        evaluate_suite.run_case(protocol, 'changed-protocol', 0, output)
    report_path.write_text(report_path.read_text() + ' ')
    with pytest.raises(ValueError, match='incompatible or corrupted'):
        evaluate_suite.run_case(protocol, 'protocol-hash', 0, output)
    protocol['policies'][0]['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='checkpoint hash mismatch'):
        evaluate_suite.run_case(protocol, 'protocol-hash', 0, output)


@pytest.mark.parametrize('pilot', [False, True])
def test_slurm_evaluation_requests_one_cpu_and_no_gpu(tmp_path, monkeypatch, pilot):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    import duke
    (tmp_path / 'configs').mkdir()
    protocol = tmp_path / 'configs/evaluation.json'
    protocol.write_bytes((ROOT / 'configs/evaluation.json').read_bytes())
    state = tmp_path / 'release.json'
    state.write_text(json.dumps({'host': 'duke', 'root': '/scratch/poker', 'release': '/scratch/release',
                                 'files': {'configs/evaluation.json': hashlib.sha256(protocol.read_bytes()).hexdigest()}}))
    monkeypatch.setattr(duke, 'REPO', tmp_path)
    monkeypatch.setattr(duke, 'STATE', state)
    commands = []
    monkeypatch.setattr(duke, 'remote', lambda host, args: commands.append(args) or '123')
    monkeypatch.setattr(sys, 'argv', ['duke.py', '--root', '/scratch/poker', 'evaluate'] + (['--pilot'] if pilot else []))
    duke.main()
    command, = commands
    assert '--cpus-per-task=1' in command
    assert '--mem=4G' in command
    assert not any('gpu' in argument for argument in command)
    assert ('--array=0-7%4' in command) != pilot
    assert ('--pilot' in command) == pilot
