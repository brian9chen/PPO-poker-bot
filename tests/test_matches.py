# Generated with OpenAI Codex; see ATTRIBUTION.md.
import json
from pathlib import Path
import subprocess
import sys

import pytest

from poker_bot.agents import HeuristicAgent, PolicyAgent, RandomAgent, load_policy, save_policy
from poker_bot.env import Action, GameConfig
from poker_bot.evaluation import run_match

pytestmark = pytest.mark.usefixtures('torch_single_threaded')
ROOT = Path(__file__).resolve().parents[1]


class Raiser:
    def act(self, observation):
        return Action.MIN_RAISE if observation.legal_action_mask[Action.MIN_RAISE] else Action.CHECK_CALL


class Folder:
    def act(self, observation):
        return Action.FOLD if observation.legal_action_mask[Action.FOLD] else Action.CHECK_CALL


def test_known_paired_seat_reward_accounting():
    result = run_match(Raiser(), Folder(), hands=4, seed=7)
    assert [row['deal_seed'] for row in result['hands']] == [7, 7, 8, 8]
    assert [row['a_seat'] for row in result['hands']] == [0, 1, 0, 1]
    assert [row['a_return_bb'] for row in result['hands']] == [1, 0.5, 1, 0.5]
    assert result['summary']['a'] == {'hands': 4, 'total_bb': 3, 'bb_per_100': 75}
    assert result['summary']['b']['total_bb'] == -3
    assert result['summary']['a_by_position']['button']['total_bb'] == 2
    assert result['summary']['a_by_position']['big_blind']['total_bb'] == 1
    assert result['summary']['b_by_position']['button']['total_bb'] == -1
    assert result['summary']['b_by_position']['big_blind']['total_bb'] == -2


@pytest.mark.parametrize('chips', [200, 400])
@pytest.mark.parametrize('first', ['random', 'heuristic', 'neural'])
@pytest.mark.parametrize('second', ['random', 'heuristic', 'neural'])
def test_all_pairings_finish_and_replay(chips, first, second):
    def make(kind, seed):
        return {'random': lambda: RandomAgent(seed), 'heuristic': HeuristicAgent,
                'neural': lambda: PolicyAgent.untrained(seed=seed)}[kind]()
    def play():
        return run_match(make(first, 51), make(second, 52), hands=10, seed=50,
                         config=GameConfig(starting_stacks=(chips, chips)))
    result = play()
    assert result == play()
    assert result['summary']['a']['total_bb'] + result['summary']['b']['total_bb'] == 0
    assert all(row['decisions'] > 0 for row in result['hands'])


def test_terminal_during_reset_does_not_ask_agent_to_act():
    class NeverActs:
        def act(self, observation):
            raise AssertionError('no decision should be requested')
    report = run_match(NeverActs(), NeverActs(), hands=4, config=GameConfig(starting_stacks=(1, 1)))
    assert all(row['decisions'] == 0 for row in report['hands'])
    assert report['summary']['a']['total_bb'] + report['summary']['b']['total_bb'] == 0


def test_loaded_checkpoint_plays_identical_matches(tmp_path):
    agent = PolicyAgent.untrained(seed=4, model_seed=8)
    path = tmp_path / 'model.pt'
    save_policy(agent, path)
    loaded = load_policy(path, seed=4)
    first = run_match(agent, HeuristicAgent(), hands=20, seed=7)
    second = run_match(loaded, HeuristicAgent(), hands=20, seed=7)
    assert first['hands'] == second['hands']
    assert first['summary'] == second['summary']


@pytest.mark.parametrize('hands', [0, 1, -2, 3, True, 2.0])
def test_invalid_match_size(hands):
    with pytest.raises(ValueError, match='positive even'):
        run_match(RandomAgent(), RandomAgent(), hands=hands)


def test_cli_checkpoint_match_from_other_directory(tmp_path):
    checkpoint = tmp_path / 'initial.pt'
    save_policy(PolicyAgent.untrained(model_seed=6), checkpoint)
    output = tmp_path / 'report.json'
    command = [sys.executable, str(ROOT / 'scripts/evaluate.py'), '--agent-a', 'neural',
               '--checkpoint-a', str(checkpoint), '--hands', '10', '--stack-bb', '200', '--output', str(output)]
    process = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, check=True)
    report = json.loads(process.stdout)
    assert report == json.loads(output.read_text())
    assert report['agents']['a']['checkpoint']['sha256']
    assert len(report['hands']) == 10
    assert report['game_config']['starting_stacks'] == [400, 400]
    assert report['agents']['a']['seed'] == 1
    assert report['agents']['b']['seed'] == 2


def test_cli_rejects_odd_hands():
    process = subprocess.run([sys.executable, str(ROOT / 'scripts/evaluate.py'), '--hands', '3'],
                             text=True, capture_output=True)
    assert process.returncode != 0
    assert 'positive/even' in process.stderr
