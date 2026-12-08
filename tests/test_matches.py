# Generated with OpenAI Codex; see ATTRIBUTION.md.
import json
from pathlib import Path
import subprocess
import sys

import pytest

from poker_bot.agents import HeuristicAgent, PolicyAgent, RandomAgent, load_policy, save_policy
from poker_bot.env import Action, GameConfig
from poker_bot.evaluation import run_match
from poker_bot.evaluation.matches import match_metrics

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
    assert result['metrics']['a']['showdowns'] == 0
    assert result['metrics']['a']['showdown_win_rate'] is None
    assert result['metrics']['a']['fold_wins'] == 4
    assert result['metrics']['a']['ci95_bb_per_100'] == [75, 75]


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
    assert report['metrics']['a']['showdowns'] == 4


def test_metrics_use_pairs_and_count_ties_in_showdown_denominator():
    rows = [dict(a_return_bb=value, end_reason=reason) for value, reason in
            ((10, 'showdown'), (-2, 'fold'), (2, 'showdown'), (-6, 'showdown'))]
    metrics = match_metrics(rows)
    assert metrics['variance_bb2'] == pytest.approx(140 / 3)
    assert metrics['ci95_bb_per_100'] == pytest.approx([-488, 688])
    assert metrics['showdown_win_rate'] == pytest.approx(2 / 3)
    assert metrics['showdown_losses'] == 1
    assert metrics['fold_losses'] == 1
    rows = [dict(a_return_bb=value, end_reason='showdown') for value in (0, 2)]
    metrics = match_metrics(rows)
    assert metrics['showdown_win_rate'] == 0.75
    assert metrics['showdown_ties'] == 1
    assert metrics['ci95_bb_per_100'] is None


def test_analysis_traces_do_not_change_play():
    def play(record):
        return run_match(RandomAgent(1), RandomAgent(2), hands=10, seed=3, record_actions=record)
    plain, traced = play(False), play(True)
    assert plain['summary'] == traced['summary']
    assert plain['metrics'] == traced['metrics']
    assert plain['action_counts_by_street'] == traced['action_counts_by_street']
    assert all('hole_cards' not in row for row in plain['hands'])
    for row in traced['hands']:
        assert len(row['actions']) == row['decisions']
        assert len(row['hole_cards']) == 2
        assert all(len(cards) == 2 for cards in row['hole_cards'])
    assert sum(sum(counts.values()) for agent in traced['action_counts_by_street'].values()
               for counts in agent.values()) == sum(row['decisions'] for row in traced['hands'])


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
    command = [sys.executable, str(ROOT / 'scripts/evaluation/evaluate.py'), '--agent-a', 'neural',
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
    process = subprocess.run([sys.executable, str(ROOT / 'scripts/evaluation/evaluate.py'), '--hands', '3'],
                             text=True, capture_output=True)
    assert process.returncode != 0
    assert 'positive/even' in process.stderr
