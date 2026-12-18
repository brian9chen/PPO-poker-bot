# Generated with OpenAI Codex; see ATTRIBUTION.md.
import asyncio
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import statistics
import subprocess
import tarfile
import time

import httpx
import numpy as np
import pytest
from pokerkit import Deck

from poker_bot.agents import ObservationEncoder
from poker_bot.env import Action, ActionRecord, GameConfig, PokerEnv
from poker_bot.evaluation.gto_adapter import AdapterError, GAME, api_action, observe
from poker_bot.evaluation.gto_client import Client, load_key
from poker_bot.evaluation.gto_runner import Runner
from poker_bot.evaluation.gto_store import Store

CHECKPOINT = Path(__file__).resolve().parents[1] / 'models/trained_policy.pt'
CONFIG = GameConfig(small_blind=50, big_blind=100, starting_stacks=(20000, 20000))
CARDS = tuple(Deck.STANDARD)


def payload(env, hero, hand_id=1):
    observation = env.observe(hero)
    history, previous = [], 0
    for record in observation.history:
        if record.kind == 'blind':
            continue
        while previous < record.street:
            history.append('_')
            previous += 1
        history.append({'fold': 'f', 'check': 'k', 'call': 'c'}.get(record.kind, f'b{record.raise_to}'))
    while previous < observation.street:
        history.append('_')
        previous += 1
    legal = env.legal_actions() if not env.terminated else None
    actions = []
    if legal and env.player_to_act == hero:
        if legal.mask[0]:
            actions.append('f')
        if legal.mask[1]:
            actions.append('c' if legal.call_amount else 'k')
        if any(legal.mask[2:]):
            actions.append('b')
    return {'hand_id': hand_id,
            'game': {'game_id': 1, 'game_name': GAME, 'game_format': 'HUNL', 'starting_stack': 20000,
                     'blinds': [50, 100], 'stack_reset_per_hand': True},
            'game_state': {'street': ('preflop', 'flop', 'turn', 'river')[observation.street],
                           'common_pot': observation.pot - sum(observation.bets), 'total_pot': observation.pot,
                           'board_cards': ''.join(repr(CARDS[c]) for c in observation.board_cards),
                           'is_hand_over': env.terminated, 'player_to_act': None if env.terminated else 'user',
                           'players': [{'name': 'user' if i == hero else 'gto_wizard',
                                        'position': 'BB' if i == 0 else 'SB', 'stack': observation.stacks[i],
                                        'hole_cards': ''.join(repr(CARDS[c]) for c in env.observe(i).hole_cards) if i == hero else None}
                                       for i in (0, 1)],
                           'legal_actions': actions, 'raise_range': {'min': legal.min_raise_to, 'max': legal.max_raise_to} if 'b' in actions else None,
                           'action_history': history, 'has_gto_wizard_folded': False,
                           'winnings': env.stacks[hero] - 20000 if env.terminated else None,
                           'aivat_score': env.stacks[hero] - 20000 if env.terminated else None}}


def raw_raise(env, target):
    state, player = env._state, env.player_to_act
    previous = state.bets[state.actor_index]
    kind = 'raise' if max(state.bets) else 'bet'
    op = state.complete_bet_or_raise_to(target)
    env._history.append(ActionRecord(player, env._street, kind, op.amount - previous, op.amount))
    env._advance_chance()


@pytest.mark.parametrize('reverse_blinds', [False, True])
def test_hand_calculated_initial_state(reverse_blinds):
    env = PokerEnv(CONFIG)
    env.reset(seed=1, button=1)
    response = payload(env, 1)
    if reverse_blinds:
        response['game']['blinds'].reverse()
    observation = observe(response)
    assert observation.stacks == (19900, 19950)
    assert observation.bets == (100, 50)
    assert observation.pot == 150
    assert observation.call_amount == 50
    assert observation.pot_odds == .25
    assert observation.history == (ActionRecord(0, 0, 'blind', 100), ActionRecord(1, 0, 'blind', 50))
    assert observation.raise_to == (None, None, 200, None, None, 250, 300, 500, 20000)
    assert api_action(observation, 1) == {'action': 'c'}
    assert api_action(observation, 8) == {'action': 'b', 'amount': 20000}


def test_adapter_matches_independent_engine_trajectories():
    rng = random.Random(67)
    encoder = ObservationEncoder()
    streets, positions = set(), set()
    for deal in range(120):
        env = PokerEnv(CONFIG)
        env.reset(seed=deal, button=1)
        # Include opponent targets outside our preset action abstraction.
        if deal % 3 == 0:
            raw_raise(env, 351)
        while not env.terminated:
            hero = env.player_to_act
            expected = env.observe(hero)
            actual = observe(payload(env, hero))
            assert actual == expected
            np.testing.assert_array_equal(encoder.encode_batch([actual]).features,
                                          encoder.encode_batch([expected]).features)
            streets.add(actual.street)
            positions.add(hero)
            choices = [i for i, legal in enumerate(expected.legal_action_mask) if legal]
            action = 1 if deal % 4 == 0 else rng.choice(choices)
            wire = api_action(actual, action)
            assert wire['action'] in payload(env, hero)['game_state']['legal_actions']
            env.step(action)
    assert streets == {0, 1, 2, 3}
    assert positions == {0, 1}


@pytest.mark.parametrize('mutation', ['pot', 'stack', 'cards', 'turn', 'position', 'range'])
def test_adapter_rejects_inconsistent_or_private_payloads(mutation):
    env = PokerEnv(CONFIG)
    env.reset(seed=1, button=1)
    response = payload(env, 1)
    state = response['game_state']
    if mutation == 'pot':
        state['total_pot'] += 1
    elif mutation == 'stack':
        state['players'][0]['stack'] -= 1
    elif mutation == 'cards':
        state['players'][0]['hole_cards'] = 'AsKd'
    elif mutation == 'turn':
        state['player_to_act'] = 'gto_wizard'
    elif mutation == 'position':
        state['players'][0]['position'] = 'UTG'
    else:
        state['raise_range']['max'] = 20001
    with pytest.raises(AdapterError):
        observe(response)


class Server:
    def __init__(self, fault=None):
        self.hands, self.completed, self.counter = {}, [], 0
        self.fault, self.failed = fault, False
        self.acts = []

    def snapshot(self, hand_id):
        env, hero = self.hands[hand_id]
        return payload(env, hero, hand_id)

    def advance(self, hand_id):
        env, hero = self.hands[hand_id]
        while not env.terminated and env.player_to_act != hero:
            env.step(Action.CHECK_CALL)
        if env.terminated and hand_id not in [h['hand_id'] for h in self.completed]:
            self.completed.append(self.snapshot(hand_id))

    def results(self):
        values = [h['game_state']['winnings'] for h in self.completed]
        total = sum(values)
        se = statistics.stdev(values) / len(values) ** .5 if len(values) > 1 else 0
        return {'bot_name': 'test', 'organization': 'test', 'gto_wizard_version': 1,
                'total_hands': len(values), 'chips_won_loss': total, 'aivat_score': total,
                'bb_per_100': total / len(values) if values else 0,
                'aivat_score_bb_per_100': total / len(values) if values else 0,
                'aivat_std_bb_per_100': se}

    def __call__(self, request):
        path = request.url.path
        if request.method == 'GET':
            if path == '/results':
                return httpx.Response(200, json=self.results())
            return httpx.Response(200, json=[self.snapshot(i) for i, (env, _) in self.hands.items() if not env.terminated])
        if path == '/hands':
            if self.fault in ('busy', 'rate', 'unavailable') and not self.failed:
                self.failed = True
                return httpx.Response(429 if self.fault == 'rate' else 503, json={'detail': 'Service unavailable' if self.fault == 'unavailable' else 'Engine Busy'}, headers={'Retry-After': '1'})
            if self.fault == 'auth':
                return httpx.Response(401, json={'detail': 'Invalid API Key'})
            self.counter += 1
            env = PokerEnv(CONFIG)
            env.reset(seed=self.counter, button=1)
            self.hands[self.counter] = env, self.counter % 2
            if self.fault == 'instant_create_lost' and not self.failed:
                self.hands[self.counter] = env, 0
                env.step(Action.FOLD)
            self.advance(self.counter)
            if self.fault in ('create_lost', 'instant_create_lost') and not self.failed:
                self.failed = True
                raise httpx.ReadTimeout('lost create response', request=request)
            return httpx.Response(200, json=self.snapshot(self.counter))
        hand_id = int(path.split('/')[2])
        env, hero = self.hands[hand_id]
        data = json.loads(request.content)
        self.acts.append((hand_id, len(env._history), data))
        observation = env.observe(hero)
        if data['action'] in ('c', 'k'):
            action = 1
        elif data['action'] == 'f':
            action = 0
        else:
            action = next(i for i, target in enumerate(observation.raise_to) if target == data['amount'])
        env.step(action)
        self.advance(hand_id)
        if (self.fault == 'act_lost' or (self.fault == 'terminal_lost' and env.terminated)) and not self.failed:
            self.failed = True
            raise httpx.ReadTimeout('lost act response', request=request)
        return httpx.Response(200, json=self.snapshot(hand_id))


async def no_sleep(seconds):
    return


def execute(directory, server, target=11, concurrency=5, resume=False, stop_after=None, checkpoint=CHECKPOINT):
    async def run():
        store = Store(directory)
        client = Client('private-test-key', concurrency, transport=httpx.MockTransport(server))
        try:
            now = [0.0]
            async def advance(seconds):
                now[0] += seconds
            runner = Runner(client, store, checkpoint, target=target, concurrency=concurrency,
                            resume=resume, stop_after=stop_after, sleep=advance, clock=lambda: now[0])
            # Real heartbeat uses a delay; a zero-delay test stub would spin forever.
            async def quiet():
                await asyncio.Event().wait()
            runner.heartbeat = quiet
            return await runner.run()
        finally:
            await client.close()
            store.close()
    return asyncio.run(run())


@pytest.mark.parametrize('fault', [None, 'busy', 'rate', 'unavailable', 'create_lost', 'instant_create_lost', 'act_lost', 'terminal_lost'])
def test_runner_reaches_exact_target_with_recovery(tmp_path, fault):
    server = Server(fault)
    result = execute(tmp_path, server)
    assert result['status'] == 'complete'
    assert result['completed'] == server.counter == len(server.completed) == 11
    assert result['active'] == 0
    assert len({(i, n) for i, n, _ in server.acts}) == len(server.acts)
    assert 'private-test-key' not in (tmp_path / 'progress.json').read_text()
    assert result['detailed_terminal_records'] + result['missing_terminal_records'] == 11


def test_pilot_resume_and_seeded_decision_continuity(tmp_path):
    server = Server()
    first = execute(tmp_path, server, target=13, concurrency=1, stop_after=3)
    assert first['status'] == 'pilot_complete' and first['completed'] == 3
    second = execute(tmp_path, server, target=13, concurrency=5, resume=True)
    assert second['completed'] == 13 and server.counter == 13
    with pytest.raises(ValueError, match='requires --resume'):
        execute(tmp_path, server, target=13)
    with pytest.raises(ValueError, match='settings changed'):
        execute(tmp_path, server, target=14, resume=True)


def test_recovery_results_exclude_previous_model_on_same_key(tmp_path):
    server = Server()
    previous = execute(tmp_path / 'previous', server, target=3)
    old_summary = (tmp_path / 'previous' / 'summary.json').read_bytes()
    recovery = execute(tmp_path / 'recovery', server, target=7,
                       checkpoint=CHECKPOINT.with_name('recovery_policy.pt'))
    assert recovery['completed'] == recovery['server_run_aggregate']['hands'] == 7
    assert recovery['baseline_api_results']['total_hands'] == 3
    assert recovery['latest_api_results']['total_hands'] == 10
    assert recovery['model_sha256'] != previous['model_sha256']
    assert recovery['detailed_terminal_records'] == 7
    assert (tmp_path / 'previous' / 'summary.json').read_bytes() == old_summary
    assert 'aivat_standard_error_bb_per_100' not in recovery['server_run_aggregate']


def test_deadline_cancels_blocked_action_and_exports_partial_results(tmp_path):
    server = Server()
    async def run():
        store = Store(tmp_path)
        client = Client('private-test-key', transport=httpx.MockTransport(server))
        request = client.request
        action_started = asyncio.Event()
        async def blocked_action(method, path, payload=None):
            if path.endswith('/act'):
                action_started.set()
                await asyncio.Event().wait()
            return await request(method, path, payload)
        client.request = blocked_action
        try:
            runner = Runner(client, store, CHECKPOINT, target=3, concurrency=1,
                            deadline=time.time() + 0.5)
            result = await runner.run()
            assert action_started.is_set()
            assert result['status'] == 'deadline_reached'
            assert result['active'] == 1
            assert result['completed'] == 0
            assert len(store.pending()) == 1
            assert server.acts == []
            assert json.loads((tmp_path / 'summary.json').read_text())['status'] == 'deadline_reached'
            assert json.loads((tmp_path / 'progress.json').read_text())['status'] == 'deadline_reached'
            assert (tmp_path / 'hands.jsonl').exists()
            assert 'Requests pending at the deadline are not replayed' in (tmp_path / 'report.md').read_text()
        finally:
            await client.close()
            store.close()
    asyncio.run(run())


def test_authentication_failure_is_redacted_and_does_not_retry(tmp_path):
    server = Server('auth')
    with pytest.raises(RuntimeError, match='401'):
        execute(tmp_path, server)
    assert server.counter == 0
    assert json.loads((tmp_path / 'progress.json').read_text())['status'] == 'failed'


def test_lock_and_idempotent_response_journaling(tmp_path):
    store = Store(tmp_path)
    try:
        with pytest.raises(ValueError, match='another runner'):
            Store(tmp_path)
        env = PokerEnv(CONFIG)
        env.reset(seed=7, button=1)
        env.step(Action.FOLD)
        response = payload(env, 1)
        request_id = store.request(None, {'game_name': GAME})
        store.response(request_id, response)
        store.response(request_id, response)
        assert store.counts() == (1, 0, 1)
    finally:
        store.close()


def test_uncertain_unchanged_action_is_never_replayed(tmp_path):
    server = Server()
    execute(tmp_path, server, target=3, concurrency=1, stop_after=1)
    server.counter += 1
    env = PokerEnv(CONFIG)
    env.reset(seed=5, button=1)
    server.hands[server.counter] = env, 1
    snapshot = server.snapshot(server.counter)
    store = Store(tmp_path)
    with store.db:
        store.save_hand(snapshot)
    store.request(snapshot, {'action': 'c'})
    store.close()
    before = len(server.acts)
    with pytest.raises(ValueError, match='ambiguous action'):
        execute(tmp_path, server, target=3, resume=True)
    assert len(server.acts) == before


def test_key_environment_precedence_and_malformed_values(tmp_path, monkeypatch):
    path = tmp_path / '.env'
    path.write_text('GTO_WIZARD_API_KEY="file-key" # private\n')
    monkeypatch.delenv('GTO_WIZARD_API_KEY', raising=False)
    assert load_key(path) == 'file-key'
    monkeypatch.setenv('GTO_WIZARD_API_KEY', 'env-key')
    assert load_key(path) == 'env-key'
    monkeypatch.setenv('GTO_WIZARD_API_KEY', 'bad\nheader')
    with pytest.raises(ValueError):
        load_key(path)


def test_uncertain_unaccepted_creation_stops_without_replacement(tmp_path):
    server = Server()
    execute(tmp_path, server, target=3, concurrency=1, stop_after=1)
    store = Store(tmp_path)
    store.request(None, {'game_name': GAME})
    store.close()
    with pytest.raises(ValueError, match='ambiguous hand creation'):
        execute(tmp_path, server, target=3, resume=True)
    assert server.counter == 1


def test_rng_restoration_matches_uninterrupted_serial_play(tmp_path):
    uninterrupted, resumed = Server(), Server()
    execute(tmp_path / 'reference', uninterrupted, target=9, concurrency=1)
    execute(tmp_path / 'resumed', resumed, target=9, concurrency=1, stop_after=4)
    execute(tmp_path / 'resumed', resumed, target=9, concurrency=1, resume=True)
    assert uninterrupted.acts == resumed.acts


def test_missing_terminal_response_is_counted_without_fabricated_details(tmp_path):
    server = Server('terminal_lost')
    result = execute(tmp_path, server, target=5)
    assert result['completed'] == 5
    assert result['missing_terminal_records'] == 1
    assert result['detailed_terminal_records'] == 4
    assert result['server_run_aggregate']['hands'] == 5


def test_lagging_aggregate_does_not_lose_confirmed_completions(tmp_path):
    server = Server()
    execute(tmp_path, server, target=3, concurrency=1, stop_after=2)
    store = Store(tmp_path)
    delayed = server.results()
    delayed['total_hands'] = 0
    try:
        store.reconcile([], delayed)
        assert store.counts() == (2, 0, 2)
    finally:
        store.close()


def test_busy_hand_does_not_pause_other_hands(tmp_path):
    server = Server()
    async def run():
        store = Store(tmp_path)
        client = Client('private-test-key', transport=httpx.MockTransport(server))
        try:
            runner = Runner(client, store, CHECKPOINT, target=3, clock=lambda: 0)
            await runner.initialize()
            await runner.batch([(None, {'game_name': GAME}), (None, {'game_name': GAME})])
            snapshots = store.active()
            busy = snapshots[0]['hand_id']
            original = server.__call__
            def selective(request):
                if request.url.path == f'/hands/{busy}/act':
                    return httpx.Response(503, text='Service unavailable')
                return original(request)
            await client.close()
            client.http = httpx.AsyncClient(base_url='https://researcher.gtowizard.com', transport=httpx.MockTransport(selective))
            await runner.batch([(s, runner.decision(s)) for s in snapshots])
            assert str(busy) in runner.retry_deadlines
            assert all(str(s['hand_id']) not in runner.retry_deadlines for s in snapshots[1:])
        finally:
            await client.close()
            store.close()
    asyncio.run(run())


def test_operational_update_rejects_changed_policy_source(monkeypatch):
    from poker_bot.evaluation.gto_runner import compatible_runtime_update
    archive = subprocess.check_output(['git', 'archive', 'HEAD', 'src/poker_bot/agents',
                                       'src/poker_bot/env', 'src/poker_bot/evaluation'], cwd=CHECKPOINT.parents[1])
    digest = hashlib.sha256()
    with tarfile.open(fileobj=BytesIO(archive)) as tree:
        for member in sorted(tree.getmembers(), key=lambda item: item.name):
            if member.isfile() and member.name.endswith('.py'):
                digest.update(member.name.removeprefix('src/poker_bot/').encode())
                digest.update(tree.extractfile(member).read())
    previous = digest.hexdigest()
    assert compatible_runtime_update(previous)
    original = Path.read_bytes
    def changed(path):
        content = original(path)
        return content + b'\n# changed policy\n' if path.name == 'policy.py' else content
    monkeypatch.setattr(Path, 'read_bytes', changed)
    assert not compatible_runtime_update(previous)
