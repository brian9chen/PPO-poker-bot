# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Bounded asynchronous benchmark with durable, conservative recovery."""
import asyncio
import base64
from collections import Counter
from contextlib import suppress
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
from io import BytesIO
import subprocess
import tarfile
import json
import math
import os
import platform
from importlib.metadata import version
from pathlib import Path
import signal
import statistics
import time

import httpx
import torch

from poker_bot.agents import load_policy
from .gto_adapter import GAME, SCHEMA_VERSION, api_action, chips, observe
from .gto_client import APIError
from .gto_store import dump


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def source_hash():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for directory in ('agents', 'env', 'evaluation'):
        for path in sorted((root / directory).glob('*.py')):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def compatible_runtime_update(previous_source):
    """Allow operational fixes only when a committed prior tree proves policy code unchanged."""
    root = Path(__file__).resolve().parents[3]
    paths = ['src/poker_bot/' + name for name in ('agents', 'env', 'evaluation')]
    try:
        revisions = subprocess.check_output(['git', 'log', '-20', '--format=%H', '--', *paths], cwd=root, text=True).splitlines()
        current_policy = hashlib.sha256()
        for directory in ('agents', 'env', 'evaluation'):
            for path in sorted((root / 'src/poker_bot' / directory).glob('*.py')):
                if directory != 'evaluation' or path.name == 'gto_adapter.py':
                    current_policy.update(str(path.relative_to(root / 'src/poker_bot')).encode())
                    current_policy.update(path.read_bytes())
        for revision in revisions:
            archive = subprocess.check_output(['git', 'archive', revision, *paths], cwd=root)
            full, policy = hashlib.sha256(), hashlib.sha256()
            with tarfile.open(fileobj=BytesIO(archive)) as tree:
                for member in sorted(tree.getmembers(), key=lambda m: m.name):
                    if not member.isfile() or not member.name.endswith('.py'):
                        continue
                    relative = member.name.removeprefix('src/poker_bot/')
                    contents = tree.extractfile(member).read()
                    full.update(relative.encode())
                    full.update(contents)
                    if not relative.startswith('evaluation/') or relative == 'evaluation/gto_adapter.py':
                        policy.update(relative.encode())
                        policy.update(contents)
            if full.hexdigest() == previous_source:
                return policy.digest() == current_policy.digest()
    except (OSError, subprocess.CalledProcessError, tarfile.TarError):
        pass
    return False


def retry_delay(value, attempt):
    if value:
        try:
            return max(1, float(value))
        except ValueError:
            with suppress(ValueError, TypeError):
                return max(1, parsedate_to_datetime(value).timestamp() - time.time())
    return min(60, 2 ** min(attempt + 1, 6))


class Runner:
    def __init__(self, client, store, checkpoint, *, target=10000, concurrency=5, seed=22000000,
                 stop_after=None, resume=False, sleep=asyncio.sleep, clock=time.time, deadline=None):
        self.client, self.store, self.sleep, self.clock = client, store, sleep, clock
        self.deadline = deadline
        self.retry_deadlines = store.get('retry_deadlines', {})
        self.retry_attempts = store.get('retry_attempts', {})
        self.target, self.concurrency, self.seed = target, concurrency, seed
        self.limit = min(target, stop_after) if stop_after is not None else target
        self.resume = resume
        torch.set_num_threads(1)
        self.agent = load_policy(checkpoint, device='cpu', seed=seed, deterministic=False)
        self.settings = {'target': target, 'seed': seed, 'game': GAME, 'adapter_schema': SCHEMA_VERSION,
                         'checkpoint_sha256': self.agent.checkpoint['sha256'], 'source_sha256': source_hash(),
                         'key_sha256': hashlib.sha256(client.key.encode()).hexdigest()}
        self.status, self.error, self.stopping = 'starting', None, False
        self.started = time.time()
        self.start_count = store.counts()[0]
        self.retries = store.get('retries', 0)

    def log(self, event, **fields):
        print(dump({'time': datetime.now(timezone.utc).isoformat(), 'event': event, **fields}), flush=True)

    async def read(self, method):
        attempt = 0
        while True:
            try:
                return await method()
            except APIError as error:
                if not error.transient:
                    raise
                delay = retry_delay(error.retry_after, attempt)
            except (httpx.TransportError, json.JSONDecodeError):
                delay = retry_delay(None, attempt)
            self.status = 'waiting_for_api'
            self.retries += 1
            self.log('read_retry', delay_seconds=delay)
            await self.sleep(delay)
            attempt += 1

    async def initialize(self):
        existing = self.store.get('settings')
        if existing:
            if not self.resume:
                raise ValueError('existing journal requires --resume')
            changed = {key for key in self.settings if self.settings[key] != existing.get(key)}
            decisions = self.store.db.execute('SELECT COUNT(*) FROM decisions').fetchone()[0]
            actions = self.store.db.execute('SELECT outcome, error FROM requests WHERE hand_id IS NOT NULL').fetchall()
            only_rejected_actions = bool(actions) and self.store.counts()[0] == 0 and all(
                row['error'] and json.loads(row['error']).get('status') in (429, 502, 503, 504)
                and row['outcome'] == 'pending' for row in actions)
            if changed == {'source_sha256'} and (decisions == 0 or only_rejected_actions or compatible_runtime_update(existing['source_sha256'])):
                with self.store.db:
                    self.store.event('compatible_source_update', {'old': existing['source_sha256'], 'new': self.settings['source_sha256']})
                    self.store.set('settings', self.settings)
            elif changed:
                raise ValueError(f'resume settings changed: {sorted(changed)}')
            rng = self.store.get('rng')
            if rng:
                self.agent._rng.set_state(torch.tensor(list(base64.b64decode(rng)), dtype=torch.uint8))
            await self.reconcile()
        else:
            if self.resume:
                raise ValueError('cannot resume without an existing journal')
            results = await self.read(self.client.results)
            unfinished = await self.read(self.client.unfinished)
            if unfinished:
                raise ValueError('new benchmark requires no pre-existing unfinished hands')
            with self.store.db:
                self.store.set('settings', self.settings)
                self.store.set('baseline', results)
                self.store.set('server_results', results)
                self.store.set('created_at', time.time())
                self.store.event('started', {'settings': {k: v for k, v in self.settings.items() if k != 'key_sha256'},
                                             'baseline': results})
            self.log('baseline', completed_hands=results['total_hands'])
        manifest = {key: value for key, value in self.settings.items() if key != 'key_sha256'}
        manifest.update(checkpoint=self.agent.checkpoint, created_at_utc=datetime.fromtimestamp(
            self.store.get('created_at'), timezone.utc).isoformat(), python=platform.python_version(),
            platform=platform.platform(), deadline_utc=self.deadline_utc,
            library_versions={name: version(name) for name in ('torch', 'numpy', 'pokerkit', 'httpx')})
        atomic_json(self.store.directory / 'manifest.json', manifest)
        self.status = 'running'
        self.write_progress()

    async def reconcile(self, require_totals=False):
        self.status = 'reconciling'
        attempt = 0
        while True:
            remote = await self.read(self.client.unfinished)
            results = await self.read(self.client.results)
            try:
                self.store.reconcile(remote, results)
            except ValueError as error:
                if 'not accounted' not in str(error) or attempt == 4:
                    raise
                attempt += 1
                await self.sleep(2)
                continue
            if require_totals and results['total_hands'] - self.store.get('baseline')['total_hands'] < self.store.counts()[0]:
                self.status = 'waiting_for_results'
                await self.sleep(30)
                continue
            return

    async def post(self, snapshot, payload):
        request_id = self.store.request(snapshot, payload)
        path = f"/hands/{snapshot['hand_id']}/act" if snapshot else '/hands'
        try:
            response = await self.client.request('POST', path, payload)
            # Validate structural/terminal data before considering the request received.
            if type(response['hand_id']) is not int or not isinstance(response['game_state']['is_hand_over'], bool):
                raise ValueError('invalid hand response')
            if response['game_state']['is_hand_over']:
                for field in ('winnings', 'aivat_score'):
                    value = response['game_state'][field]
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                        raise ValueError('invalid terminal winnings/AIVAT')
            self.store.response(request_id, response)
            return None
        except APIError as error:
            data = {'kind': 'api', 'status': error.status, 'message': str(error),
                    'definitely_rejected': error.rejected or not error.transient,
                    'retry_after': error.retry_after}
        except (httpx.TransportError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            data = {'kind': type(error).__name__, 'message': str(error).replace(self.client.key, '[REDACTED]'),
                    'definitely_rejected': isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))}
        data['hand_id'] = snapshot['hand_id'] if snapshot else None
        self.store.request_error(request_id, data)
        return data

    def decision(self, snapshot):
        hand_id, state = snapshot['hand_id'], snapshot['game_state']
        observation = observe(snapshot)
        existing = self.store.decision(hand_id, state['action_history'])
        if existing:
            return existing['payload']
        batch = self.agent.infer_batch([observation])
        action = int(batch.actions[0])
        payload = api_action(observation, action)
        data = {'action_id': action, 'payload': payload, 'probabilities': batch.probabilities[0].tolist(),
                'position': 'button' if observation.player == observation.button else 'big_blind',
                'street': observation.street, 'pot_bb': observation.pot / observation.big_blind,
                'call_bb': observation.call_amount / observation.big_blind}
        rng = base64.b64encode(self.agent._rng.get_state().numpy().tobytes()).decode()
        self.store.save_decision(hand_id, state['action_history'], data, rng)
        return payload

    @staticmethod
    def retry_key(snapshot):
        return str(snapshot['hand_id']) if snapshot else 'create'

    async def batch(self, work):
        errors = [error for error in await asyncio.gather(*(self.post(snapshot, payload) for snapshot, payload in work)) if error]
        error_keys = {str(error['hand_id']) if error['hand_id'] is not None else 'create' for error in errors}
        for key in {self.retry_key(snapshot) for snapshot, _ in work} - error_keys:
            self.retry_deadlines.pop(key, None)
            self.retry_attempts.pop(key, None)
        if errors:
            for error in errors:
                self.log('post_error', **error)
            fatal = [e for e in errors if e.get('status') not in (None, 429, 500, 502, 503, 504)]
            if fatal:
                raise RuntimeError(fatal[0]['message'])
            self.retries += len(errors)
            for key in error_keys:
                attempt = self.retry_attempts.get(key, 0)
                self.retry_attempts[key] = attempt + 1
                relevant = [e for e in errors if (str(e['hand_id']) if e['hand_id'] is not None else 'create') == key]
                delay = max(retry_delay(e.get('retry_after'), attempt) for e in relevant)
                self.retry_deadlines[key] = self.clock() + delay
                self.log('retry_scheduled', scope=key, delay_seconds=delay)
            with self.store.db:
                self.store.set('retry_deadlines', self.retry_deadlines)
                self.store.set('retry_attempts', self.retry_attempts)
            await self.reconcile()

    def summary(self, detailed=True):
        completed, active, observed = self.store.counts()
        elapsed = max(time.time() - self.started, 0.001)
        rate = max(0, completed - self.start_count) / elapsed
        values, aivats, positions = [], [], Counter()
        by_position, by_ending = {}, {}
        decision_positions = {}
        if detailed:
            for row in self.store.db.execute('SELECT hand_id, data FROM decisions'):
                decision_positions[row['hand_id']] = json.loads(row['data'])['position']
        for row in self.store.db.execute('SELECT snapshot FROM hands WHERE done=1') if detailed else ():
            snapshot = json.loads(row[0])
            bb = max(map(chips, snapshot['game']['blinds']))
            values.append(snapshot['game_state']['winnings'] / bb)
            aivats.append(snapshot['game_state']['aivat_score'] / bb)
            position = decision_positions.get(snapshot['hand_id'])
            if position is None:
                from .gto_adapter import seat
                users = [p for p in snapshot['game_state']['players'] if p['name'] in ('user', self.store.get('baseline', {}).get('bot_name'))]
                position = ('button' if seat(users[0]['position']) else 'big_blind') if len(users) == 1 else 'unknown'
            ending = 'fold' if 'f' in snapshot['game_state']['action_history'] else 'showdown'
            for groups, key in ((by_position, position), (by_ending, ending)):
                groups.setdefault(key, []).append(values[-1])
        action_counts = Counter()
        for row in self.store.db.execute('SELECT data FROM decisions') if detailed else ():
            data = json.loads(row[0])
            action_counts[f"{data['street']}:{data['action_id']}"] += 1
            positions[data['position']] += 1
        metrics = {}
        for label, series in (('raw', values), ('aivat', aivats)):
            if series:
                center = 100 * statistics.mean(series)
                se = 100 * statistics.stdev(series) / math.sqrt(len(series)) if len(series) > 1 else None
                metrics[label] = {'bb_per_100': center, 'standard_error_bb_per_100': se,
                                  'ci95_bb_per_100': [center - 1.96 * se, center + 1.96 * se] if se is not None else None}
        baseline, server = self.store.get('baseline', {}), self.store.get('server_results', {})
        aggregate = None
        if server and server['total_hands'] > baseline['total_hands']:
            n = server['total_hands'] - baseline['total_hands']
            first = self.store.db.execute('SELECT snapshot FROM hands LIMIT 1').fetchone()
            bb = max(map(chips, json.loads(first[0])['game']['blinds'])) if first else 100
            aggregate = {'hands': n, 'raw_bb_per_100': 100 * (server['chips_won_loss'] - baseline['chips_won_loss']) / (n * bb),
                         'aivat_bb_per_100': 100 * (server['aivat_score'] - baseline['aivat_score']) / (n * bb)}
            if baseline['total_hands'] == 0:
                se = server['aivat_std_bb_per_100']
                center = server['aivat_score_bb_per_100']
                aggregate.update(aivat_standard_error_bb_per_100=se,
                                 aivat_ci95_bb_per_100=[center - 1.96 * se, center + 1.96 * se])
        return {'status': self.status, 'error': self.error, 'pid': os.getpid(), 'updated_at_utc': datetime.now(timezone.utc).isoformat(),
                'deadline_utc': self.deadline_utc,
                'target': self.target, 'completed': completed, 'active': active, 'detailed_terminal_records': observed,
                'missing_terminal_records': completed - observed, 'retries': self.retries,
                'last_success_at_utc': datetime.fromtimestamp(self.store.get('last_success_at', self.started), timezone.utc).isoformat(),
                'elapsed_seconds_this_process': elapsed, 'hands_per_second_this_process': rate,
                'eta_seconds': (self.target - completed) / rate if rate else None,
                'model_sha256': self.settings['checkpoint_sha256'], 'source_sha256': self.settings['source_sha256'],
                'game': GAME, 'concurrency': self.concurrency, 'device': 'cpu', 'torch_threads': 1,
                'metrics_for_observed_hands': metrics, 'decisions_by_position': dict(positions),
                'returns_by_position': {k: {'hands': len(v), 'bb_per_100': 100 * statistics.mean(v)} for k, v in by_position.items()},
                'returns_by_ending': {k: {'hands': len(v), 'bb_per_100': 100 * statistics.mean(v),
                                        'wins': sum(x > 0 for x in v), 'ties': v.count(0)} for k, v in by_ending.items()},
                'actions_by_street_and_preset': dict(action_counts), 'server_run_aggregate': aggregate,
                'baseline_api_results': baseline, 'latest_api_results': server}

    def write_progress(self):
        with self.store.db:
            self.store.set('retries', self.retries)
        atomic_json(self.store.directory / 'progress.json', self.summary(detailed=False))

    async def heartbeat(self):
        while True:
            await self.sleep(30)
            self.write_progress()
            completed, active, _ = self.store.counts()
            self.log('progress', completed=completed, target=self.target, active=active, status=self.status)

    def stop(self):
        self.stopping = True
        self.status = 'draining'

    @property
    def deadline_utc(self):
        return datetime.fromtimestamp(self.deadline, timezone.utc).isoformat() if self.deadline is not None else None

    async def run(self):
        if self.deadline is None:
            return await self._run()
        deadline_scope = asyncio.timeout(max(0, self.deadline - self.clock()))
        try:
            async with deadline_scope:
                return await self._run()
        except TimeoutError:
            if not deadline_scope.expired():
                raise
            self.status, self.error = 'deadline_reached', None
            self.write_results()
            self.write_progress()
            self.log(self.status, completed=self.store.counts()[0], target=self.target)
            return self.summary()

    def write_results(self):
        self.store.export_hands()
        summary = self.summary()
        atomic_json(self.store.directory / 'summary.json', summary)
        metrics = summary['metrics_for_observed_hands']
        completed = summary['completed']
        lines = ['# GTO Wizard benchmark', '', f'Status: **{self.status}**. Completed **{completed:,}/{self.target:,}** hands.', '',
                 f'Model SHA-256: `{self.settings["checkpoint_sha256"]}`.',
                 f'Detailed terminal records: {summary["detailed_terminal_records"]:,}; missing terminal responses: {summary["missing_terminal_records"]:,}.', '',
                 '| Metric | bb/100 | Approximate 95% interval |', '|---|---:|---|']
        for label, metric in metrics.items():
            interval = metric['ci95_bb_per_100']
            interval_text = f'[{interval[0]:.2f}, {interval[1]:.2f}]' if interval else 'Unavailable'
            lines.append(f'| {label} | {metric["bb_per_100"]:.2f} | {interval_text} |')
        if self.status == 'deadline_reached':
            lines += ['', f'API deadline reached at {self.deadline_utc}; {summary["active"]} unfinished hands remain journaled.',
                      'Requests pending at the deadline are not replayed. API aggregate scoring may lag the local records.']
        lines += ['', 'Intervals use independent observed hands. Missing terminal records are excluded from these intervals;',
                  'the API aggregate and its coverage are retained separately in `summary.json`.', '',
                  'This is an external evaluation of a frozen policy. No training or checkpoint reselection was performed.', '']
        (self.store.directory / 'report.md').write_text('\n'.join(lines))

    async def _run(self):
        heartbeat = None
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, self.stop)
        try:
            await self.initialize()
            heartbeat = asyncio.create_task(self.heartbeat())
            while True:
                completed, active, _ = self.store.counts()
                if completed > self.target:
                    raise ValueError('server hand count exceeded target; possible concurrent account use')
                if not active and (completed >= self.limit or self.stopping):
                    break
                made_request = False
                slots = min(self.concurrency - active, self.limit - completed - active)
                if slots > 0 and not self.stopping and self.clock() >= self.retry_deadlines.get('create', 0):
                    self.status = 'running'
                    await self.batch([(None, {'game_name': GAME}) for _ in range(slots)])
                    made_request = True
                active_hands = [snapshot for snapshot in self.store.active()
                                if self.clock() >= self.retry_deadlines.get(str(snapshot['hand_id']), 0)][:self.concurrency]
                if active_hands:
                    work = [(snapshot, self.decision(snapshot)) for snapshot in active_hands]
                    self.status = 'running'
                    await self.batch(work)
                    made_request = True
                self.write_progress()
                if not made_request:
                    deadlines = [deadline for deadline in self.retry_deadlines.values() if deadline > self.clock()]
                    self.status = 'waiting_for_api'
                    await self.sleep(min(30, max(0.1, min(deadlines) - self.clock())) if deadlines else 1)
            await self.reconcile(require_totals=True)
            completed, active, _ = self.store.counts()
            if active:
                raise ValueError('server still has unfinished hands after drain')
            if completed > self.target:
                raise ValueError('reconciled count exceeded target')
            self.status = 'complete' if completed == self.target else 'pilot_complete' if completed >= self.limit else 'stopped'
            self.write_results()
            self.log(self.status, completed=completed, target=self.target)
            return self.summary()
        except Exception as error:
            self.status, self.error = 'failed', str(error).replace(self.client.key, '[REDACTED]')
            with self.store.db:
                self.store.event('failed', {'error': self.error})
            self.store.export_hands()
            self.log('failed', error=self.error)
            raise
        finally:
            if heartbeat:
                heartbeat.cancel()
                with suppress(asyncio.CancelledError):
                    await heartbeat
            self.write_progress()
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.remove_signal_handler(sig)
