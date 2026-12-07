# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Single-process durable request and hand journal."""
import fcntl
import json
from pathlib import Path
import sqlite3
import time


def dump(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':'))


class Store:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = (self.directory / 'runner.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise ValueError('another runner already holds this run directory') from None
        self.db = sqlite3.connect(self.directory / 'journal.sqlite3')
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS hands (id INTEGER PRIMARY KEY, snapshot TEXT NOT NULL, done INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY, hand_id INTEGER, before_state TEXT,
                payload TEXT NOT NULL, outcome TEXT NOT NULL DEFAULT 'pending', error TEXT, created REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS decisions (hand_id INTEGER, history TEXT, data TEXT NOT NULL,
                PRIMARY KEY(hand_id, history));
            CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, time REAL, kind TEXT, data TEXT);
        ''')

    def close(self):
        self.db.close()
        fcntl.flock(self.lock, fcntl.LOCK_UN)
        self.lock.close()

    def get(self, key, default=None):
        row = self.db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, key, value):
        self.db.execute('INSERT OR REPLACE INTO meta VALUES (?, ?)', (key, dump(value)))

    def event(self, kind, data):
        self.db.execute('INSERT INTO events(time, kind, data) VALUES (?, ?, ?)', (time.time(), kind, dump(data)))

    def counts(self):
        rows = dict(self.db.execute('SELECT done, COUNT(*) FROM hands GROUP BY done').fetchall())
        observed = rows.get(1, 0)
        completed = self.get('synced_completed', 0) + observed - self.get('synced_observed', 0)
        return completed, rows.get(0, 0), observed

    def active(self):
        return [json.loads(r[0]) for r in self.db.execute('SELECT snapshot FROM hands WHERE done=0 ORDER BY id')]

    def pending(self):
        return self.db.execute("SELECT * FROM requests WHERE outcome='pending' ORDER BY id").fetchall()

    def request(self, snapshot, payload):
        with self.db:
            cursor = self.db.execute('INSERT INTO requests(hand_id, before_state, payload, created) VALUES (?, ?, ?, ?)',
                                     (snapshot['hand_id'] if snapshot else None,
                                      dump(snapshot) if snapshot else None, dump(payload), time.time()))
        return cursor.lastrowid

    def save_hand(self, snapshot):
        hand_id = snapshot['hand_id']
        done = bool(snapshot['game_state']['is_hand_over'])
        old = self.db.execute('SELECT done FROM hands WHERE id=?', (hand_id,)).fetchone()
        if old and old[0] and not done:
            raise ValueError('server returned an already completed hand as active')
        self.db.execute('INSERT OR REPLACE INTO hands VALUES (?, ?, ?)', (hand_id, dump(snapshot), int(done)))

    def response(self, request_id, snapshot):
        with self.db:
            self.save_hand(snapshot)
            self.db.execute("UPDATE requests SET outcome='received' WHERE id=?", (request_id,))
            self.event('response', {'request_id': request_id, 'response': snapshot})
            self.set('last_success_at', time.time())

    def request_error(self, request_id, error):
        with self.db:
            self.db.execute('UPDATE requests SET error=? WHERE id=?', (dump(error), request_id))
            self.event('request_error', {'request_id': request_id, **error})

    def decision(self, hand_id, history):
        row = self.db.execute('SELECT data FROM decisions WHERE hand_id=? AND history=?', (hand_id, dump(history))).fetchone()
        return json.loads(row[0]) if row else None

    def save_decision(self, hand_id, history, data, rng):
        with self.db:
            self.db.execute('INSERT INTO decisions VALUES (?, ?, ?)', (hand_id, dump(history), dump(data)))
            self.set('rng', rng)

    def reconcile(self, remote, results):
        """Call only with all POSTs settled; unresolved unchanged actions stay pending."""
        completed = results['total_hands'] - self.get('baseline')['total_hands']
        counted, _, observed = self.counts()
        local = {s['hand_id']: s for s in self.active()}
        active = {s['hand_id']: s for s in remote}
        missing = set(local) - set(active)
        # Terminal responses are authoritative while asynchronous aggregate scoring catches up.
        if not missing:
            completed = max(completed, counted)
        pending = self.pending()
        pending_acts = {r['hand_id'] for r in pending if r['hand_id'] is not None}
        creates = [r for r in pending if r['hand_id'] is None]
        unknown_active = set(active) - set(local)
        new_completed = completed - counted
        if new_completed < len(missing):
            raise ValueError('server totals have not accounted for disappeared hands')
        if not missing <= pending_acts:
            raise ValueError('a hand disappeared without a pending action; account may be in use elsewhere')
        uncertain_creates = []
        for request in creates:
            error = json.loads(request['error']) if request['error'] else {}
            if not (error.get('definitely_rejected') or error.get('status') in (429, 502, 503, 504)):
                uncertain_creates.append(request)
        accepted_creates = new_completed - len(missing) + len(unknown_active)
        if accepted_creates != len(uncertain_creates):
            raise ValueError('ambiguous hand creation or unexpected account activity; refusing to create replacements')
        unresolved = []
        with self.db:
            for request in self.pending():
                old = json.loads(request['before_state']) if request['before_state'] else None
                error = json.loads(request['error']) if request['error'] else {}
                rejected = error.get('definitely_rejected') or error.get('status') in (429, 502, 503, 504)
                if old and old['hand_id'] in active:
                    previous = old['game_state']['action_history']
                    current = active[old['hand_id']]['game_state']['action_history']
                    if current[:len(previous)] != previous:
                        raise ValueError('recovered action history changed its existing prefix')
                    if current == previous and not rejected:
                        unresolved.append(request['id'])
                        continue
                self.db.execute("UPDATE requests SET outcome='reconciled' WHERE id=?", (request['id'],))
            for hand_id in missing:
                self.db.execute('UPDATE hands SET done=2 WHERE id=?', (hand_id,))
            for snapshot in remote:
                self.save_hand(snapshot)
            self.set('synced_completed', completed)
            self.set('synced_observed', observed)
            self.set('server_results', results)
            self.event('reconciliation', {'completed': completed, 'active_ids': sorted(active),
                                          'missing_terminal_ids': sorted(missing), 'unresolved': unresolved})
        if unresolved:
            raise ValueError('ambiguous action is unchanged on the server; refusing to replay without an idempotency guarantee')

    def export_hands(self):
        target = self.directory / 'hands.jsonl'
        with target.open('w') as output:
            for row in self.db.execute('SELECT id, snapshot, done FROM hands ORDER BY id'):
                output.write(dump({'hand_id': row['id'], 'record_status': ('active', 'terminal', 'terminal_response_missing')[row['done']],
                                   'response': json.loads(row['snapshot'])}) + '\n')

        with (self.directory / 'decisions.jsonl').open('w') as output:
            for row in self.db.execute('SELECT hand_id, history, data FROM decisions ORDER BY rowid'):
                output.write(dump({'hand_id': row['hand_id'], 'history_before': json.loads(row['history']),
                                   **json.loads(row['data'])}) + '\n')
