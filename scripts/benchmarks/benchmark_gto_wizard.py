#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Play a resumable fixed-model benchmark against GTO Wizard."""
import argparse
import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))


def deadline_timestamp(value):
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            raise ValueError('timezone required')
        return parsed.timestamp()
    except ValueError as error:
        raise argparse.ArgumentTypeError('deadline must be an ISO 8601 time with a timezone') from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'models/trained_policy.pt')
    parser.add_argument('--hands', type=int, default=10000)
    parser.add_argument('--concurrency', type=int, default=5)
    parser.add_argument('--seed', type=int, default=22000000)
    parser.add_argument('--env-file', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int, help='pause after this many total run hands for pilot inspection')
    parser.add_argument('--deadline', type=deadline_timestamp, help='stop API activity at this ISO 8601 time (timezone required)')
    parser.add_argument('--detach', action='store_true', help='launch under caffeinate with a detached session')
    args = parser.parse_args()
    if not 1 <= args.hands <= 10000 or not 1 <= args.concurrency <= 20 or args.seed < 0:
        parser.error('hands must be 1..10000, concurrency 1..20, and seed nonnegative')
    if args.stop_after is not None and not 1 <= args.stop_after <= args.hands:
        parser.error('stop-after must be within the target')
    args.output_dir = args.output_dir.resolve()
    if args.detach:
        if sys.platform != 'darwin':
            parser.error('--detach requires macOS caffeinate')
        args.output_dir.mkdir(parents=True, exist_ok=True)
        command = ['/usr/bin/caffeinate', '-is', sys.executable, str(Path(__file__).resolve()),
                   *(arg for arg in sys.argv[1:] if arg != '--detach')]
        with (args.output_dir / 'runner.log').open('a') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, env={**os.environ, 'PYTHONUNBUFFERED': '1'})
        (args.output_dir / 'launcher.pid').write_text(str(process.pid) + '\n')
        print(json.dumps({'launcher_pid': process.pid, 'output_dir': str(args.output_dir)}))
        return
    from poker_bot.evaluation.gto_client import Client, load_key
    from poker_bot.evaluation.gto_runner import Runner
    from poker_bot.evaluation.gto_store import Store
    async def execute():
        key = load_key(args.env_file)
        store = Store(args.output_dir)
        client = Client(key, args.concurrency)
        try:
            runner = Runner(client, store, args.checkpoint, target=args.hands, concurrency=args.concurrency,
                            seed=args.seed, stop_after=args.stop_after, resume=args.resume, deadline=args.deadline)
            await runner.run()
        finally:
            await client.close()
            store.close()
    try:
        asyncio.run(execute())
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
