#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Run the frozen held-out suite, or its separate timing pilot, on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
from time import perf_counter

import torch

from poker_bot.evaluation.runtime import hardware
from poker_bot.agents import HeuristicAgent, RandomAgent, load_policy
from poker_bot.env import GameConfig
from poker_bot.evaluation import run_match
from poker_bot.training.artifacts import atomic_json

REPO = Path(__file__).resolve().parents[2]


def run_case(protocol, protocol_hash, index, output, *, pilot=False):
    opponent_count = len(protocol['opponents'])
    policy = protocol['policies'][index // opponent_count]
    opponent = protocol['opponents'][index % opponent_count]
    checkpoint = REPO / policy['checkpoint']
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != policy['sha256']:
        raise ValueError(f"checkpoint hash mismatch: {checkpoint}")
    hands = 1000 if pilot else protocol['hands']
    seed = 18_000_000 + index * 10_000 if pilot else opponent['deal_seed']
    experiment = {
        'protocol_sha256': protocol_hash, 'case_index': index, 'policy': policy['name'],
        'opponent': opponent['name'], 'pilot': pilot, 'hands': hands, 'deal_seed': seed,
        'checkpoint_sha256': policy['sha256'],
    }
    directory = output / f"{policy['name']}_vs_{opponent['name']}"
    report_path = directory / 'match.json'
    manifest_path = directory / 'artifacts.json'
    if report_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        existing = json.loads(report_path.read_text())
        if (manifest['files']['match.json'] != hashlib.sha256(report_path.read_bytes()).hexdigest()
                or existing['experiment'] != experiment or len(existing['hands']) != hands):
            raise ValueError(f"existing result is incompatible or corrupted: {directory}")
        print(json.dumps({'status': 'verified_existing', **experiment}), flush=True)
        return
    game = GameConfig(starting_stacks=(2 * protocol['stack_bb'],) * 2)

    def agents():
        return (load_policy(checkpoint, seed=opponent['agent_a_seed']),
                HeuristicAgent() if opponent['name'] == 'heuristic' else RandomAgent(opponent['agent_b_seed']))

    if pilot:
        run_match(*agents(), hands=100, seed=17_000_000 + index * 10_000, config=game,
                  record_actions=policy['name'] == 'selected')
    started = perf_counter()
    first, second = agents()
    loaded = perf_counter()
    report = run_match(first, second, hands=hands, seed=seed, config=game,
                       record_actions=policy['name'] == 'selected')
    elapsed = perf_counter() - loaded
    source = REPO / 'source.json'
    source_metadata = json.loads(source.read_text()) if source.exists() else {}
    report['experiment'] = experiment
    report['runtime'] = {
        **hardware(), 'hostname': socket.gethostname(), 'python': platform.python_version(),
        'torch_threads': torch.get_num_threads(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'load_seconds': loaded - started, 'match_seconds': elapsed, 'hands_per_second': hands / elapsed,
        'decisions_per_second': sum(row['decisions'] for row in report['hands']) / elapsed,
        'source_sha256': source_metadata.get('sha256'), 'source_revision': source_metadata.get('revision'),
        'warmup_hands': 100 if pilot else 0,
    }
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(report_path, report)
    atomic_json(manifest_path, {'files': {'match.json': hashlib.sha256(report_path.read_bytes()).hexdigest()}})
    print(json.dumps({'status': 'complete', **experiment, 'seconds': elapsed,
                      'bb_per_100': report['summary']['a']['bb_per_100']}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=REPO / 'configs/evaluation.json')
    parser.add_argument('--case-index', type=int)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    raw = args.protocol.read_bytes()
    protocol = json.loads(raw)
    count = len(protocol['policies']) * len(protocol['opponents'])
    if args.case_index is not None and not 0 <= args.case_index < count:
        parser.error(f'case-index must be between 0 and {count - 1}')
    if args.case_index is not None:
        indices = [args.case_index]
    else:
        indices = [index for index in range(count)
                   if not args.pilot or protocol['policies'][index // len(protocol['opponents'])]['name'] == 'selected']
    torch.set_num_threads(1)
    for index in indices:
        run_case(protocol, hashlib.sha256(raw).hexdigest(), index, args.output_dir, pilot=args.pilot)


if __name__ == '__main__':
    main()
