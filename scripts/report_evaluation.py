#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Export compact held-out evidence and figures from a complete frozen suite."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from math import sqrt
from pathlib import Path
from statistics import mean, variance

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from poker_bot.env import Action
from poker_bot.training.artifacts import atomic_json

REPO = Path(__file__).resolve().parents[1]
STREETS = ['Preflop', 'Flop', 'Turn', 'River']


def paired_improvement(trained, initial):
    for first, second in zip(trained, initial, strict=True):
        if (first['deal_seed'], first['a_seat']) != (second['deal_seed'], second['a_seat']):
            raise ValueError('comparison requires identical deals and seats')
    differences = [((trained[i]['a_return_bb'] - initial[i]['a_return_bb'])
                    + (trained[i + 1]['a_return_bb'] - initial[i + 1]['a_return_bb'])) / 2
                   for i in range(0, len(trained), 2)]
    center = 100 * mean(differences)
    width = 196 * sqrt(variance(differences) / len(differences))
    return {'bb_per_100': center, 'ci95_bb_per_100': [center - width, center + width]}


def example_hands(report):
    rows = report['hands']
    chosen = []
    for label, candidates, key in (
        ('largest_showdown_loss', [row for row in rows if row['end_reason'] == 'showdown'
                                  and row['a_return_bb'] < 0], lambda row: -row['a_return_bb']),
        ('largest_postflop_fold', [row for row in rows if row['end_reason'] == 'fold'
                                  and row['a_return_bb'] < 0 and row['last_action_street'] > 0],
         lambda row: row['actions'][-1]['pot_bb']),
    ):
        if candidates:
            chosen.append({'selection': label, 'opponent': report['experiment']['opponent'],
                           **max(candidates, key=key)})
    return chosen


def decision_diagnostics(report):
    counts = {'pot_odds_threshold': 0.05, 'facing_bet_at_or_below_threshold': 0,
              'folds_at_or_below_threshold': 0, 'flush_draw_folds_at_or_below_threshold': 0}
    for row in report['hands']:
        hole = row['hole_cards'][row['a_seat']]
        for action in row['actions']:
            if (action['player'] != row['a_seat'] or action['call_bb'] <= 0
                    or action['call_bb'] / (action['pot_bb'] + action['call_bb']) > 0.05):
                continue
            counts['facing_bet_at_or_below_threshold'] += 1
            if action['action'] == Action.FOLD:
                counts['folds_at_or_below_threshold'] += 1
                if action['street'] in (1, 2) and any(
                    sum(card % 4 == suit for card in hole + action['board_cards']) == 4 for suit in range(4)
                ):
                    counts['flush_draw_folds_at_or_below_threshold'] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--protocol', type=Path, default=REPO / 'configs/evaluation.json')
    parser.add_argument('--output-dir', type=Path, default=REPO / 'docs/evaluation')
    parser.add_argument('--timing', type=Path)
    args = parser.parse_args()
    raw = args.protocol.read_bytes()
    protocol = json.loads(raw)
    protocol_hash = hashlib.sha256(raw).hexdigest()
    reports = {}
    for policy in protocol['policies']:
        for opponent in protocol['opponents']:
            name = f"{policy['name']}_vs_{opponent['name']}"
            directory = args.results / name
            report_path = directory / 'match.json'
            manifest = json.loads((directory / 'artifacts.json').read_text())
            if hashlib.sha256(report_path.read_bytes()).hexdigest() != manifest['files']['match.json']:
                raise ValueError(f'artifact hash mismatch: {name}')
            report = json.loads(report_path.read_text())
            if (report['experiment']['protocol_sha256'] != protocol_hash or report['experiment']['pilot']
                    or len(report['hands']) != protocol['hands']):
                raise ValueError(f'incomplete or mismatched final result: {name}')
            reports[(policy['name'], opponent['name'])] = report
    output = args.output_dir
    data = output / 'data'
    data.mkdir(parents=True, exist_ok=True)
    figures = output / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    summaries = [{key: value for key, value in report.items() if key != 'hands'} for report in reports.values()]
    improvements = {opponent['name']: paired_improvement(reports[('selected', opponent['name'])]['hands'],
                                                        reports[('initial', opponent['name'])]['hands'])
                    for opponent in protocol['opponents']}
    atomic_json(data / 'evaluation_results.json', {
        'protocol_sha256': protocol_hash, 'reports': summaries,
        'selected_minus_initial': improvements, 'gto_wizard': protocol['gto_wizard'],
        'selected_decision_diagnostics': {
            opponent['name']: decision_diagnostics(reports[('selected', opponent['name'])])
            for opponent in protocol['opponents']},
    })
    fields = ['policy', 'opponent', 'hand_index', 'pair_index', 'deal_seed', 'a_seat',
              'a_return_bb', 'end_reason', 'last_action_street']
    with (data / 'evaluation_returns.csv.gz').open('wb') as binary:
        with gzip.GzipFile(filename='', fileobj=binary, mode='wb', mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for (policy, opponent), report in reports.items():
                    for row in report['hands']:
                        writer.writerow({'policy': policy, 'opponent': opponent,
                                         **{name: row[name] for name in fields[2:]}})
    examples = [case for opponent in protocol['opponents']
                for case in example_hands(reports[('selected', opponent['name'])])]
    atomic_json(data / 'evaluation_cases.json', examples)
    if args.timing:
        atomic_json(data / 'selected_policy_timing.json', json.loads(args.timing.read_text()))

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, len(protocol['opponents']), figsize=(10, 4), squeeze=False)
    colors = ['#7b8794', '#087f8c', '#d28a25', '#b64b55']
    names = [policy['name'] for policy in protocol['policies']]
    for ax, opponent in zip(axes[0], protocol['opponents']):
        rows = [reports[(name, opponent['name'])] for name in names]
        values = [row['summary']['a']['bb_per_100'] for row in rows]
        errors = [[values[i] - row['metrics']['a']['ci95_bb_per_100'][0] for i, row in enumerate(rows)],
                  [row['metrics']['a']['ci95_bb_per_100'][1] - values[i] for i, row in enumerate(rows)]]
        ax.bar(names, values, yerr=np.maximum(errors, 0), capsize=4, color=colors)
        ax.axhline(0, color='#444444', linewidth=0.8)
        ax.set(title=f"Against {opponent['name']}", ylabel='Profit (bb/100)')
        ax.grid(axis='y', alpha=0.2)
    fig.suptitle('Held-out results: 10,000 hands per matchup; paired-deal 95% intervals')
    fig.tight_layout()
    fig.savefig(figures / 'evaluation_results.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(protocol['opponents']), figsize=(10, 4), squeeze=False)
    for ax, opponent in zip(axes[0], protocol['opponents']):
        report = reports[('selected', opponent['name'])]
        counts = report['action_counts_by_street']['a']
        bottom = np.zeros(4)
        for label, kinds, color in [('Fold', ['fold'], '#b64b55'), ('Check / call', ['check', 'call'], '#7b8794'),
                                   ('Bet / raise', ['bet', 'raise'], '#087f8c')]:
            values = [100 * sum(counts[str(street)].get(kind, 0) for kind in kinds)
                      / max(1, sum(counts[str(street)].values())) for street in range(4)]
            ax.bar(STREETS, values, bottom=bottom, label=label, color=color)
            bottom += values
        for street in range(4):
            ax.text(street, 102, f"n={sum(counts[str(street)].values()):,}", ha='center', fontsize=8)
        ax.set(title=f"Selected policy against {opponent['name']}", ylabel='Share of decisions (%)', ylim=(0, 114))
    fig.legend(*axes[0, 1].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
    fig.suptitle('Action frequencies by street (conditional on reaching a decision)')
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(figures / 'evaluation_actions.png', dpi=180)
    plt.close(fig)
    print(json.dumps({'matchups': len(reports), 'total_hands': sum(len(r['hands']) for r in reports.values()),
                      'selected_minus_initial': improvements, 'example_hands': len(examples)}, indent=2))


if __name__ == '__main__':
    main()
