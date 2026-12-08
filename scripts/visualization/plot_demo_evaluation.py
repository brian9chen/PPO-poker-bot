#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Export a slide-sized chart of the selected policy's three final metrics."""
import argparse
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "poker-matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


REPO = Path(__file__).resolve().parents[2]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path,
                        default=REPO / "docs/training/data/recovery_results.json")
    parser.add_argument("--output", type=Path,
                        default=REPO / "docs/presentation/demo/selected_model_metrics")
    args = parser.parse_args(argv)
    evidence = json.loads(args.results.read_text())
    selected = next(policy for policy in evidence["protocol"]["policies"]
                    if policy["sha256"] == evidence["model"]["sha256"])
    opponents = ("heuristic", "random")
    rows = [evidence["results"][selected["name"]][name] for name in opponents]
    hands = evidence["protocol"]["hands"]
    if not all(row["hands"] == hands for row in rows):
        raise ValueError("Chart requires the same final sample size for both opponents")

    ink, muted = "#142C42", "#52677A"
    colors = ("#167DA5", "#CD6933")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14,
                         "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": ink, "ytick.color": muted,
                         "svg.fonttype": "none"})
    fig = plt.figure(figsize=(16, 9), facecolor="#F2F6FA")
    fig.text(.05, .948, "POKER BOT  /  FINAL EVALUATION", fontsize=12,
             weight="bold", color=muted)
    fig.text(.05, .882, "Selected model vs. two poker baselines", fontsize=30,
             weight="bold")
    fig.text(.05, .831,
             f"Selected PPO policy  |  {hands:,} held-out hands per opponent  |  "
             f"{evidence['protocol']['stack_bb']} big-blind starting stacks", fontsize=15,
             color=muted)

    panels = (
        ("Profit", "Big blinds won per 100 hands", "bb_per_100", 1400,
         [0, 400, 800, 1200], "Higher = more profit"),
        ("Return variance", "Per-hand profit variance (BB²)", "variance_bb2", 6000,
         [0, 2000, 4000, 6000], "Higher = more variable outcomes"),
        ("Showdown win rate", "Win rate when cards are revealed", "showdown_win_rate", 1,
         [0, .25, .5, .75, 1], "Folds excluded; ties count as half a win"),
    )
    for index, (title, subtitle, metric, ymax, ticks, note) in enumerate(panels):
        left = .05 + index * .31
        fig.add_artist(FancyBboxPatch(
            (left, .216), .29, .557, boxstyle="round,pad=0.008,rounding_size=0.012",
            transform=fig.transFigure, facecolor="white", edgecolor="#DBE4EC",
            linewidth=.8, zorder=0))
        fig.text(left + .018, .727, title, fontsize=21, weight="bold")
        fig.text(left + .018, .69, subtitle, fontsize=12, color=muted)
        ax = fig.add_axes([left + .045, .327, .225, .318], facecolor="white")
        values = [row[metric] for row in rows]
        bars = ax.bar([0, 1], values, width=.48, color=colors, zorder=3)
        if metric == "bb_per_100":
            errors = [[value - row["ci95_bb_per_100"][0] for value, row in zip(values, rows)],
                      [row["ci95_bb_per_100"][1] - value for value, row in zip(values, rows)]]
            ax.errorbar([0, 1], values, yerr=errors, fmt="none", ecolor=ink,
                        capsize=5, linewidth=1.5, zorder=4)
        for bar, value, row in zip(bars, values, rows):
            if metric == "showdown_win_rate":
                label = f"{value:.2%}"
            else:
                label = f"{value:+,.2f}" if metric == "bb_per_100" else f"{value:,.2f}"
            top = row["ci95_bb_per_100"][1] if metric == "bb_per_100" else value
            ax.text(bar.get_x() + bar.get_width() / 2, top + ymax * .04,
                    label, ha="center", va="bottom", fontsize=17, weight="bold")
        ax.set(xlim=(-.6, 1.6), ylim=(0, ymax), yticks=ticks,
               xticks=[0, 1], xticklabels=["vs Heuristic", "vs Random"])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0)
                                    if metric == "showdown_win_rate"
                                    else StrMethodFormatter("{x:,.0f}"))
        ax.tick_params(axis="both", labelsize=12, length=0, pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E4EBF1", linewidth=.8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.text(left + .018, .264, note, fontsize=11.5, color=muted)
        if metric == "showdown_win_rate":
            fig.text(left + .018, .235,
                     f"Showdowns: {rows[0]['showdowns']:,} heuristic / {rows[1]['showdowns']:,} random",
                     fontsize=10.5, color=muted)

    fig.text(.05, .15, "The selected model is profitable against both baselines.",
             fontsize=21, weight="bold")
    fig.text(.05, .102,
             "Profit error bars: 95% confidence intervals over seat-swapped deal pairs. "
             "These baselines do not establish general poker strength.", fontsize=11.5,
             color=muted)
    fig.text(.05, .062, "Source: docs/training/data/recovery_results.json",
             fontsize=10.5, color=muted)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        path = args.output.with_suffix(f".{extension}")
        fig.savefig(path, dpi=240, facecolor=fig.get_facecolor())
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
