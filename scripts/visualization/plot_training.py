#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Export PPO diagnostics and fixed-opponent validation curves."""
import argparse
import json
from pathlib import Path
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "poker-matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(4, 2, figsize=(12, 13), constrained_layout=True)
    metrics = [("policy_loss", "Policy loss"), ("value_loss", "Value loss (BB²)"),
               ("entropy", "Action entropy"), ("approximate_kl", "Approximate KL"),
               ("clip_fraction", "Clip fraction"), ("gradient_norm", "Gradient norm before clipping")]
    for run in args.runs:
        label = run.parent.name if run.name == "training" else run.name
        rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        x = [row["total_learner_decisions"] / 1e6 for row in rows]
        for axis, (name, title) in zip(axes.flat, metrics):
            values = [row.get("action_entropy", row["entropy"]) if name == "entropy" else row[name] for row in rows]
            axis.plot(x, values, label=label, linewidth=1)
            axis.set_title(title)
        axes[3, 0].plot(x, [row.get("decisions_per_second", row["learner_decisions"] / row["step_seconds"])
                            for row in rows], label=label)
        validation = run / "validation.jsonl"
        if validation.exists():
            by_update = {row["update"]: row["total_learner_decisions"] / 1e6 for row in rows}
            by_update[0] = 0
            checks = [json.loads(line) for line in validation.read_text().splitlines()]
            for opponent in ("heuristic", "random"):
                xs, ys, errors = [], [], []
                for check in checks:
                    if check["update"] not in by_update:
                        continue
                    result = check["opponents"][opponent]
                    pairs = result["pair_mean_returns_bb"]
                    xs.append(by_update[check["update"]])
                    ys.append(result["bb_per_100"])
                    errors.append(1.96 * np.std(pairs, ddof=1) / np.sqrt(len(pairs)) * 100 if len(pairs) > 1 else 0)
                axes[3, 1].errorbar(xs, ys, yerr=errors, label=f"{label}: {opponent}", marker=".", capsize=2)
    if any((run / "run_config.json").exists() and json.loads((run / "run_config.json").read_text()).get("reward_scale", 1) != 1
           for run in args.runs):
        axes[0, 1].set_title("Value loss (scaled training reward units²)")
    axes[1, 0].set_title("Nine-action entropy (including action-type runs)")
    axes[3, 0].set_title("End-to-end learner decisions/second")
    axes[3, 1].set_title("Validation bb/100 (approximate 95% intervals)")
    for axis in axes.flat:
        axis.set_xlabel("Learner decisions within run (millions)")
        axis.grid(alpha=.2)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize="small")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
