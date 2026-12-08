#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Measure full-size self-play updates, bounded memory, and checkpoint overhead."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from poker_bot.agents import PolicyAgent
from poker_bot.training import PPOConfig, PPOTrainer
from poker_bot.training.artifacts import atomic_json, save_generation, validate_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timed", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--cell-seconds", type=float, default=480)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    config = PPOConfig.from_json("configs/ppo_self_play.json")
    report = {"hardware": {"host": platform.node(), "platform": platform.platform(), "torch": str(torch.__version__),
                           "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda},
              "config": replace(config, seed=123).to_dict(), "warmup": args.warmup, "timed": args.timed, "repeats": args.repeats, "cells": []}
    # Fast cases run first so a slower serial baseline cannot delay useful measurements.
    cases = [("cuda", 16), ("cpu", 16), ("cuda", 8), ("cpu", 8), ("cpu", 4), ("cpu", 1)]
    for device, workers in cases:
        for trial in range(args.repeats):
            output = args.output_dir / f"{device}-{workers}-{trial}"
            output.mkdir(exist_ok=True)
            cell_started = perf_counter()
            settings = replace(config, device=device, num_workers=workers, seed=123,
                               updates=args.warmup + args.timed)
            rows = []
            with PPOTrainer(settings) as trainer:
                for identifier in range(1, 4):
                    trainer.pool.promote(PolicyAgent.untrained(model_seed=identifier), identifier)
                while trainer.completed_updates < settings.updates:
                    started = perf_counter()
                    metrics = trainer.step()
                    saving = perf_counter()
                    save_generation(trainer, output)
                    metrics["checkpoint_seconds"] = perf_counter() - saving
                    metrics["iteration_seconds"] = perf_counter() - started
                    with (output / "metrics.jsonl").open("a") as handle:
                        handle.write(json.dumps(metrics) + "\n")
                    if trainer.completed_updates > args.warmup:
                        rows.append(metrics)
                    if perf_counter() - cell_started >= args.cell_seconds:
                        break
                validation_started = perf_counter()
                validate_policy(trainer.agent, settings, trainer.completed_updates)
                validation_seconds = perf_counter() - validation_started
            durations = [row["iteration_seconds"] for row in rows]
            cell = {"device": device, "workers": workers, "trial": trial, "timed_updates": len(rows),
                    "capped": len(rows) < args.timed, "validation_seconds": validation_seconds,
                    "mean_update_seconds": float(np.mean(durations)) if durations else None,
                    "p90_update_seconds": float(np.percentile(durations, 90)) if durations else None,
                    "decisions_per_second": sum(row["learner_decisions"] for row in rows) / sum(durations) if rows else None,
                    "coordinator_peak_rss_mib": max((row["coordinator_peak_rss_mib"] for row in rows), default=0),
                    "worker_peak_rss_mib_sum": max((row["collection_profile"]["worker_peak_rss_mib_sum"] for row in rows), default=0),
                    "rollout_bytes": max((row["rollout_bytes"] for row in rows), default=0),
                    "disk_bytes": sum(path.stat().st_size for path in output.iterdir()),
                    "mean_optimization_seconds": float(np.mean([row["update_seconds"] for row in rows])) if rows else None,
                    "mean_collection_seconds": float(np.mean([row["collection_seconds"] for row in rows])) if rows else None}
            report["cells"].append(cell)
            atomic_json(args.output_dir / "benchmark.json", report)
            print(json.dumps(cell), flush=True)


if __name__ == "__main__":
    main()
