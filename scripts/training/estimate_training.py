#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Estimate equal-seed campaign work from measured full-update and pilot timings."""
import argparse
import json
import math
from pathlib import Path
import statistics


def estimate(benchmark, pilot, device, workers):
    cells = [cell for cell in benchmark["cells"] if cell["device"] == device and cell["workers"] == workers
             and cell["timed_updates"] >= 3]
    if len(cells) != benchmark["repeats"]:
        raise ValueError("all benchmark repeats need at least three measured updates")
    rows = [json.loads(line) for line in (pilot / "metrics.jsonl").read_text().splitlines()]
    runtime = json.loads((pilot / "runtime.json").read_text())
    config = json.loads((pilot / "run_config.json").read_text())
    workload = ("num_envs", "rollout_steps", "epochs", "minibatch_size", "stack_bb", "opponent", "gamma", "gae_lambda",
                "learning_rate", "clip_range", "value_coefficient", "entropy_coefficient", "target_kl", "pool_size", "pool_interval")
    if any(config[name] != benchmark["config"][name] for name in workload) or config["num_workers"] != workers:
        raise ValueError("pilot workload must match the selected production configuration")
    steady = rows[3:]
    if not steady:
        raise ValueError("pilot must contain more than three updates")
    pilot_mean = statistics.mean(row["iteration_seconds"] - row.get("validation_seconds", 0) for row in steady)
    validation = max([cell["validation_seconds"] for cell in cells]
                     + [row.get("validation_seconds", 0) for row in rows])
    typical = max(statistics.mean(cell["mean_update_seconds"] for cell in cells), pilot_mean) + validation / config["validation_interval"]
    conservative = 1.2 * (max(max(cell["p90_update_seconds"] for cell in cells), pilot_mean)
                          + validation / config["validation_interval"])
    scenarios = []
    for concurrent in (1, 2, 3):
        waves = math.ceil(3 / concurrent)
        updates = min(916, max(0, math.floor((6 * 3600 / waves - 120) / conservative)))
        scenarios.append({"concurrent_jobs": concurrent, "waves": waves, "updates_per_seed": updates,
                          "minimum_decisions_per_seed": updates * config["rollout_steps"],
                          "typical_hours_per_seed": (120 + updates * typical) / 3600,
                          "conservative_hours_per_seed": (120 + updates * conservative) / 3600,
                          "conservative_campaign_compute_hours": waves * (120 + updates * conservative) / 3600})
    return {"device": device, "workers": workers, "cpus_per_job": workers + 1, "memory_gib_per_job": 32,
            "gpu_per_job": int(device == "cuda"), "hardware": benchmark["hardware"], "pilot_runtime": runtime,
            "typical_seconds_per_update": typical, "conservative_seconds_per_update": conservative,
            "measured_validation_seconds": validation, "pilot_updates": len(rows), "scenarios": scenarios,
            "queue_wait": "Not included; refresh Slurm --test-only estimates immediately before launch.",
            "limitation": "Later policy/opponent behavior can change simulation cost; this is a work-budget estimate, not convergence."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = estimate(json.loads(args.benchmark.read_text()), args.pilot, args.device, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
