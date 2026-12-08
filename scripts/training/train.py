#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Train fixed-opponent or parallel checkpoint-pool PPO and save resumable updates."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
import signal
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch

from poker_bot.agents import save_policy
from poker_bot.agents.warm_start import warm_start_policy
from poker_bot.training import PPOConfig, PPOTrainer, load_training, save_training
from poker_bot.training.artifacts import atomic_json, save_generation, validate_policy


def _prepare_metrics(path, trainer):
    rows = []
    if path.exists():
        lines = path.read_text().splitlines()
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise ValueError("malformed metrics before final log line")
                break
            if row["update"] <= trainer.completed_updates:
                rows.append(row)
    if rows and [row["update"] for row in rows] != list(range(rows[0]["update"], rows[-1]["update"] + 1)):
        raise ValueError("metrics contain missing or repeated updates")
    if trainer.last_metrics is not None and (not rows or rows[-1]["update"] < trainer.completed_updates):
        rows.append(trainer.last_metrics)
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--resume", type=Path)
    initialization.add_argument("--init-policy", type=Path)
    parser.add_argument("--draw-features", action="store_true", default=None)
    parser.add_argument("--output-dir", type=Path)
    for name in ("updates", "seed", "threads", "num_envs", "rollout_steps", "epochs", "minibatch_size", "stack_bb",
                 "num_workers", "pool_interval", "pool_size", "validation_interval", "validation_hands", "checkpoint_interval"):
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    parser.add_argument("--device")
    parser.add_argument("--opponent", choices=("heuristic", "random", "self_play"))
    parser.add_argument("--target-kl", type=float)
    parser.add_argument("--validate", action="store_true", help="baseline validation for self-play runs")
    args = parser.parse_args()
    overrides = {name: getattr(args, name) for name in PPOConfig.__dataclass_fields__
                 if hasattr(args, name) and getattr(args, name) is not None}
    output = args.output_dir or (args.resume.parent if args.resume else Path("runs/ppo_fixed"))
    trainer = None
    stopping = []
    for name in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGUSR1", signal.SIGTERM)):
        signal.signal(name, lambda signum, frame: stopping.append(signum))
    try:
        same_run = args.resume and args.resume.resolve() == (output / "training_latest.pt").resolve()
        if output.exists() and any(output.iterdir()) and not same_run:
            raise ValueError("output directory is not empty; choose a new directory or resume its training_latest.pt")
        config = PPOConfig.from_json(args.config) if args.config else None
        torch.set_num_threads(overrides.get("threads", config.threads if config else 1))
        provenance = None
        if args.resume:
            trainer = load_training(args.resume, config=config, **overrides)
        else:
            resolved = replace(config or PPOConfig(), **overrides)
            agent = None
            if args.init_policy:
                agent, provenance = warm_start_policy(args.init_policy, draw_features=resolved.draw_features,
                                                       seed=resolved.seed, device=resolved.device)
            trainer = PPOTrainer(resolved, agent=agent)
        torch.set_num_threads(trainer.config.threads)
        output.mkdir(parents=True, exist_ok=True)
        if provenance is not None:
            atomic_json(output / "initialization.json", provenance)
        (output / "run_config.json").write_text(json.dumps(trainer.config.to_dict(), indent=2, allow_nan=False) + "\n")
        metadata = {"python": platform.python_version(), "platform": platform.platform(), "torch": str(torch.__version__),
                    "cuda": torch.version.cuda, "optimization_device": str(trainer.agent.device),
                    "rollout_device": "cpu" if trainer.collector else str(trainer.agent.device),
                    "hostname": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                    "slurm_cpus": os.environ.get("SLURM_CPUS_PER_TASK"), "source": os.environ.get("POKER_RELEASE"),
                    "gpu": torch.cuda.get_device_name(0) if trainer.agent.device.type == "cuda" else None}
        if Path("source.json").exists():
            source = json.loads(Path("source.json").read_text())
            metadata["source_sha256"] = source["sha256"]
            metadata["source_revision"] = source["revision"]
        if Path("/proc/cpuinfo").exists():
            metadata["cpu_model"] = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                                          if line.startswith("model name")), "unknown")
        metadata["cpu_affinity_count"] = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        atomic_json(output / "runtime.json", metadata)
        atomic_json(output / "status.json", {"state": "running", "completed_updates": trainer.completed_updates,
                                            "learner_decisions": trainer.learner_decisions})
        metrics_path = output / "metrics.jsonl"
        _prepare_metrics(metrics_path, trainer)
        initial = {key: value.detach().cpu().clone() for key, value in trainer.agent.model.state_dict().items()}
        started = perf_counter()
        if args.validate and not args.resume:
            save_policy(trainer.agent, output / "policy_000000.pt")
            row = validate_policy(trainer.agent, trainer.config, trainer.completed_updates)
            with (output / "validation.jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")
        while trainer.completed_updates < trainer.config.updates:
            if stopping:
                break
            iteration_started = perf_counter()
            metrics = trainer.step()
            validation_started = perf_counter()
            if args.validate and (trainer.completed_updates % trainer.config.validation_interval == 0
                                  or trainer.completed_updates == trainer.config.updates):
                row = validate_policy(trainer.agent, trainer.config, trainer.completed_updates)
                with (output / "validation.jsonl").open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
                metrics["validation_bb_per_100"] = {name: values["bb_per_100"] for name, values in row["opponents"].items()}
            metrics["validation_seconds"] = perf_counter() - validation_started
            saving_started = perf_counter()
            if trainer.collector:
                save_generation(trainer, output)
            else:
                save_training(trainer, output / "training_latest.pt")
                save_policy(trainer.agent, output / "policy_latest.pt")
            metrics["checkpoint_seconds"] = perf_counter() - saving_started
            metrics["iteration_seconds"] = perf_counter() - iteration_started
            metrics["decisions_per_second"] = metrics["learner_decisions"] / metrics["iteration_seconds"]
            serialized = json.dumps(metrics, allow_nan=False) + "\n"
            with metrics_path.open("a") as handle:
                handle.write(serialized)
            print(serialized, end="", flush=True)
        # Also regenerate an export when resuming an already-completed update.
        save_policy(trainer.agent, output / "policy_latest.pt")
        delta = sum((value.detach().cpu() - initial[key]).square().sum().item()
                    for key, value in trainer.agent.model.state_dict().items()) ** .5
        atomic_json(output / "status.json", {"state": "interrupted" if stopping else "complete",
                    "completed_updates": trainer.completed_updates, "learner_decisions": trainer.learner_decisions,
                    "elapsed_seconds": perf_counter() - started, "parameter_change_l2_this_invocation": delta,
                    "draw_input_weights_l2": trainer.agent.model.trunk[0].weight[:, -2:].detach().norm().item()
                    if trainer.config.draw_features and not trainer.config.strength_features else
                    trainer.agent.model.trunk[0].weight[:, [trainer.agent.encoder.feature_names.index(name)
                        for name in ("flush_draw", "straight_draw_outs")]].detach().norm().item()
                    if trainer.config.draw_features else None})
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        parser.error(str(error))
    finally:
        if trainer:
            trainer.close()


if __name__ == "__main__":
    main()
