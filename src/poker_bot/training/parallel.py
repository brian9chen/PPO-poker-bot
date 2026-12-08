# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import fields
import multiprocessing as mp
import os
import pickle
import resource
import sys
from time import perf_counter
import traceback
from pathlib import Path

import numpy as np
import torch

from poker_bot.agents.checkpoints import _policy_from_payload
from poker_bot.env import GameConfig
from poker_bot.env.gymnasium import PokerGymEnv

from .config import PPOConfig
from .rollouts import CollectedRollout, RolloutBatch, collect_rollout
from .self_play import OpponentSampler


def peak_rss_mib():
    if sys.platform == "linux":
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)


def job_memory_mib():
    """Read the whole Slurm job's cgroup, counting shared pages once."""
    if sys.platform != "linux":
        return {}
    try:
        relative = next(line.split(":", 2)[2] for line in Path("/proc/self/cgroup").read_text().splitlines()
                        if line.startswith("0::"))
        group = Path("/sys/fs/cgroup") / relative.lstrip("/")
        for candidate in (group, *group.parents):
            if candidate.name.startswith("job_") or candidate.parent.name == "slurmstepd.scope":
                return {"job_memory_current_mib": int((candidate / "memory.current").read_text()) / 1024**2,
                        "job_memory_peak_mib": int((candidate / "memory.peak").read_text()) / 1024**2}
    except (OSError, StopIteration, ValueError):
        pass
    return {}


class _Worker:
    def __init__(self, config, index, policy, state):
        self.config = config
        self.agent = _policy_from_payload(policy, seed=(config.seed ^ 0xC011EC7) + index)
        self.sampler = OpponentSampler(config.opponent_mix)
        self.envs = []
        seeds = np.random.SeedSequence(config.seed).spawn(config.num_envs)
        count = config.num_envs // config.num_workers
        game = GameConfig(starting_stacks=(2 * config.stack_bb,) * 2)
        for global_index in range(index * count, (index + 1) * count):
            env = PokerGymEnv(game, opponent=config.opponent, encoder=self.agent.encoder,
                              initial_button=global_index % 2,
                              opponent_factory=self.sampler if config.opponent == "self_play" else None)
            env.np_random = np.random.default_rng(seeds[global_index])
            self.envs.append(env)
        if state is not None:
            if len(state["environments"]) != count:
                raise ValueError("worker environment count does not match checkpoint")
            self.agent._rng.set_state(state["sampling"])
            for env, boundary in zip(self.envs, state["environments"]):
                env.restore_boundary(boundary)

    def collect(self, policy, entries, target):
        self.agent.model.load_state_dict(policy["state_dict"])
        self.sampler.sync(entries)
        result = collect_rollout(self.agent, self.envs, target,
                                 gamma=self.config.gamma, gae_lambda=self.config.gae_lambda,
                                 reward_scale=self.config.reward_scale)
        state = {"sampling": self.agent._rng.get_state(),
                 "environments": [env.boundary_state() for env in self.envs]}
        stats = {**result.timings, "opponent_inference_seconds": self.sampler.seconds,
                 "simulation_encoding_seconds": max(0.0, result.timings["environment_seconds"] - self.sampler.seconds),
                 "peak_rss_mib": peak_rss_mib(), "opponent_counts": dict(self.sampler.counts)}
        return result, state, stats


def _child(connection, config, index):
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    worker = None
    try:
        while True:
            command = pickle.loads(connection.recv_bytes())
            if command is None:
                return
            policy, entries, target, state = command
            if worker is None:
                worker = _Worker(config, index, policy, state)
            result = worker.collect(policy, entries, target)
            connection.send_bytes(pickle.dumps((True, result), protocol=5))
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send_bytes(pickle.dumps((False, traceback.format_exc()), protocol=5))
        except (OSError, EOFError):
            pass
    finally:
        connection.close()


class ParallelCollector:
    """Persistent CPU collectors; no CUDA context or unfinished hand crosses a boundary."""

    def __init__(self, config: PPOConfig):
        self.config, self.states, self.local = config, None, None
        self.children = []

    def restore(self, states):
        if self.children or self.local is not None:
            raise RuntimeError("cannot restore a running collector")
        if states is not None:
            if not isinstance(states, list) or len(states) != self.config.num_workers:
                raise ValueError("worker count does not match checkpoint")
            for index, state in enumerate(states):
                # Validate boundaries and generators without starting processes.
                if len(state["environments"]) != self.config.num_envs // self.config.num_workers:
                    raise ValueError("worker environment count does not match checkpoint")
                torch.Generator().set_state(state["sampling"])
                for boundary in state["environments"]:
                    PokerGymEnv().restore_boundary(boundary)
        self.states = states

    def collect(self, policy, entries):
        started = perf_counter()
        config = self.config
        targets = [config.rollout_steps // config.num_workers + int(i < config.rollout_steps % config.num_workers)
                   for i in range(config.num_workers)]
        states = self.states or [None] * config.num_workers
        if config.num_workers == 1:
            if self.local is None:
                self.local = _Worker(config, 0, policy, states[0])
            results = [self.local.collect(policy, entries, targets[0])]
        else:
            if not self.children:
                context = mp.get_context("spawn")
                for index in range(config.num_workers):
                    parent, child = context.Pipe()
                    process = context.Process(target=_child, args=(child, config, index), daemon=True)
                    process.start()
                    child.close()
                    self.children.append((parent, process))
            try:
                for index, (pipe, _) in enumerate(self.children):
                    pipe.send_bytes(pickle.dumps((policy, entries, targets[index], states[index]), protocol=5))
                results = []
                deadline = perf_counter() + 600
                for pipe, process in self.children:
                    while not pipe.poll(.1):
                        if not process.is_alive() or perf_counter() > deadline:
                            raise RuntimeError(f"collector worker failed or timed out (exit={process.exitcode})")
                    ok, result = pickle.loads(pipe.recv_bytes())
                    if not ok:
                        raise RuntimeError(f"collector worker failed:\n{result}")
                    results.append(result)
            except BaseException:
                self.close()
                raise
        self.states = [result[1] for result in results]
        batch = RolloutBatch(**{field.name: np.concatenate([getattr(result[0].batch, field.name) for result in results])
                                for field in fields(RolloutBatch)})
        outcomes = [row for result in results for row in result[0].outcomes]
        timings = {name: sum(result[2][name] for result in results) for name in (
            "learner_inference_seconds", "opponent_inference_seconds", "simulation_encoding_seconds")}
        elapsed = perf_counter() - started
        timings.update({"worker_seconds": sum(result[0].seconds for result in results),
                        "worker_peak_rss_mib_sum": sum(result[2]["peak_rss_mib"] for result in results),
                        "dispatch_merge_wait_seconds": max(0.0, elapsed - max(result[0].seconds for result in results))})
        from collections import Counter
        counts = Counter()
        for result in results:
            counts.update(result[2]["opponent_counts"])
        timings["opponent_counts"] = dict(counts)
        return CollectedRollout(batch, outcomes, sum(result[0].truncated_episodes for result in results), elapsed, timings)

    def close(self):
        for pipe, process in self.children:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
            pipe.close()
        self.children.clear()

    def __del__(self):
        self.close()
