# Generated with OpenAI Codex; see ATTRIBUTION.md.
from collections import Counter
from copy import deepcopy
from time import perf_counter

import numpy as np

from poker_bot.agents import HeuristicAgent, RandomAgent, PolicyAgent
from poker_bot.agents.baselines import LooseAgent
from poker_bot.agents.checkpoints import _policy_from_payload, _policy_payload


class OpponentPool:
    def __init__(self, agent, capacity):
        self.capacity = capacity
        self.entries = [{"id": "policy_000000", "policy": _policy_payload(agent)}]

    def promote(self, agent, update):
        self.entries.append({"id": f"policy_{update:06d}", "policy": _policy_payload(agent)})
        if len(self.entries) > self.capacity:
            self.entries = self.entries[:1] + self.entries[-(self.capacity - 1):]

    def restore(self, entries):
        if not isinstance(entries, list) or not 1 <= len(entries) <= self.capacity:
            raise ValueError("invalid opponent pool size")
        ids = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                raise ValueError("invalid opponent pool entry")
            _policy_from_payload(entry["policy"])
            ids.append(entry["id"])
        if ids[0] != "policy_000000" or len(set(ids)) != len(ids):
            raise ValueError("invalid opponent pool identifiers")
        self.entries = deepcopy(entries)


class OpponentSampler:
    def __init__(self, profile="legacy"):
        if profile not in ("legacy", "recovery"):
            raise ValueError("unknown opponent mixture")
        self.profile = profile
        self.entries = []
        self.cache = {}
        self.seconds = 0.0
        self.counts = Counter()

    def sync(self, entries):
        self.entries = entries
        ids = {entry["id"] for entry in entries}
        self.cache = {key: value for key, value in self.cache.items() if key in ids}
        self.seconds = 0.0
        self.counts.clear()

    def __call__(self, seed):
        rng = np.random.default_rng(seed)
        draw = rng.random()
        if self.profile == "recovery" and draw < .8:
            if draw < .3:
                agent, identifier = HeuristicAgent(), "heuristic"
            elif draw < .55:
                agent, identifier = RandomAgent(seed), "random"
            else:
                agent, identifier = LooseAgent(seed), "loose"
        elif self.profile == "legacy" and draw < .2:
            agent = HeuristicAgent()
            identifier = "heuristic"
        else:
            entries = self.entries[:-1]
            threshold = .95 if self.profile == "recovery" else .6
            entry = (self.entries[-1] if draw < threshold or not entries else entries[int(rng.integers(len(entries)))])
            identifier = entry["id"]
            if identifier not in self.cache:
                self.cache[identifier] = _policy_from_payload(entry["policy"])
            agent = self.cache[identifier]
        self.counts[identifier] += 1
        return _TimedOpponent(agent, seed, identifier, self)


class _TimedOpponent:
    def __init__(self, agent, seed, identifier, sampler):
        self.agent, self.opponent_id, self.sampler = agent, identifier, sampler
        # Cached weights are shared, but each simultaneous hand owns its sampling RNG.
        import torch
        self.rng = torch.Generator(device="cpu").manual_seed(seed)

    def act(self, observation):
        started = perf_counter()
        if isinstance(self.agent, PolicyAgent):
            self.agent._rng = self.rng
        result = self.agent.act(observation)
        self.sampler.seconds += perf_counter() - started
        return result
