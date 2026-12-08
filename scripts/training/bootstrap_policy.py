#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Learn a visible-card heuristic before PPO; no existing policy weights are used."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import multiprocessing as mp
import os
from pathlib import Path
from random import Random
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

from poker_bot.agents import EncoderConfig, ObservationEncoder, PolicyAgent, HeuristicAgent, save_policy
from poker_bot.agents.network import ModelConfig
from poker_bot.env import Action, GameConfig, PokerEnv
from poker_bot.training.artifacts import atomic_json


def teacher_samples(seed, count):
    torch.set_num_threads(1)
    rng = Random(seed)
    encoder = ObservationEncoder(EncoderConfig(draw_features=True, strength_features=True))
    env, teacher = PokerEnv(GameConfig(starting_stacks=(400, 400))), HeuristicAgent()
    features, masks, labels = [], [], []
    while len(labels) < count:
        turn = env.reset(seed=rng.randrange(2**63), button=rng.randrange(2))
        while not turn.terminated and len(labels) < count:
            o = turn.observation
            encoded = encoder.encode_batch([o])
            label = teacher.act(o)
            features.append(encoded.features[0])
            masks.append(encoded.masks[0])
            labels.append(label)
            draw = rng.random()
            if draw < .65:
                action = Action.CHECK_CALL
            elif draw < .85:
                action = label
            else:
                action = rng.choice([i for i, legal in enumerate(o.legal_action_mask) if legal])
            turn = env.step(action)
    return np.asarray(features, dtype=np.float32), np.asarray(masks, dtype=bool), np.asarray(labels, dtype=np.int64)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--samples", type=int, default=100000)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grouped-prior", action="store_true")
    args = p.parse_args()
    if args.samples < 1000 or args.workers < 1:
        p.error("need at least 1000 samples and one worker")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        p.error("output directory must be empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    started = perf_counter()
    counts = [args.samples // args.workers + int(i < args.samples % args.workers) for i in range(args.workers)]
    seeds = [60_000_000 + args.seed * 100 + i for i in range(args.workers)]
    if args.workers == 1:
        chunks = [teacher_samples(seeds[0], counts[0])]
    else:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
            chunks = list(pool.map(teacher_samples, seeds, counts))
    arrays = [np.concatenate([c[i] for c in chunks]) for i in range(3)]
    # Separate deal-generation stream for supervised validation.
    test = teacher_samples(65_000_000 + args.seed, max(1000, args.samples // 10))
    del chunks
    encoder = ObservationEncoder(EncoderConfig(draw_features=True, strength_features=True))
    agent = PolicyAgent.untrained(seed=args.seed, model_seed=args.seed, device=args.device,
        encoder_config=encoder.config, model_config=ModelConfig(input_dim=encoder.input_dim,
                                                              separate_value_network=True))
    optimizer = torch.optim.Adam(agent.model.actor_parameters(), lr=3e-4, eps=1e-5)
    generator = torch.Generator().manual_seed(args.seed)
    data = [torch.from_numpy(x).to(args.device) for x in arrays]
    validation = [torch.from_numpy(x).to(args.device) for x in test]
    del arrays, test
    history = []
    for epoch in range(args.epochs):
        order = torch.randperm(args.samples, generator=generator)
        agent.model.train()
        losses = []
        for start in range(0, args.samples, 1024):
            indices = order[start:start + 1024].to(args.device)
            x, mask, target = [v[indices] for v in data]
            logits, _ = agent.model(x)
            logp = torch.log_softmax(logits.masked_fill(~mask, -torch.inf), -1).masked_fill(~mask, 0)
            prior = mask / mask.sum(-1, keepdim=True)
            if args.grouped_prior:
                groups = mask[:, :2].sum(-1, keepdim=True) + mask[:, 2:].any(-1, keepdim=True)
                prior = mask / groups
                prior[:, 2:] /= mask[:, 2:].sum(-1, keepdim=True).clamp_min(1)
            soft = .9 * torch.nn.functional.one_hot(target, 9) + .1 * prior
            loss = -(soft * logp).sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.model.actor_parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        agent.model.eval()
        with torch.inference_mode():
            logits, _ = agent.model(validation[0])
            prediction = logits.masked_fill(~validation[1], -torch.inf).argmax(-1)
            accuracy = float((prediction == validation[2]).float().mean())
        row = {"epoch": epoch + 1, "loss": float(np.mean(losses)), "validation_teacher_agreement": accuracy}
        history.append(row)
        print(json.dumps(row), flush=True)
    save_policy(agent, args.output_dir / "policy.pt")
    atomic_json(args.output_dir / "bootstrap.json", {"seed": args.seed, "samples": args.samples,
        "validation_samples": len(validation[2]), "teacher": HeuristicAgent().metadata,
        "label_smoothing": .1, "behavior": "65% check/call, 20% teacher, 15% uniform legal",
        "smoothing_prior": "uniform action types" if args.grouped_prior else "uniform legal actions",
        "source": "fresh weights; heuristic supervision, not an external solver",
        "encoder": encoder.metadata, "model": asdict(agent.model.config), "history": history,
        "elapsed_seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
