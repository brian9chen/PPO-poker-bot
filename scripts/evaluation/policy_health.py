#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Public-information counterfactual probes; diagnostics, not solver labels."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from pokerkit import Card, Deck
import torch

from poker_bot.agents import load_policy
from poker_bot.env import Action, GameConfig, PokerEnv
from poker_bot.training.artifacts import atomic_json

_IDS = {c: i for i, c in enumerate(Deck.STANDARD)}


def cards(text):
    return tuple(_IDS[c] for c in Card.parse(text))


def policy_health(agent):
    rows = []
    for sizing in (Action.QUARTER_POT, Action.HALF_POT, Action.POT):
        env = PokerEnv(GameConfig(starting_stacks=(400, 400)))
        t = env.reset(seed=42)
        t = env.step(Action.POT)
        t = env.step(Action.CHECK_CALL)
        t = env.step(sizing)
        base = replace(t.observation, board_cards=cards("Qh7c2d"))
        hands = (("set", "QsQd"), ("top_pair", "AcQd"), ("underpair", "8s8h"), ("air", "5s4d"))
        observations = [replace(base, hole_cards=cards(hand)) for _, hand in hands]
        batch = agent.infer_batch(observations)
        for i, (name, _) in enumerate(hands):
            p = batch.probabilities[i]
            rows.append({"bet_size": sizing.name, "hand": name, "pot_odds": base.pot_odds,
                         "fold": float(p[0]), "call": float(p[1]), "raise": float(p[2:].sum()),
                         "entropy": float(batch.entropy[i])})
    separation = [rows[i + 3]["fold"] - rows[i]["fold"] for i in (0, 4, 8)]
    board_cases = (("set", "Qh7c2d"), ("underpair", "AhKc2d"), ("overpair", "Jh7c2d"))
    board_observations = [replace(base, hole_cards=cards("QdQs"), board_cards=cards(board))
                          for _, board in board_cases]
    board_batch = agent.infer_batch(board_observations)
    board_rows = [{"case": name, "hole": "QdQs", "board": board,
                   "fold": float(p[0]), "call": float(p[1]), "raise": float(p[2:].sum())}
                  for (name, board), p in zip(board_cases, board_batch.probabilities)]
    env = PokerEnv(GameConfig(starting_stacks=(400, 400)))
    env.reset(seed=42)
    shove = env.step(Action.ALL_IN).observation
    preflop = (("aces", "AhAd"), ("ace_king", "AsKd"), ("seven_deuce", "7c2d"))
    preflop_batch = agent.infer_batch([replace(shove, hole_cards=cards(hand)) for _, hand in preflop])
    preflop_rows = [{"hand": name, "fold": float(p[0]), "call": float(p[1])}
                   for (name, _), p in zip(preflop, preflop_batch.probabilities)]
    return {"checkpoint": agent.checkpoint, "purpose": "Counterfactual validation diagnostics; not optimal-action labels",
            "board": "Qh7c2d", "rows": rows, "mean_air_minus_set_fold_probability": float(np.mean(separation)),
            "mean_set_fold_probability": float(np.mean([rows[i]["fold"] for i in (0, 4, 8)])),
            "mean_top_pair_continue_probability": float(np.mean([1 - rows[i]["fold"] for i in (1, 5, 9)])),
            "same_hole_different_boards": board_rows,
            "preflop_facing_shove": preflop_rows,
            "board_probability_l1_set_underpair": float(np.abs(board_batch.probabilities[0]
                                                                - board_batch.probabilities[1]).sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    report = policy_health(load_policy(args.checkpoint))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
