# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import asdict
from importlib.metadata import version
from math import sqrt
from statistics import mean, variance

from poker_bot.agents import Agent, ENCODER_SCHEMA_VERSION
from poker_bot.env import ACTION_SCHEMA_VERSION, OBSERVATION_SCHEMA_VERSION, GameConfig, PokerEnv


def _returns(rows: list[dict], agent: str) -> dict:
    total = sum(row[f"{agent}_return_bb"] for row in rows)
    return {"hands": len(rows), "total_bb": total, "bb_per_100": 100 * total / len(rows)}


def match_metrics(rows: list[dict], agent: str = "a") -> dict:
    """Treat each pair of seat-swapped hands as one independent sampling unit."""
    returns = [row[f"{agent}_return_bb"] for row in rows]
    pairs = [(returns[index] + returns[index + 1]) / 2 for index in range(0, len(rows), 2)]
    center = 100 * mean(pairs)
    half_width = 196 * sqrt(variance(pairs) / len(pairs)) if len(pairs) > 1 else None
    showdown_returns = [value for row, value in zip(rows, returns) if row["end_reason"] == "showdown"]
    wins = sum(value > 0 for value in showdown_returns)
    ties = showdown_returns.count(0)
    return {
        "variance_bb2": variance(returns), "paired_deals": len(pairs),
        "ci95_bb_per_100": [center - half_width, center + half_width] if half_width is not None else None,
        "showdowns": len(showdown_returns), "showdown_wins": wins,
        "showdown_losses": len(showdown_returns) - wins - ties, "showdown_ties": ties,
        "showdown_win_rate": (wins + 0.5 * ties) / len(showdown_returns) if showdown_returns else None,
        "fold_wins": sum(row["end_reason"] == "fold" and value > 0 for row, value in zip(rows, returns)),
        "fold_losses": sum(row["end_reason"] == "fold" and value < 0 for row, value in zip(rows, returns)),
    }


def run_match(
    agent_a: Agent, agent_b: Agent, *, hands: int = 1000, seed: int = 0,
    config: GameConfig | None = None, record_actions: bool = False,
) -> dict:
    """Play paired deals with fresh stacks; supply fresh seeded agents for replay."""
    if type(hands) is not int or hands <= 0 or hands % 2:
        raise ValueError("hands must be a positive even integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    game = config or GameConfig()
    env = PokerEnv(game)
    rows = []
    agents = (agent_a, agent_b)
    action_counts = {name: {str(street): {} for street in range(4)} for name in ("a", "b")}
    metadata = {name: getattr(agent, "metadata", {"type": type(agent).__name__}) for name, agent in zip(("a", "b"), agents)}
    for pair in range(hands // 2):
        deal_seed = seed + pair
        for a_seat in (0, 1):
            seated = agents if a_seat == 0 else agents[::-1]
            turn = env.reset(seed=deal_seed, button=0)
            decisions = 0
            trace = []
            while not turn.terminated:
                action = seated[turn.player_to_act].act(turn.observation)
                if record_actions:
                    observation = turn.observation
                    trace.append({
                        "player": observation.player, "street": observation.street,
                        "board_cards": observation.board_cards, "pot_bb": observation.pot / game.big_blind,
                        "call_bb": observation.call_amount / game.big_blind,
                        "stack_bb": observation.stacks[observation.player] / game.big_blind,
                        "action": int(action),
                        "raise_to_bb": (observation.raise_to[action] / game.big_blind
                                        if observation.raise_to[action] is not None else None),
                    })
                turn = env.step(action)
                decisions += 1
            outcome = env.hand_outcome()
            for record in outcome.history:
                if record.kind != "blind":
                    counts = action_counts["a" if record.player == a_seat else "b"][str(record.street)]
                    counts[record.kind] = counts.get(record.kind, 0) + 1
            row = {
                "hand_index": len(rows), "pair_index": pair, "deal_seed": deal_seed,
                "a_seat": a_seat, "button": 0, "decisions": decisions,
                "a_return_bb": turn.rewards_bb[a_seat], "b_return_bb": turn.rewards_bb[1 - a_seat],
                "end_reason": outcome.reason, "last_action_street": outcome.last_action_street,
            }
            if record_actions:
                row.update(hole_cards=outcome.hole_cards, board_cards=outcome.board_cards, actions=trace)
            rows.append(row)
    summary = {name: _returns(rows, name) for name in ("a", "b")}
    summary["a_by_position"] = {
        name: _returns([row for row in rows if row["a_seat"] == seat], "a")
        for name, seat in (("button", 0), ("big_blind", 1))
    }
    summary["b_by_position"] = {
        name: _returns([row for row in rows if row["a_seat"] != seat], "b")
        for name, seat in (("button", 0), ("big_blind", 1))
    }
    return {
        "protocol": {
            "name": "paired_deals_v1", "hands": hands, "seed": seed,
            "button": 0, "fresh_stacks_each_hand": True,
            "agent_rng": "fresh seeded agents supplied by caller; streams continue across hands",
            "ci_method": "95% normal interval over paired-deal mean returns; unavailable with one pair",
            "showdown_win_rate": "(showdown wins + 0.5 * ties) / showdowns; null with no showdowns",
            "record_actions": record_actions,
        },
        "game_config": asdict(game), "agents": metadata,
        "schemas": {"observation": OBSERVATION_SCHEMA_VERSION, "action": ACTION_SCHEMA_VERSION, "encoder": max(row.get("encoder_schema_version", ENCODER_SCHEMA_VERSION) for row in metadata.values())},
        "library_versions": {name: version(name) for name in ("pokerkit", "numpy", "torch")},
        "summary": summary, "metrics": {name: match_metrics(rows, name) for name in ("a", "b")},
        "action_counts_by_street": action_counts, "hands": rows,
    }
