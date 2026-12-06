# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import asdict
from importlib.metadata import version

from poker_bot.agents import Agent, ENCODER_SCHEMA_VERSION
from poker_bot.env import ACTION_SCHEMA_VERSION, OBSERVATION_SCHEMA_VERSION, GameConfig, PokerEnv


def _returns(rows: list[dict], agent: str) -> dict:
    total = sum(row[f"{agent}_return_bb"] for row in rows)
    return {"hands": len(rows), "total_bb": total, "bb_per_100": 100 * total / len(rows)}


def run_match(
    agent_a: Agent, agent_b: Agent, *, hands: int = 1000, seed: int = 0,
    config: GameConfig | None = None,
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
    metadata = {name: getattr(agent, "metadata", {"type": type(agent).__name__}) for name, agent in zip(("a", "b"), agents)}
    for pair in range(hands // 2):
        deal_seed = seed + pair
        for a_seat in (0, 1):
            seated = agents if a_seat == 0 else agents[::-1]
            turn = env.reset(seed=deal_seed, button=0)
            decisions = 0
            while not turn.terminated:
                action = seated[turn.player_to_act].act(turn.observation)
                turn = env.step(action)
                decisions += 1
            rows.append({
                "hand_index": len(rows), "pair_index": pair, "deal_seed": deal_seed,
                "a_seat": a_seat, "button": 0, "decisions": decisions,
                "a_return_bb": turn.rewards_bb[a_seat], "b_return_bb": turn.rewards_bb[1 - a_seat],
            })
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
        },
        "game_config": asdict(game), "agents": metadata,
        "schemas": {"observation": OBSERVATION_SCHEMA_VERSION, "action": ACTION_SCHEMA_VERSION, "encoder": ENCODER_SCHEMA_VERSION},
        "library_versions": {name: version(name) for name in ("pokerkit", "numpy", "torch")},
        "summary": summary, "hands": rows,
    }
