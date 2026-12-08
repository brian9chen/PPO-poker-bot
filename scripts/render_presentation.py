#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Render matching 4K demo and technical slides from project evidence."""
import argparse
from pathlib import Path

from plot_demo_evaluation import main as render_evaluation

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


REPO = Path(__file__).resolve().parents[1]
INK, MUTED = "#142C42", "#52677A"
BLUE, ORANGE = "#167DA5", "#CD6933"
BACKGROUND, BORDER = "#F2F6FA", "#DBE4EC"
PALE_BLUE, PALE_ORANGE = "#EAF5FA", "#FCF0E8"


def text(fig, x, y, content, size=15, color=INK, bold=False, **kwargs):
    return fig.text(x, y, content, fontsize=size, color=color,
                    weight="bold" if bold else "normal", **kwargs)


def box(fig, x, y, width, height, fill="white", edge=BORDER, radius=.012):
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        transform=fig.transFigure, facecolor=fill, edgecolor=edge,
        linewidth=.8, zorder=0)
    fig.add_artist(patch)


def arrow(fig, start, end, color=MUTED, route=None):
    points = [start, *(route or []), end]
    if len(points) > 2:
        fig.add_artist(plt.Line2D(
            [point[0] for point in points[:-1]], [point[1] for point in points[:-1]],
            transform=fig.transFigure, color=color, linewidth=1.8, zorder=1))
    fig.add_artist(FancyArrowPatch(
        points[-2], points[-1], arrowstyle="-|>", mutation_scale=16,
        transform=fig.transFigure, color=color, linewidth=1.8, zorder=1,
        shrinkA=2, shrinkB=3))


def slide(section, title, subtitle):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14,
                         "text.color": INK, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(16, 9), facecolor=BACKGROUND)
    text(fig, .05, .948, f"POKER BOT  /  {section}", 12, MUTED, True)
    text(fig, .05, .882, title, 30, bold=True)
    text(fig, .05, .831, subtitle, 15, MUTED)
    return fig


def footer(fig, takeaway, note, source):
    text(fig, .05, .15, takeaway, 21, bold=True)
    text(fig, .05, .102, note, 11.5, MUTED)
    text(fig, .05, .062, f"Source: {source}", 10.5, MUTED)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(path)


def playing_card(fig, x, y, rank, suit=None, hidden=False):
    box(fig, x, y, .054, .115, PALE_BLUE if hidden else "white", radius=.005)
    color = ORANGE if suit in ("♦", "♥") else INK
    text(fig, x + .027, y + .069, "?" if hidden else rank, 23,
         MUTED if hidden else color, True, ha="center", va="center")
    if suit:
        text(fig, x + .027, y + .025, suit, 20, color, ha="center", va="center")


def motivation(path):
    fig = slide("PROJECT MOTIVATION", "Learning to make decisions with hidden information",
                "Can a compact neural network learn useful heads-up Texas Hold’em strategy through self-play?")
    for left, title in ((.05, "Hidden information"), (.36, "Uncertain outcomes"),
                        (.67, "A strategy to learn")):
        box(fig, left, .216, .29, .557)
        text(fig, left + .018, .727, title, 21, bold=True)

    playing_card(fig, .087, .525, "A", "♠")
    playing_card(fig, .154, .525, "K", "♦")
    playing_card(fig, .249, .525, "", hidden=True)
    text(fig, .151, .485, "Your cards", 12, MUTED, ha="center")
    text(fig, .276, .485, "Opponent", 12, MUTED, ha="center")
    text(fig, .068, .414, "See your own cards and the board.\nThe opponent’s cards stay hidden.",
         15, linespacing=1.6, va="top")
    text(fig, .068, .265, "Reason from incomplete information", 11.5, MUTED)

    box(fig, .396, .562, .218, .066, PALE_BLUE)
    text(fig, .505, .595, "Good decision", 17, BLUE, True, ha="center", va="center")
    arrow(fig, (.505, .551), (.505, .507))
    text(fig, .505, .475, "Still an uncertain result", 15, ORANGE, True, ha="center")
    text(fig, .378, .414, "A strong hand can still lose.\nEvaluate profit across many hands.",
         15, linespacing=1.6, va="top")
    text(fig, .378, .265, "Separate long-run skill from short-run luck", 11.5, MUTED)

    for x, label, fill, color in ((.704, "Fold", PALE_ORANGE, ORANGE),
                                  (.783, "Call", PALE_BLUE, BLUE),
                                  (.862, "Raise", PALE_BLUE, BLUE)):
        box(fig, x, .556, .064, .072, fill)
        text(fig, x + .032, .592, label, 14, color, True, ha="center", va="center")
    text(fig, .815, .485, "Choose based on the situation", 13, MUTED, ha="center")
    text(fig, .688, .414, "Learn from simulated play.\nCompare against simple agents,\nthen let people play the model.",
         15, linespacing=1.6, va="top")
    text(fig, .688, .265, "Train, evaluate, and make it playable", 11.5, MUTED)
    footer(fig, "A playable test of learning under uncertainty.",
           "Success means measured performance against heuristic and random opponents, plus a working human-versus-model app.",
           "README.md; docs/architecture/POLICY.md")
    save(fig, path)


def ppo_self_play(path):
    fig = slide("PPO SELF-PLAY", "Learn by playing, then improve the strategy",
                "PPO = Proximal Policy Optimization  |  A repeated cycle of practice, feedback, and gradual updates")
    cards = ((.05, "01", "Play simulated hands"),
             (.365, "02", "Improve with PPO"),
             (.68, "03", "Repeat and evaluate"))
    for left, number, title in cards:
        box(fig, left, .31, .27, .463)
        text(fig, left + .018, .723, number, 13, BLUE, True)
        text(fig, left + .018, .677, title, 20, bold=True)

    box(fig, .076, .534, .093, .068, PALE_BLUE)
    text(fig, .1225, .568, "Learner", 14, BLUE, True, ha="center", va="center")
    text(fig, .184, .568, "vs", 12, MUTED, ha="center", va="center")
    box(fig, .209, .534, .086, .068, PALE_ORANGE)
    text(fig, .252, .568, "Opponent", 13, ORANGE, True, ha="center", va="center")
    text(fig, .068, .475,
         "Practice against simple agents\nand frozen past versions.\nCollect decisions and chip returns.",
         14.5, linespacing=1.65, va="top")
    arrow(fig, (.326, .55), (.359, .55))

    box(fig, .398, .534, .204, .068, PALE_BLUE)
    text(fig, .50, .568, "Feedback → updated strategy", 13, BLUE, True,
         ha="center", va="center")
    text(fig, .383, .475,
         "Favor actions that did better\nthan expected. PPO’s clipped\nobjective discourages large changes.",
         14.5, linespacing=1.65, va="top")
    arrow(fig, (.641, .55), (.674, .55))

    for offset in (.012, .006, 0):
        box(fig, .713 + offset, .534 + offset, .204, .068, PALE_BLUE)
    text(fig, .815, .568, "Save a frozen snapshot", 14, BLUE, True,
         ha="center", va="center")
    text(fig, .698, .475,
         "Add snapshots to the opponent pool.\nSelect a model on validation deals.\nEvaluate it on fresh test hands.",
         14.5, linespacing=1.65, va="top")

    arrow(fig, (.815, .299), (.185, .299), BLUE,
          route=[(.815, .273), (.185, .273)])
    text(fig, .5, .255, "Repeat the training cycle with new batches of hands", 12, BLUE,
         ha="center", va="top", bbox={"facecolor": BACKGROUND, "edgecolor": "none", "pad": 4})
    footer(fig, "Learn by playing; measure progress on fresh hands.",
           "Selected model: heuristic examples → mixed-opponent PPO self-play → short heuristic calibration.",
           "docs/training/RECOVERY.md; src/poker_bot/training/self_play.py; docs/architecture/TRAINING.md")
    save(fig, path)


def original_architecture(path):
    fig = slide("ORIGINAL MODEL ARCHITECTURE", "Original actor–critic: one shared representation",
                "388 input features  |  Two shared 128-unit Tanh layers  |  67,594 total parameters")
    box(fig, .05, .216, .29, .557)
    text(fig, .068, .727, "Observation encoder", 21, bold=True)
    text(fig, .068, .681, "Player-visible information only", 12, MUTED)
    features = (("Hole + board cards", 104), ("Street + position", 5),
                ("Chip state", 12), ("Pot odds + log SPR", 2),
                ("Legal-action mask", 9), ("Last 16 betting events", 240),
                ("Full-history summaries", 16))
    for index, (label, count) in enumerate(features):
        y = .623 - index * .043
        text(fig, .068, y, label, 14)
        text(fig, .318, y, str(count), 14, BLUE, True, ha="right")
    box(fig, .077, .25, .236, .065, PALE_BLUE)
    text(fig, .195, .2825, "388 features", 18, BLUE, True, ha="center", va="center")

    box(fig, .397, .326, .234, .447)
    text(fig, .415, .727, "Shared trunk", 21, bold=True)
    box(fig, .423, .57, .182, .087, PALE_BLUE)
    text(fig, .514, .6135, "Linear 388 → 128\nTanh", 15, BLUE, True,
         ha="center", va="center", linespacing=1.5)
    arrow(fig, (.514, .559), (.514, .513), BLUE)
    box(fig, .423, .413, .182, .087, PALE_BLUE)
    text(fig, .514, .4565, "Linear 128 → 128\nTanh", 15, BLUE, True,
         ha="center", va="center", linespacing=1.5)
    text(fig, .514, .358, "Used by both heads", 12, MUTED, ha="center")
    arrow(fig, (.348, .6135), (.415, .6135), BLUE)

    box(fig, .70, .505, .25, .268)
    text(fig, .718, .727, "Policy head / actor", 20, bold=True)
    text(fig, .718, .677, "Linear 128 → 9 logits", 16, BLUE, True)
    text(fig, .718, .622, "Legal mask → softmax → sample", 12.5)
    text(fig, .718, .57, "Fold, check/call, or a raise preset", 12.5, MUTED)
    text(fig, .718, .53, "Illegal actions have zero probability", 11.5, MUTED)

    box(fig, .70, .216, .25, .233)
    text(fig, .718, .403, "Value head / critic", 20, bold=True)
    text(fig, .718, .351, "Linear 128 → 1 value", 16, ORANGE, True)
    text(fig, .718, .297, "Expected net return in big blinds", 13)
    text(fig, .718, .25, "Supplies the training baseline for PPO", 11.5, MUTED)
    arrow(fig, (.639, .4565), (.692, .639), BLUE, route=[(.665, .4565), (.665, .639)])
    arrow(fig, (.665, .4565), (.692, .333), ORANGE, route=[(.665, .333)])
    footer(fig, "Actor and critic losses both update the shared trunk.",
           "The actor chooses actions; the critic estimates return for PPO training. Both heads use the same hidden features.",
           "src/poker_bot/agents/network.py; encoding.py; docs/evaluation/data/selected_policy_timing.json")
    save(fig, path)


def architecture_comparison(path):
    fig = slide("MODEL ARCHITECTURE COMPARISON", "From a shared trunk to separate actor and critic networks",
                "The selected recovery model adds visible-card features and gives each learning objective its own network.")
    for x, title, caption in ((.05, "Original model", "388 inputs  |  67,594 parameters"),
                               (.52, "Recovery model · selected", "410 inputs  |  139,530 parameters")):
        box(fig, x, .216, .43, .557)
        text(fig, x + .018, .727, title, 21, bold=True)
        text(fig, x + .018, .686, caption, 12, MUTED)

    box(fig, .08, .584, .37, .057, PALE_BLUE)
    text(fig, .265, .6125, "388 features: cards, state, and history", 13,
         BLUE, True, ha="center", va="center")
    arrow(fig, (.265, .575), (.265, .531), BLUE)
    box(fig, .164, .414, .202, .104, PALE_BLUE)
    text(fig, .265, .466, "Shared trunk\n128 Tanh → 128 Tanh", 15,
         BLUE, True, ha="center", va="center", linespacing=1.6)
    arrow(fig, (.265, .406), (.164, .369), BLUE, route=[(.265, .388), (.164, .388)])
    arrow(fig, (.265, .388), (.366, .369), ORANGE, route=[(.366, .388)])
    box(fig, .08, .274, .168, .082, PALE_BLUE)
    text(fig, .164, .315, "Actor: 9 logits\nMask → sampled action", 12.5,
         BLUE, True, ha="center", va="center", linespacing=1.6)
    box(fig, .282, .274, .168, .082, PALE_ORANGE)
    text(fig, .366, .315, "Critic: 1 value\nReturn in BB", 12.5,
         ORANGE, True, ha="center", va="center", linespacing=1.6)
    text(fig, .265, .24, "Both losses update the same trunk", 12, MUTED, ha="center")

    box(fig, .55, .584, .37, .057, PALE_BLUE)
    text(fig, .735, .6125, "388 base + 2 draw + 20 strength = 410", 13,
         BLUE, True, ha="center", va="center")
    arrow(fig, (.735, .575), (.634, .541), BLUE, route=[(.735, .562), (.634, .562)])
    arrow(fig, (.735, .562), (.836, .541), ORANGE, route=[(.836, .562)])
    box(fig, .55, .414, .168, .114, PALE_BLUE)
    text(fig, .634, .471, "Actor trunk\n128 Tanh → 128 Tanh", 13,
         BLUE, True, ha="center", va="center", linespacing=1.7)
    box(fig, .752, .414, .168, .114, PALE_ORANGE)
    text(fig, .836, .471, "Critic trunk\n128 Tanh → 128 Tanh", 13,
         ORANGE, True, ha="center", va="center", linespacing=1.7)
    arrow(fig, (.634, .406), (.634, .369), BLUE)
    arrow(fig, (.836, .406), (.836, .369), ORANGE)
    box(fig, .55, .274, .168, .082, PALE_BLUE)
    text(fig, .634, .315, "Actor: 9 logits\nMask → sampled action", 12.5,
         BLUE, True, ha="center", va="center", linespacing=1.6)
    box(fig, .752, .274, .168, .082, PALE_ORANGE)
    text(fig, .836, .315, "Critic: 1 value\nReturn in 100-BB units", 12.5,
         ORANGE, True, ha="center", va="center", linespacing=1.6)
    text(fig, .735, .24, "Separate gradients and clipping budgets", 12, MUTED, ha="center")
    footer(fig, "Richer card features; independent actor and critic learning.",
           "Recovery also scales learning rewards by 0.01 and explores over fold / check-call / raise types. Reported profits stay in BB.",
           "src/poker_bot/agents/network.py; encoding.py; models/recovery_policy.json; docs/training/RECOVERY.md")
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO / "docs/presentation")
    args = parser.parse_args()
    demo, technical = args.output_dir / "demo", args.output_dir / "technical"
    motivation(demo / "project_motivation.png")
    ppo_self_play(demo / "ppo_self_play.png")
    render_evaluation(["--output", str(demo / "selected_model_metrics")])
    original_architecture(technical / "original_model_architecture.png")
    architecture_comparison(technical / "model_architecture_comparison.png")


if __name__ == "__main__":
    main()
