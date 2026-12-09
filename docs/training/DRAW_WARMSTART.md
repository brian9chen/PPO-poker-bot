# Draw-feature warm start

This experiment starts from the selected seed-1/update-250 policy, SHA-256
`70301d4776380582276c5f6b1328bf8889ba71f9549c98b0bb480dc5fc7dc67d`.
It appends two visible-card inputs to the original 388-feature encoder:

- `flush_draw`: four cards of one suit on the flop/turn, including a hole card.
- `straight_draw_outs`: distinct ranks that complete a straight using a hole-card
  rank absent from the board, divided by two. Gutshots encode 0.5; open-ended and
  double-gutshot draws encode 1. Ace-low straights are supported.

Made flushes/straights do not count as their respective draws. Both inputs are
zero preflop and on the river; backdoor draws are excluded. No opponent cards
are used. Legacy checkpoints retain schema 1 and their exact feature prefix;
draw-enabled exports use encoder schema 2 with 390 inputs.

Warm start copies every existing parameter and appends zero-weight input columns.
Initial predictions agree with the source within floating-point tolerance; tests
verify gradients reach the new columns. Adam starts fresh because the selected
inference export has no optimizer state. Subsequent interruption recovery uses
the complete training checkpoint, including optimizer, sampling state, and pool.

The configuration uses seed 3, 916 updates, 32,768 decisions/update, 200 BB,
16 CPU rollout workers, CUDA optimization, and learning rate 0.0001. The smaller
learning rate reduces the size of continuation updates after the earlier
self-play instability. Baseline validation runs initially and every 50 updates;
periodic policies and the initial policy are retained. The original checkpoint
stayed frozen for comparison; the app now serves the
[recovery policy](RECOVERY.md).

```sh
python scripts/training/train.py --config configs/ppo_draw_warmstart.json --init-policy models/trained_policy.pt --validate --output-dir runs/draw-warmstart
# Duke: synchronize this worktree, then validate five updates before continuing it.
python scripts/slurm/duke.py sync
python scripts/slurm/duke.py warmstart --gpu-type a6000 --updates 5 --hours 1
python scripts/slurm/duke.py resume --gpu-type a6000 --hours 4 --updates 916 --checkpoint /remote/run/training_latest.pt
```

`warmstart` submits one job rather than the earlier three-seed array. Inspect
`initialization.json`, `runtime.json`, `status.json`, validation records, and
artifact hashes. `draw_input_weights_l2` confirms the new columns changed after
training. Fetch completed artifacts using the existing Duke fetch command.

## Completed run

The A5000 continuation job **14129802** completed 916 total updates and
30,158,521 learner decisions, exiting successfully after 1:24:53. Final artifacts
were fetched and hash-verified; the 390-input policy and resumable state load on
CPU. The new draw-input weight norm reached 0.8892.

On the fixed 2,000-hand validation sets, initial → final returns were
+24.13 → +14.05 bb/100 against heuristic and +408.35 → −472.95 against random.
These are validation results, not held-out tests. The final policy regressed and
was not promoted. The original checkpoint remains unchanged; the app uses the
later recovery model. Full
verification and artifact hashes are in [the run record](data/draw_training_results.json).
