# Fixed-opponent PPO

Run commands are in [SETUP.md](../../SETUP.md); defaults are in
[ppo_fixed.json](../../configs/ppo_fixed.json). The initial opponent is the fixed
heuristic baseline. Random is available for debugging. Checkpoint-pool self-play
is implemented separately in [SELF_PLAY.md](SELF_PLAY.md).

The [current recovery policy](../training/RECOVERY.md) overrides these legacy
defaults: 410 inputs, separate actor/critic trunks and clipping budgets,
learning rewards scaled by 0.01, lambda=1, and entropy over fold/call/raise
types. Reported game returns remain in BB. A heuristic-supervised start precedes
self-play PPO and the short final calibration.

## Learner transitions

`poker_bot.env.gymnasium.PokerGymEnv` wraps `PokerEnv` without changing its rules.
It exposes `Discrete(9)` and a dictionary with `features` (float32, default shape
388; recovery shape 410) and `action_mask` (int8, shape 9). The supplied encoder
selects the feature schema. Legal
actions must be sampled with the mask; invalid actions raise before changing state.
The Gymnasium checker test uses mask-aware sampling. Unbounded feature-space
warnings are expected because the encoder supports varying stack configurations.

`reset(seed=...)` seeds the adapter and restarts its hand/position sequence;
unseeded resets continue it. The learner occupies a fixed external seat and the
button alternates every underlying hand. Each hand draws separate deal/opponent
seeds from the adapter's private generator. The random opponent is reseeded each
hand. Opponents see only their own protected observations.

`step(action)` advances the learner action and intervening opponent turns. It
returns the next learner decision or termination, with net terminal BB credited
to the learner even when the opponent ends the hand. Terminal observations have
zero features and mask and must not be sampled. No time limit is imposed.

Hands ending before a learner action are returned as `info["skipped_hands"]`
during reset. They contribute to reward/position diagnostics but create no PPO
samples. Retries alternate positions and are bounded (default 1,024); configurations
that cannot reach a decision raise an error. Terminal steps include `info["hand"]`.

## Collection and optimization

`collect_rollout` batches inference over active environments synchronously. It
copies collection-time features/masks, actions, old log probabilities, values,
rewards, and termination/truncation flags. Only learner decisions are stored.
Once the decision target is reached, collection drains active hands. Model weights
remain fixed throughout collection; there are no pending trajectories at an update boundary.

GAE uses `delta = reward + gamma * (1 - terminated) * next_value - value`.
Advantage recursion stops at termination or truncation. Truncation bootstraps from
the final observation, before reset; termination bootstraps with zero. The collector
supports manual-reset time-limit wrappers, while the checkpointable trainer uses
the bare adapter with complete hands.

Advantages are normalized over the entire rollout. PPO reevaluates each stored
action with its original mask and minimizes the negative clipped surrogate,
plus `value_coefficient * 0.5 * mean((value - return)**2)`, minus the entropy term.
Returns are GAE advantages plus collection-time values. Legacy defaults keep
learning targets in BB; `reward_scale=0.01` uses 100-BB units for recovery training.
This is a fixed scale, not running normalization. There is no learning-rate schedule.

`gamma=1` keeps final chip returns undiscounted by the number of learner decisions.
Adam uses shuffled minibatches over the collected data. Nonfinite losses/metrics
or gradients fail before that optimizer step; gradients are clipped to the configured
norm. Logged gradient norms are measured **before clipping**. KL, clipping fraction,
and losses are weighted by minibatch sample counts across epochs. Return diagnostics
include every completed hand, including hands without learner decisions, and are
reported separately for button/big-blind positions.

## Checkpoints and resume

`save_training(trainer, path)` writes training format 1 atomically. It embeds the
existing policy format 1, Adam state, configuration, completed-update/decision/hand
counters, latest metrics, private action/shuffle generators, per-environment
seed/position state, Torch CPU/CUDA RNG state, and runtime versions. Tensor storage
is portable through CPU; loading uses `weights_only=True`. No PokerKit objects or
unfinished hands are serialized. Model/encoder/schema validation is shared with
the inference loader; malformed/nonfinite optimizer state is rejected.

`load_training(path, updates=..., device=...)` restores training state. Other
configuration changes are rejected. Libraries do not change Torch thread counts;
the CLI applies the saved thread setting. Same-code, same-runtime CPU tests verify
bit-for-bit equality of weights, optimizer state, future sampling, and nontiming
metrics after resume, against both supported opponents. Changing device or runtime
can change subsequent numerical results.

The CLI saves `training_latest.pt` and a separate `policy_latest.pt` export after
each update. Use `load_training` for resume and `load_policy` for evaluation/serving.
Exports use the inference format shared with [checkpoint-pool self-play](SELF_PLAY.md).
The latest filenames
are overwritten atomically per file, not as a pair. Resume regenerates the policy
export and recovers the final metrics row from the training checkpoint if interrupted
between writes. A new resume directory starts its metrics log with that checkpoint's
latest row; previous history remains in the source directory.

## Verification record

[training_smoke.json](../training/data/training_smoke.json) records a four-update CPU run on
December 6, 2026: 1,064 learner decisions, 1,162 completed hands, finite losses and
gradient metrics, and changed weights. The exported policy completed a 100-hand
paired diagnostic match against the heuristic, earning -202 BB (-202 bb/100).
This short run verifies the pipeline and provides no evidence of strategic convergence.
The 204-test suite includes hand-calculated GAE/PPO cases, mask preservation,
truncation bootstrapping, exact resume, atomic-save failures, and CLI recovery.
