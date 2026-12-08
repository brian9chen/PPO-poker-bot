#!/bin/bash
# Generated with OpenAI Codex; see ATTRIBUTION.md.
set -euo pipefail
ROOT=${POKER_ROOT:-/usr/xtmp/$USER/ppo-poker-bot}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export POKER_RELEASE="$PWD"
LOCAL_TMP=$(mktemp -d "/var/tmp/poker-${USER}-${SLURM_JOB_ID:-local}-XXXXXX")
export TMPDIR="$LOCAL_TMP"
trap 'rm -rf -- "$LOCAL_TMP"' EXIT
PY="$ROOT/envs/train/bin/python"
MODE=$1
shift
case "$MODE" in
  recovery) srun --cpu-bind=cores "$PY" scripts/training/recovery_job.py \
    --output-dir "$ROOT/runs/recovery-${SLURM_JOB_ID}" "$@" ;;
  evaluate)
    EVAL_ARGS=()
    if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
      EVAL_ARGS+=(--case-index "$SLURM_ARRAY_TASK_ID")
    fi
    srun --cpu-bind=cores "$PY" scripts/evaluation/evaluate_suite.py \
      --output-dir "$ROOT/runs/evaluation-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}" "${EVAL_ARGS[@]}" "$@" ;;
  smoke) srun --cpu-bind=cores "$PY" scripts/training/smoke_training.py --output-dir "$ROOT/runs/integrated-${SLURM_JOB_ID}" "$@" ;;
  benchmark) srun --cpu-bind=cores "$PY" scripts/benchmarks/benchmark_training.py --output-dir "$ROOT/runs/benchmark-${SLURM_JOB_ID}" "$@" ;;
  pilot) srun --cpu-bind=cores "$PY" scripts/training/train.py --config configs/ppo_self_play.json --seed 99 --updates 50 --validate \
    --output-dir "$ROOT/runs/pilot-${SLURM_JOB_ID}" "$@" ;;
  train) srun --cpu-bind=cores "$PY" scripts/training/train.py --config configs/ppo_self_play.json --validate \
    --seed "${SLURM_ARRAY_TASK_ID:-0}" --output-dir "$ROOT/runs/main-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}/seed-${SLURM_ARRAY_TASK_ID:-0}" "$@" ;;
  warmstart) srun --cpu-bind=cores "$PY" scripts/training/train.py --config configs/ppo_draw_warmstart.json --validate \
    --output-dir "$ROOT/runs/draw-warmstart-${SLURM_JOB_ID}" "$@" ;;
  resume) srun --cpu-bind=cores "$PY" scripts/training/train.py --validate "$@" ;;
  *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
