#!/bin/bash
# Generated with OpenAI Codex; see ATTRIBUTION.md.
#SBATCH --job-name=poker-setup
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
set -euo pipefail
source /etc/profile.d/modules.sh
module load uv/0.11.26
ROOT=${POKER_ROOT:-/usr/xtmp/$USER/ppo-poker-bot}
export UV_CACHE_DIR="$ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$ROOT/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$ROOT/envs" "$ROOT/runs" "$ROOT/logs"
uv python install 3.12.12
uv venv --python 3.12.12 "$ROOT/envs/train"
uv pip install --python "$ROOT/envs/train/bin/python" -e '.[dev,analysis]'
PY="$ROOT/envs/train/bin/python"
"$PY" -m pip --version 2>/dev/null || true
"$PY" - <<'PY'
import json, platform, torch
assert torch.cuda.is_available(), 'CUDA unavailable'
print(json.dumps({'python': platform.python_version(), 'torch': torch.__version__,
                  'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
                  'architectures': torch.cuda.get_arch_list()}))
PY
"$PY" scripts/training/train.py --updates 4 --rollout-steps 256 --device cpu --output-dir "$ROOT/runs/initial_cpu"
"$PY" scripts/training/train.py --updates 4 --rollout-steps 256 --device cuda --output-dir "$ROOT/runs/initial_gpu"
uv pip check --python "$PY"
du -sh "$ROOT/envs" "$ROOT/cache" "$ROOT/python" "$ROOT/runs"
