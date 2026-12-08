#!/usr/bin/env bash
# Generated with OpenAI Codex; see ATTRIBUTION.md.
set -euo pipefail

python -m pip install --no-cache-dir 'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-cache-dir -e '.[api]'
python - <<'PY'
import os
from pathlib import Path
import torch
from poker_bot.agents import load_policy

if torch.version.cuda is not None:
    raise RuntimeError("The serving build must use CPU-only PyTorch")
torch.set_num_threads(1)
for name in ("index.html", "style.css", "app.js", "client.mjs"):
    if not (Path("src/web") / name).is_file():
        raise RuntimeError(f"Missing web asset: {name}")
policy = load_policy(os.environ.get("POKER_MODEL_PATH", "models/recovery_policy.pt"), device="cpu")
expected = os.environ.get("POKER_MODEL_SHA256")
if expected and expected != policy.checkpoint["sha256"]:
    raise RuntimeError("Checkpoint SHA-256 does not match POKER_MODEL_SHA256")
print(f"Build verified: torch={torch.__version__}, model={policy.checkpoint['sha256']}")
PY
