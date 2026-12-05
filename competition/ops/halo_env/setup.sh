#!/usr/bin/env bash
# Halo 1.3.0 (competition branch) without its Docker image, for GPUs where the image cannot run (Colab, rented VMs),
# in its own Python 3.12 venv (Halo requires <3.13; Colab ships 3.13) so the host's Python is untouched: torch 2.11
# on CUDA 12.8 wheels, Halo's locked pure-Python deps (requirements.txt, from uv.lock, minus torch, CUDA 13 libraries
# and source-built kernels the Inkling 2 LoRA path does not import), then Halo itself. uv installs to ~/.local/bin;
# a venv that already has Halo is reused.
# Usage: bash setup.sh <halo source dir> <venv dir>
set -euo pipefail
SRC="$1"
VENV="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
export PATH="$HOME/.local/bin:$PATH"
if ! "$VENV/bin/python" -c "import halo" 2>/dev/null; then
  rm -rf "$VENV"
  uv venv -q --python 3.12 "$VENV"
  uv pip install -q --python "$VENV/bin/python" "torch==2.11.*" "torchvision==0.26.*" \
    --index-url https://download.pytorch.org/whl/cu128
  uv pip install -q --python "$VENV/bin/python" --no-deps -r "$HERE/requirements.txt"
fi
uv pip install -q --python "$VENV/bin/python" --no-deps -e "$SRC"
"$VENV/bin/python" -c "import torch, transformers, trl, peft, halo; print('HALO_ENV', torch.__version__, torch.version.cuda, transformers.__version__, trl.__version__, peft.__version__)"
