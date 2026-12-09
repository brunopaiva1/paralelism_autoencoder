#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/paralelism_autoencoder}"
VENV_DIR="$PROJECT_DIR/venv_npad"
PASCAL_DIR="${PASCAL_DIR:-$HOME/pascalsuite-analyzer}"
PASCAL_REPO="${PASCAL_REPO:-https://gitlab.com/lappsufrn/pascalsuite-analyzer.git}"
PASCAL_BRANCH="${PASCAL_BRANCH:-feat/tau_integration}"

mkdir -p "$PROJECT_DIR"/{logs,resultados_npad,saida_pascal}
cd "$PROJECT_DIR"

if command -v module >/dev/null 2>&1; then
    module purge || true
    module load gcc 2>/dev/null || module load gnu 2>/dev/null || true
    module load python 2>/dev/null || module load anaconda3 2>/dev/null || module load miniconda3 2>/dev/null || true
    module load cuda 2>/dev/null || true
fi

if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
pip install --upgrade pip wheel setuptools

if command -v nvidia-smi >/dev/null 2>&1 || module is-loaded cuda 2>/dev/null; then
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 || pip install torch
else
    pip install torch
fi

pip install deepwave numpy scipy scikit-learn matplotlib pandas

if [ ! -d "$PASCAL_DIR/.git" ]; then
    git clone "$PASCAL_REPO" "$PASCAL_DIR"
fi
git -C "$PASCAL_DIR" fetch --all
git -C "$PASCAL_DIR" checkout "$PASCAL_BRANCH"
git -C "$PASCAL_DIR" pull origin "$PASCAL_BRANCH" || true

if [ -f "$PASCAL_DIR/setup.py" ] || [ -f "$PASCAL_DIR/pyproject.toml" ]; then
    pip install -e "$PASCAL_DIR" || true
fi

if [ -f "autoencoder_pascal_lrelu_v2.c" ]; then
    gcc -O3 -march=native -fopenmp autoencoder_pascal_lrelu_v2.c -o autoencoder_pascal_lrelu_v2 -lm
fi
