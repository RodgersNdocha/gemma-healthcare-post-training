#!/bin/bash
# setup_env.sh - Setup Tunix and dependencies on TPU VM
# Tested on: v5litepod-4, Python 3.11

set -e

echo "=== Gemma Healthcare Post-Training Setup ==="

echo "[1/5] Updating system..."
sudo apt-get update && sudo apt-get install -y git python3-pip python3.11 python3.11-venv python3.11-dev

echo "[2/5] Cloning Tunix repository..."
git clone https://github.com/google/tunix.git || true
export PYTHONPATH=$PYTHONPATH:$(pwd)/tunix

echo "[3/5] Upgrading pip and build tools..."
python3.11 -m pip install --upgrade pip setuptools wheel

echo "[4/5] Installing Tunix dependencies..."
python3.11 -m pip install \
  datasets \
  "flax>=0.11.1" \
  fsspec \
  "google-metrax>=0.2.3" \
  grain \
  hf_transfer \
  huggingface_hub \
  jaxtyping \
  jinja2 \
  kagglehub \
  numba \
  omegaconf \
  pillow \
  pylatexenc \
  python-dotenv \
  perfetto \
  "qwix>=0.1.5" \
  sentencepiece \
  sympy \
  tensorflow_datasets \
  tqdm \
  "transformers<=4.57.1" \
  tenacity \
  importlib_resources

echo "[5/5] Installing TPU support for JAX..."
python3.11 -m pip install jax[tpu] -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

echo ""
echo "=== Setup Complete ==="
echo "Verifying TPU devices..."
python3.11 -c "import jax; print('TPU Devices:', jax.devices())"
