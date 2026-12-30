#!/usr/bin/env bash
set -euo pipefail

echo "[1/3] Checking GPU..."
nvidia-smi

echo "[2/3] Installing M10 Step 2 dependencies (PyTorch, Opacus, LPIPS)..."
python3 -m pip install --upgrade pip
python3 -m pip install -r scripts/requirements_ec2.txt

echo "[3/3] Verifying imports & CUDA..."
python3 -c "import torch, torchvision, opacus, lpips, scipy; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
echo "[OK] EC2 environment ready."
