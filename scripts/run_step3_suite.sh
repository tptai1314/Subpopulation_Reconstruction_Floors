#!/usr/bin/env bash
set -euo pipefail

STAGE="${1:-all}"
STEP2_CACHE="${2:-results/step2_cifar10_pilot/cifar10_audit_cache.json}"

if [ "$STAGE" = "cifar_smoke" ]; then
    echo "=== SMOKE TEST: Step 3A CIFAR-10 ==="
    python3 src/step3a_cifar10_full.py --audit-cache "$STEP2_CACHE" --out-dir results_step3a_smoke --smoke
elif [ "$STAGE" = "cifar" ] || [ "$STAGE" = "all" ]; then
    echo "=== STEP 3A: CIFAR-10 Full 3-Seed Suite + Tax Curve + Multi-step Attack ==="
    python3 src/step3a_cifar10_full.py \
        --audit-cache "$STEP2_CACHE" \
        --out-dir results/step3a_cifar10 \
        --seeds 0 1 2 \
        --eps-list 8.0 16.0 \
        --epochs 60 \
        --microbatch 128
fi

if [ "$STAGE" = "celeba_smoke" ]; then
    echo "=== SMOKE TEST: Step 3B + 3C CelebA (Smiling, Identity-Disjoint) ==="
    python3 src/step3b_celeba_audit.py --use-hf --out-dir results_step3b_smoke --smoke
    python3 src/step3c_celeba_dpsgd.py --audit-cache results_step3b_smoke/celeba_audit_cache.json --grouping attr_minority --target-attr Smiling --out-dir results_step3c_smoke --smoke
elif [ "$STAGE" = "celeba" ] || [ "$STAGE" = "all" ]; then
    echo "=== STEP 3B: CelebA 64x64 Identity-Disjoint Audit (Pixel m=12288 + LPIPS m=32768) ==="
    python3 src/step3b_celeba_audit.py \
        --use-hf \
        --out-dir results/step3b_celeba \
        --groupings attr_minority male_young
    echo "=== STEP 3C: CelebA 64x64 3-Seed ResNet-18-GN-W32 DP-SGD (Smiling, eps in {4, 8, 16}) ==="
    python3 src/step3c_celeba_dpsgd.py \
        --audit-cache results/step3b_celeba/celeba_audit_cache.json \
        --grouping attr_minority \
        --target-attr Smiling \
        --out-dir results/step3c_celeba \
        --seeds 0 1 2 \
        --eps-list 4.0 8.0 16.0 \
        --epochs 20 \
        --max-train 24000 \
        --batch-size 1024 \
        --augmult 2 \
        --microbatch 256 \
        --lr 1.0 \
        --ema-decay 0.985
    python3 src/step3c_celeba_dpsgd.py \
        --audit-cache results/step3b_celeba/celeba_audit_cache.json \
        --grouping male_young \
        --target-attr Smiling \
        --out-dir results/step3c_celeba \
        --seeds 0 1 2 \
        --eps-list 4.0 8.0 16.0 \
        --epochs 20 \
        --max-train 24000 \
        --batch-size 1024 \
        --augmult 2 \
        --microbatch 256 \
        --lr 1.0 \
        --ema-decay 0.985
fi
