#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-full}"

if [ "$MODE" = "smoke" ]; then
    echo "=== Running 2-minute SMOKE TEST (Step 2A + Step 2B) ==="
    python3 step2a_cifar10_audit.py --out-dir results_step2_smoke --smoke
    python3 step2b_cifar10_dpsgd_pilot.py --out-dir results_step2_smoke --audit-cache results_step2_smoke/cifar10_audit_cache.json --smoke
    echo "=== SMOKE TEST PASSED ==="
else
    echo "=== Running FULL 1-SEED GPU PILOT (Step 2A + Step 2B) ==="
    python3 step2a_cifar10_audit.py --out-dir results_step2
    python3 step2b_cifar10_dpsgd_pilot.py --out-dir results_step2 --audit-cache results_step2/cifar10_audit_cache.json --eps-list 8.0 16.0 --epochs 60
    echo "=== FULL STEP 2 PILOT COMPLETE ==="
fi
