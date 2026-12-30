#!/usr/bin/env python3
"""
M10 Step 2A: CIFAR-10 Subpopulation Reconstruction Floor Audit (Pixel + LPIPS)
------------------------------------------------------------------------------
Strict Req 6 disjoint partitioning of CIFAR-10 (50k train + 10k test):
  - D_test:    Official 10,000 test set (1,000/class) -> reserved for Step 2B eval
  - D_perp:    400/class -> calibrates mu, tr(Sigma), diagonal sign flip D
  - D_est:     1,700/class matched (+ 400/class small subset for Auditing Tax)
  - D_targets: 100/class -> held-out targets for posterior-mean attack verification
  - D_train:   2,800/class -> strictly disjoint from D_perp/D_est (saved for Step 2B)

Outputs (in --out-dir):
  - splits_cifar10_seed{seed}.npz : Exact disjoint indices for Step 2B
  - cifar10_test1_pixel.csv       : Per-class & Population Pixel floors + Attack + Tax
  - cifar10_test1_lpips.csv       : Per-class & Population LPIPS floors + Attack + Tax
  - cifar10_audit_cache.json      : Precomputed entropy grids + recommended minority classes
"""

import argparse
import csv
import json
import os
import time
import numpy as np
import torch
from torchvision import datasets

from m10_core import (
    ExactLPIPSFeatureExtractor,
    calibrate_group_gpu,
    eval_floor_from_grid,
    get_kronecker_factors,
    precompute_entropy_grid_mom_gpu,
    run_posterior_mean_attack_gpu,
)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def build_disjoint_splits(targets: np.ndarray, n_perp: int, n_est: int, n_targ: int, seed: int):
    rng = np.random.default_rng(seed)
    splits = {}
    for c in range(10):
        idx = np.where(targets == c)[0]
        perm = rng.permutation(idx)
        assert len(perm) >= n_perp + n_est + n_targ + 500
        splits[f"c{c}_perp"] = perm[:n_perp]
        splits[f"c{c}_est"] = perm[n_perp : n_perp + n_est]
        splits[f"c{c}_targ"] = perm[n_perp + n_est : n_perp + n_est + n_targ]
        splits[f"c{c}_train"] = perm[n_perp + n_est + n_targ :]
    return splits


@torch.no_grad()
def extract_lpips_batched(imgs_uint8: np.ndarray, extractor: ExactLPIPSFeatureExtractor, batch_size: int = 256):
    N = imgs_uint8.shape[0]
    out_list = []
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        # (B, H, W, 3) uint8 -> (B, 3, H, W) float [0, 1]
        b = torch.from_numpy(imgs_uint8[start:end]).permute(0, 3, 1, 2).float() / 255.0
        out_list.append(extractor(b).cpu())
    return torch.cat(out_list, dim=0)


def serialize_grid(grid_stats: dict) -> dict:
    return {f"{k}_{nu2}": v for (k, nu2), v in grid_stats.items()}


def run_modality_audit(
    modality: str,
    feats_cpu: torch.Tensor,
    splits: dict,
    m: int,
    K_grid: list,
    nu2_grid: list,
    gammas: tuple,
    n_est_small: int,
    n_mc_per_rep: int,
    device: torch.device,
    out_dir: str,
    seed: int = 2027,
):
    print("\n" + "=" * 84)
    print(f"STEP 2A AUDIT | CIFAR-10 [{modality.upper()}] | d={feats_cpu.shape[1]}, m={m}, K={K_grid}")
    print("=" * 84)

    factors = get_kronecker_factors(m, device=device, dtype=torch.float32)
    rng = np.random.default_rng(seed)

    # Build Population matched sample (uniform across 10 classes for baseline audit)
    n_perp_c = len(splits["c0_perp"])
    n_est_c = len(splits["c0_est"])
    pop_perp_idx = np.concatenate([splits[f"c{c}_perp"][: max(1, n_perp_c // 10)] for c in range(10)])
    pop_est_idx = np.concatenate([splits[f"c{c}_est"][: max(1, n_est_c // 10)] for c in range(10)])
    # Ensure exact match to n_est_c
    if len(pop_est_idx) < n_est_c:
        extra = np.concatenate([splits[f"c{c}_est"][n_est_c // 10 :] for c in range(10)])
        pop_est_idx = np.concatenate([pop_est_idx, rng.choice(extra, size=n_est_c - len(pop_est_idx), replace=False)])
    pop_est_idx = pop_est_idx[:n_est_c]

    print(f"Computing POPULATION entropy grid (n_perp={len(pop_perp_idx)}, n_est={len(pop_est_idx)})...")
    X_pop_perp = feats_cpu[pop_perp_idx].to(device)
    X_pop_est = feats_cpu[pop_est_idx].to(device)
    pop_calib = calibrate_group_gpu(X_pop_perp, m=m, seed=seed)
    pop_grid = precompute_entropy_grid_mom_gpu(
        X_pop_est, pop_calib, K_grid, nu2_grid, factors,
        n_mc_per_rep=n_mc_per_rep, seed=seed + 100
    )
    del X_pop_perp, X_pop_est
    torch.cuda.empty_cache()

    class_calibs = {}
    class_grids_m = {}
    class_grids_s = {}

    for c in range(10):
        cname = f"{c}_{CIFAR10_CLASSES[c]}"
        t_c = time.time()
        Xp = feats_cpu[splits[f"c{c}_perp"]].to(device)
        Xe = feats_cpu[splits[f"c{c}_est"]].to(device)
        Xs = Xe[:n_est_small]

        calib = calibrate_group_gpu(Xp, m=m, seed=seed + c + 1)
        g_m = precompute_entropy_grid_mom_gpu(
            Xe, calib, K_grid, nu2_grid, factors,
            n_mc_per_rep=n_mc_per_rep, seed=seed + 200 + c
        )
        g_s = precompute_entropy_grid_mom_gpu(
            Xs, calib, K_grid, nu2_grid, factors,
            n_mc_per_rep=n_mc_per_rep, seed=seed + 300 + c
        )
        class_calibs[c] = calib
        class_grids_m[c] = g_m
        class_grids_s[c] = g_s
        del Xp, Xe, Xs
        torch.cuda.empty_cache()
        print(f"  [{c+1:2d}/10] {cname:<13} | RMSE_pr={np.sqrt(calib['tr_sigma']):8.2f} | time={time.time()-t_c:.1f}s")

    # Evaluate across gammas + run GPU posterior-mean attack
    rows = []
    violations = 0
    mid_gamma = gammas[len(gammas) // 2]
    ranking_mid = []

    for gamma in gammas:
        pop_fl = eval_floor_from_grid(pop_grid, pop_calib["tr_sigma"], gamma)
        rows.append({
            "modality": modality, "gamma_bits": gamma, "class_id": -1, "group": "POPULATION",
            "rmse_prior": round(pop_fl["rmse_prior"], 4),
            "abs_lb": round(pop_fl["abs_rmse_lb"], 4),
            "abs_pt": round(pop_fl["abs_rmse_pt"], 4),
            "rho_lb": round(pop_fl["rho_lb"], 4),
            "rho_pt": round(pop_fl["rho_pt"], 4),
            "tax_sm_rho": "", "atk_abs": "", "atk_rho": "", "atk_se": "", "breaches_pop": "",
        })
        print(f"\n--- {modality.upper()} @ gamma = {gamma:.2f} bits | POP Abs_LB={pop_fl['abs_rmse_lb']:.3f}, rho*={pop_fl['rho_lb']:.3f} ---")

        for c in range(10):
            cname = f"{c}_{CIFAR10_CLASSES[c]}"
            fl_m = eval_floor_from_grid(class_grids_m[c], class_calibs[c]["tr_sigma"], gamma)
            fl_s = eval_floor_from_grid(class_grids_s[c], class_calibs[c]["tr_sigma"], gamma)
            tax_sm = fl_m["rho_lb"] - fl_s["rho_lb"]

            Xt = feats_cpu[splits[f"c{c}_targ"]].to(device)
            Xsh = feats_cpu[splits[f"c{c}_est"]].to(device)
            atk = run_posterior_mean_attack_gpu(Xt, Xsh, gamma=gamma, C=0.3, seed=seed + c)
            del Xt, Xsh

            if atk["abs_rmse"] + 2.0 * atk["se_abs_rmse"] < fl_m["abs_rmse_lb"]:
                violations += 1
            breaches_pop = atk["abs_rmse"] < pop_fl["abs_rmse_lb"]

            if gamma == mid_gamma:
                ranking_mid.append((fl_m["abs_rmse_lb"], fl_m["rho_lb"], c, cname))

            rows.append({
                "modality": modality, "gamma_bits": gamma, "class_id": c, "group": cname,
                "rmse_prior": round(fl_m["rmse_prior"], 4),
                "abs_lb": round(fl_m["abs_rmse_lb"], 4),
                "abs_pt": round(fl_m["abs_rmse_pt"], 4),
                "rho_lb": round(fl_m["rho_lb"], 4),
                "rho_pt": round(fl_m["rho_pt"], 4),
                "tax_sm_rho": round(tax_sm, 4),
                "atk_abs": round(atk["abs_rmse"], 4),
                "atk_rho": round(atk["rho_emp"], 4),
                "atk_se": round(atk["se_abs_rmse"], 4),
                "breaches_pop": breaches_pop,
            })
            flag = " [BREACHES POP!]" if breaches_pop else ""
            print(
                f"  {cname:<13} | RMSE_pr={fl_m['rmse_prior']:7.3f} | Abs_LB={fl_m['abs_rmse_lb']:7.3f} | "
                f"rho*={fl_m['rho_lb']:.3f} | Tax={tax_sm:+.3f} | Atk={atk['abs_rmse']:7.3f}{flag}"
            )

    csv_path = os.path.join(out_dir, f"cifar10_test1_{modality}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ranking_mid.sort(key=lambda x: x[0])
    print(f"\n[{modality.upper()} SUMMARY] Violations={violations} | Lowest-floor classes @ gamma={mid_gamma}: "
          f"{[(c, cn, round(a, 3), round(r, 3)) for a, r, c, cn in ranking_mid[:3]]}")

    cache_obj = {
        "modality": modality,
        "m": m,
        "violations": violations,
        "pop": {"tr_sigma": pop_calib["tr_sigma"], "grid": serialize_grid(pop_grid)},
        "classes": {
            str(c): {"name": CIFAR10_CLASSES[c], "tr_sigma": class_calibs[c]["tr_sigma"], "grid": serialize_grid(class_grids_m[c])}
            for c in range(10)
        },
        "lowest_floor_classes": [int(x[2]) for x in ranking_mid[:2]],
        "highest_floor_classes": [int(x[2]) for x in ranking_mid[-2:]],
    }
    return cache_obj


def main():
    parser = argparse.ArgumentParser(description="M10 Step 2A: CIFAR-10 Subpopulation Audit (Pixel + LPIPS)")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--out-dir", type=str, default="./results_step2")
    parser.add_argument("--n-perp", type=int, default=400)
    parser.add_argument("--n-est", type=int, default=1700)
    parser.add_argument("--n-est-small", type=int, default=400)
    parser.add_argument("--n-targ", type=int, default=100)
    parser.add_argument("--n-mc", type=int, default=2, help="MC draws per center per MoM replicate")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--skip-lpips", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Fast ~1-2 min smoke check")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")
    t0 = time.time()

    if args.smoke:
        args.n_perp, args.n_est, args.n_est_small, args.n_targ = 200, 300, 150, 50

    train_ds = datasets.CIFAR10(root=args.data_dir, train=True, download=True)
    imgs_uint8 = train_ds.data  # (50000, 32, 32, 3) uint8
    targets = np.array(train_ds.targets, dtype=np.int64)

    splits = build_disjoint_splits(targets, args.n_perp, args.n_est, args.n_targ, seed=args.seed)
    splits_path = os.path.join(args.out_dir, f"splits_cifar10_seed{args.seed}.npz")
    np.savez(splits_path, **splits)
    print(f"[SAVED] Req-6 disjoint splits -> {splits_path}")

    # Pixel features on 8-bit grid [0, 255] (exact #33028 Section G.1 convention)
    pixel_feats = torch.from_numpy(imgs_uint8.reshape(len(imgs_uint8), -1)).float()
    K_pix = [4, 8, 16, 32] if not args.smoke else [8, 32]
    nu2_grid = [0.2, 0.4, 0.8, 1.6, 3.2, 6.4] if not args.smoke else [0.4, 1.6]
    gammas = (0.5, 2.0, 5.0, 8.0) if not args.smoke else (2.0, 5.0)

    audit_cache = {"seed": args.seed, "splits_path": splits_path}
    audit_cache["pixel"] = run_modality_audit(
        "pixel", pixel_feats, splits, m=3072, K_grid=K_pix, nu2_grid=nu2_grid,
        gammas=gammas, n_est_small=args.n_est_small, n_mc_per_rep=args.n_mc,
        device=device, out_dir=args.out_dir, seed=args.seed,
    )

    if not args.skip_lpips:
        print("\n[INFO] Initializing frozen AlexNet LPIPS extractor & verifying exactness...")
        extractor = ExactLPIPSFeatureExtractor(device=device)
        dim_lpips, err_lpips = extractor.verify_exactness()
        print(f"[VERIFIED] Psi_LPIPS dim={dim_lpips}, max | ||Psi(x)-Psi(y)||^2 - LPIPS | = {err_lpips:.2e}")
        # Extract LPIPS ONLY for audit images (D_perp U D_est U D_targ), skipping D_train (>2x faster & less RAM)
        audit_idx = np.unique(np.concatenate([
            splits[f"c{c}_{part}"] for c in range(10) for part in ("perp", "est", "targ")
        ]))
        orig_to_compact = np.full(len(imgs_uint8), -1, dtype=np.int64)
        orig_to_compact[audit_idx] = np.arange(len(audit_idx), dtype=np.int64)
        lpips_splits = {
            f"c{c}_{part}": orig_to_compact[splits[f"c{c}_{part}"]]
            for c in range(10) for part in ("perp", "est", "targ")
        }
        t_ext = time.time()
        lpips_feats = extract_lpips_batched(imgs_uint8[audit_idx], extractor, batch_size=256)
        print(f"[INFO] Extracted LPIPS features for {len(audit_idx):,} audit images (skipped D_train) in {time.time()-t_ext:.1f}s.")
        K_lpips = [4, 8, 16, 32] if not args.smoke else [16, 32]
        audit_cache["lpips"] = run_modality_audit(
            "lpips", lpips_feats, lpips_splits, m=32768, K_grid=K_lpips, nu2_grid=nu2_grid,
            gammas=gammas, n_est_small=args.n_est_small, n_mc_per_rep=args.n_mc,
            device=device, out_dir=args.out_dir, seed=args.seed + 500,
        )

    cache_path = os.path.join(args.out_dir, "cifar10_audit_cache.json")
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(audit_cache, f, indent=2)
    print(f"\n[DONE] Step 2A complete in {time.time() - t0:.1f}s. Saved cache -> {cache_path}")


if __name__ == "__main__":
    main()
