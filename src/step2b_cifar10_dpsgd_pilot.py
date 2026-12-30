#!/usr/bin/env python3
"""
M10 Step 2B: CIFAR-10 1-Seed GPU Pilot -- Group-Aware DP-SGD Pareto Sweep
-------------------------------------------------------------------------
Architecture & Training Protocol (matching Anchor #33028 Section G.4):
  - WideResNet-16-4 with GroupNorm (zero BatchNorm -> Lemma D.2 holds strictly)
  - Opacus GradSampleModule + Exact Heterogeneous Poisson Subsampling (q_maj vs q_min)
  - Augmentation Multiplicity (augmult=4, averaged per-example BEFORE clipping at C=1.0)
  - EMA weight averaging (decay=0.999, pure post-processing)
  - Strictly disjoint D_train from Step 2A splits (Req 6 compliant)

Compares two zero-extra-DP-cost equalisation branches:
  1. `plain`   : Lower q_min = q_mult * q_0 for the 2 lowest-floor minority classes,
                 plus post-hoc Logit Adjustment (-tau * log(pi_eff)) at evaluation.
  2. `reweight`: Logit-Adjusted DP-SGD Training Loss (Menon et al., ICLR 2021):
                 adds +tau_train * log(pi_eff) inside cross-entropy BEFORE C=1.0 clip.
                 Unlike scalar pre-clip loss weighting (which L2 clipping cancels whenever
                 ||g_i|| >= C), logit adjustment rotates per-example gradient directions
                 while preserving exact L2 sensitivity <= C (zero extra DP cost).
"""

import argparse
import copy
import csv
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets
from opacus import GradSampleModule

from m10_core import (
    calibrate_sigma_for_eps,
    compute_eps_rdp,
    eval_floor_from_grid,
    gamma_bits,
)

# Public CIFAR-10 constants (fixed independently of training set -> Req 1)
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


# =============================================================================
# 1. WideResNet-16-4 with GroupNorm (Zero BatchNorm, Opacus-compatible)
# =============================================================================

class WRNBlockGN(nn.Module):
    def __init__(self, in_planes, out_planes, stride, num_groups=16):
        super().__init__()
        self.gn1 = nn.GroupNorm(min(num_groups, in_planes), in_planes)
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(num_groups, out_planes), out_planes)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.shortcut = (
            nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)
            if (in_planes != out_planes or stride != 1)
            else nn.Identity()
        )

    def forward(self, x):
        out = self.conv1(F.relu(self.gn1(x)))
        out = self.conv2(F.relu(self.gn2(out)))
        return out + self.shortcut(x)


class WideResNet16_4_GN(nn.Module):
    def __init__(self, num_classes=10, widen_factor=4, num_groups=16):
        super().__init__()
        ch = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]
        self.conv1 = nn.Conv2d(3, ch[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.block1 = self._make_layer(ch[0], ch[1], n_blocks=2, stride=1, num_groups=num_groups)
        self.block2 = self._make_layer(ch[1], ch[2], n_blocks=2, stride=2, num_groups=num_groups)
        self.block3 = self._make_layer(ch[2], ch[3], n_blocks=2, stride=2, num_groups=num_groups)
        self.gn_final = nn.GroupNorm(min(num_groups, ch[3]), ch[3])
        self.fc = nn.Linear(ch[3], num_classes)

    def _make_layer(self, in_p, out_p, n_blocks, stride, num_groups):
        layers = [WRNBlockGN(in_p, out_p, stride, num_groups=num_groups)]
        for _ in range(1, n_blocks):
            layers.append(WRNBlockGN(out_p, out_p, 1, num_groups=num_groups))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = F.relu(self.gn_final(x))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


# =============================================================================
# 2. GPU Augmentation Multiplicity + Heterogeneous Poisson DP-SGD
# =============================================================================

@torch.no_grad()
def apply_augmult_gpu(imgs: torch.Tensor, augmult: int) -> torch.Tensor:
    """
    Fully vectorized GPU random crop (pad=4) + horizontal flip for `augmult`
    independent copies per image (zero Python loop over batch size B).
    Returns shape (augmult * B, 3, 32, 32).
    """
    if augmult == 1:
        return imgs
    B, C, H, W = imgs.shape
    padded_nhwc = F.pad(imgs, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1).contiguous()
    batch_idx = torch.arange(B, device=imgs.device).view(B, 1, 1)
    base_h = torch.arange(H, device=imgs.device).view(1, H, 1)
    base_w = torch.arange(W, device=imgs.device).view(1, 1, W)
    outs = []
    for _ in range(augmult):
        top = torch.randint(0, 9, (B, 1, 1), device=imgs.device)
        left = torch.randint(0, 9, (B, 1, 1), device=imgs.device)
        cropped = padded_nhwc[batch_idx, top + base_h, left + base_w].permute(0, 3, 1, 2).contiguous()
        flip = torch.rand(B, device=imgs.device) < 0.5
        if flip.any():
            cropped[flip] = torch.flip(cropped[flip], dims=[3])
        outs.append(cropped)
    return torch.cat(outs, dim=0)


def deserialize_grid(d: dict) -> dict:
    out = {}
    for key, val in d.items():
        k_str, nu_str = key.split("_")
        out[(int(k_str), float(nu_str))] = val
    return out


def train_and_eval_one_run(
    X_train_gpu: torch.Tensor,
    y_train_gpu: torch.Tensor,
    is_min_train: np.ndarray,
    X_test_gpu: torch.Tensor,
    y_test_np: np.ndarray,
    minority_classes: list,
    q_maj: float,
    q_min: float,
    sigma: float,
    T: int,
    C: float = 1.0,
    lr: float = 1.0,
    momentum: float = 0.9,
    augmult: int = 4,
    microbatch_size: int = 64,
    ema_decay: float = 0.999,
    reweight_mode: str = "plain",
    public_class_weights: np.ndarray = None,
    tau_train: float = 1.0,
    tau_post: float = 1.0,
    use_bf16: bool = True,
    seed: int = 0,
):
    device = X_train_gpu.device
    bf16_enabled = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    base_model = WideResNet16_4_GN(num_classes=10, widen_factor=4, num_groups=16).to(device)
    # Deepcopy EMA BEFORE attaching Opacus GradSampleModule hooks (clean hook-free EMA model)
    ema_model = copy.deepcopy(base_model).eval()
    model = GradSampleModule(base_model)

    params = [p for p in model.parameters() if p.requires_grad]
    velocities = [torch.zeros_like(p) for p in params]

    n_train = len(is_min_train)
    probs = np.where(is_min_train, q_min, q_maj).astype(np.float64)
    exp_batch = float(np.sum(probs))

    # Public effective sampling prior pi_eff_k propto (public_class_weight_k * q_k)
    # Uses only predetermined public protocol ratios & public (q_maj, q_min) -> 0 DP cost.
    if public_class_weights is None:
        public_class_weights = np.ones(10, dtype=np.float64)
    q_per_class = np.array([q_min if c in minority_classes else q_maj for c in range(10)], dtype=np.float64)
    pi_eff = public_class_weights * q_per_class
    pi_eff = pi_eff / np.sum(pi_eff)
    log_pi_eff_np = np.log(np.maximum(pi_eff, 1e-12))

    # Training-time Logit Adjustment (Menon et al., ICLR 2021):
    # Adding +tau_train * log(pi_eff) rotates per-example gradients so L2 clip (C=1) does NOT cancel it.
    train_logit_bias = (
        torch.tensor(tau_train * log_pi_eff_np, device=device, dtype=torch.float32).view(1, 10)
        if reweight_mode == "reweight"
        else None
    )

    t_start = time.time()
    for step in range(1, T + 1):
        # Exact heterogeneous Poisson draw
        batch_idx = np.where(rng.random(n_train) < probs)[0]
        grad_sums = [torch.zeros_like(p) for p in params]

        if len(batch_idx) > 0:
            # Process in microbatches so VRAM never OOMs even at b=1024, augmult=4
            for mb_start in range(0, len(batch_idx), microbatch_size):
                mb_idx = batch_idx[mb_start : mb_start + microbatch_size]
                B_mb = len(mb_idx)
                idx_t = torch.from_numpy(mb_idx).to(device)

                imgs = apply_augmult_gpu(X_train_gpu[idx_t], augmult=augmult)
                ys = y_train_gpu[idx_t].repeat(augmult)

                model.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_enabled):
                    logits = model(imgs)
                    if train_logit_bias is not None:
                        logits = logits + train_logit_bias
                    per_ex_loss = F.cross_entropy(logits.float(), ys, reduction="none")
                    # Divide by augmult so summed backward averages the K augmentations
                    loss = torch.sum(per_ex_loss) / float(augmult)
                loss.backward()

                # Average grad_sample over augmult copies in exact FP32 BEFORE per-example clipping
                avg_grads = []
                sq_norms = torch.zeros(B_mb, device=device, dtype=torch.float32)
                for p in params:
                    gs = p.grad_sample.float()  # (augmult * B_mb, *p.shape) in exact FP32
                    gs = gs.view(augmult, B_mb, *p.shape).sum(dim=0)  # already /augmult in loss
                    avg_grads.append(gs)
                    sq_norms += torch.sum(gs.reshape(B_mb, -1) ** 2, dim=1)

                norms = torch.sqrt(sq_norms).clamp(min=1e-12)
                clip_factors = torch.clamp(C / norms, max=1.0)

                for p_idx, gs in enumerate(avg_grads):
                    view_shape = (B_mb,) + (1,) * (gs.ndim - 1)
                    grad_sums[p_idx] += torch.sum(gs * clip_factors.view(view_shape), dim=0)

                for p in params:
                    p.grad_sample = None

        # Add calibrated Gaussian noise & SGD-momentum + EMA update
        with torch.no_grad():
            for p_idx, p in enumerate(params):
                noise = torch.randn_like(p) * (sigma * C)
                g_noisy = (grad_sums[p_idx] + noise) / max(1.0, exp_batch)
                velocities[p_idx].mul_(momentum).add_(g_noisy)
                p.add_(velocities[p_idx], alpha=-lr)

            # Bias-corrected warmup EMA (De et al. 2022; pure post-processing, 0 DP cost)
            cur_ema = min(ema_decay, (1.0 + step) / (10.0 + step))
            for p_ema, p_raw in zip(ema_model.parameters(), base_model.parameters()):
                p_ema.mul_(cur_ema).add_(p_raw, alpha=1.0 - cur_ema)

        if step == 1 or step % max(1, T // 4) == 0 or step == T:
            print(f"    step {step:4d}/{T} | batch={len(batch_idx):4d} | elapsed={time.time()-t_start:.1f}s", flush=True)

    # Evaluation on official 10,000 test set (raw EMA + post-processing logit adjustment)
    ema_model.eval()
    logits_list = []
    with torch.no_grad():
        for start in range(0, len(X_test_gpu), 256):
            logits_list.append(ema_model(X_test_gpu[start : start + 256]).cpu())
    all_logits = torch.cat(logits_list, dim=0)

    def eval_logits(lg: torch.Tensor):
        preds = lg.argmax(dim=1).numpy()
        min_mask = np.isin(y_test_np, minority_classes)
        acc_all = float(np.mean(preds == y_test_np))
        acc_maj = float(np.mean(preds[~min_mask] == y_test_np[~min_mask]))
        acc_min = float(np.mean(preds[min_mask] == y_test_np[min_mask]))
        return acc_all, acc_maj, acc_min

    acc_all, acc_maj, acc_min = eval_logits(all_logits)

    # Zero-DP-cost Post-Processing Logit Adjustment (Menon et al., ICLR 2021):
    # Subtract tau_post * log(pi_eff) -> boosts undersampled minority logits by +tau_post * log(pi_maj/pi_min).
    # For `reweight` (already trained with tau_train=1.0), apply mild 0.5*tau_post check; for `plain`, full tau_post.
    eff_tau_post = tau_post if reweight_mode == "plain" else 0.5 * tau_post
    post_adj = torch.tensor(-eff_tau_post * log_pi_eff_np, dtype=torch.float32).view(1, 10)
    acc_all_la, acc_maj_la, acc_min_la = eval_logits(all_logits + post_adj)

    return {
        "acc_all": acc_all, "acc_maj": acc_maj, "acc_min": acc_min,
        "acc_all_la": acc_all_la, "acc_maj_la": acc_maj_la, "acc_min_la": acc_min_la,
        "train_sec": time.time() - t_start,
    }


def main():
    parser = argparse.ArgumentParser(description="M10 Step 2B: CIFAR-10 1-Seed GPU Pilot")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--out-dir", type=str, default="./results_step2")
    parser.add_argument("--audit-cache", type=str, default="./results_step2/cifar10_audit_cache.json")
    parser.add_argument("--minority-classes", type=int, nargs="+", default=None,
                        help="Override 2 minority classes (default: auto from Step 2A lowest pixel floor)")
    parser.add_argument("--min-train-cap", type=int, default=700, help="Train samples per minority class (4:1 vs 2800)")
    parser.add_argument("--eps-list", type=float, nargs="+", default=[8.0, 16.0])
    parser.add_argument("--q-mults", type=float, nargs="+", default=[1.0, 0.75, 0.50, 0.30])
    parser.add_argument("--modes", type=str, nargs="+", default=["plain", "reweight"])
    parser.add_argument("--epochs", type=int, default=60, help="Effective epochs at q_0 (60 epochs ~1380 steps)")
    parser.add_argument("--batch-size", type=int, default=1024, help="Expected Poisson batch size at q_0")
    parser.add_argument("--microbatch", type=int, default=64)
    parser.add_argument("--augmult", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--no-bf16", action="store_true", help="Disable BF16 autocast (use pure FP32)")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--smoke", action="store_true", help="Ultra-fast 1-min sanity test")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "cuda") and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    print(f"[INFO] Device: {device} | BF16 autocast: {use_bf16} | TF32+cudnn.benchmark: {device.type == 'cuda'}")

    with open(args.audit_cache, "r", encoding="utf-8") as f:
        cache = json.load(f)
    splits = np.load(cache["splits_path"])

    minority_classes = args.minority_classes or cache["pixel"]["lowest_floor_classes"]
    maj_classes = [c for c in range(10) if c not in minority_classes]
    print(f"[INFO] Majority classes (8): {maj_classes} | Minority classes (2, worst-floor): {minority_classes}")

    if args.smoke:
        args.eps_list = [8.0]
        args.q_mults = [1.0, 0.5]
        args.modes = ["plain", "reweight"]
        args.epochs = 2
        args.augmult = 2

    # Load CIFAR-10 train/test onto GPU (50k + 10k images fit in <1 GB VRAM!)
    train_ds = datasets.CIFAR10(root=args.data_dir, train=True, download=True)
    test_ds = datasets.CIFAR10(root=args.data_dir, train=False, download=True)

    train_idx_list = []
    public_class_counts = np.zeros(10, dtype=np.float64)
    for c in range(10):
        c_idx = splits[f"c{c}_train"]
        if c in minority_classes:
            c_idx = c_idx[: min(args.min_train_cap, len(c_idx))]
        train_idx_list.append(c_idx)
        public_class_counts[c] = float(len(c_idx))
    train_idx = np.concatenate(train_idx_list)
    public_class_weights = public_class_counts / np.sum(public_class_counts)

    X_tr = torch.from_numpy(train_ds.data[train_idx]).permute(0, 3, 1, 2).float() / 255.0
    X_tr = ((X_tr - CIFAR_MEAN) / CIFAR_STD).to(device)
    y_tr_np = np.array(train_ds.targets, dtype=np.int64)[train_idx]
    y_tr = torch.from_numpy(y_tr_np).to(device)
    is_min_tr = np.isin(y_tr_np, minority_classes)

    X_te = torch.from_numpy(test_ds.data).permute(0, 3, 1, 2).float() / 255.0
    X_te = ((X_te - CIFAR_MEAN) / CIFAR_STD).to(device)
    y_te_np = np.array(test_ds.targets, dtype=np.int64)

    n_train = len(train_idx)
    q_base = min(0.5, args.batch_size / float(n_train))
    T = max(2, int(round(args.epochs / q_base)))
    delta = n_train ** (-1.1)
    print(f"[INFO] Req-6 disjoint D_train: n={n_train} (maj={np.sum(~is_min_tr)}, min={np.sum(is_min_tr)}) "
          f"| q_0={q_base:.5f}, T={T}, delta={delta:.2e}")

    # Load precomputed entropy grids for worst minority class and median majority class
    worst_min_c = str(minority_classes[0])
    ref_maj_c = str(cache["pixel"]["highest_floor_classes"][0])
    pix_grid_min = deserialize_grid(cache["pixel"]["classes"][worst_min_c]["grid"])
    pix_tr_min = cache["pixel"]["classes"][worst_min_c]["tr_sigma"]
    pix_grid_maj = deserialize_grid(cache["pixel"]["classes"][ref_maj_c]["grid"])
    pix_tr_maj = cache["pixel"]["classes"][ref_maj_c]["tr_sigma"]

    has_lpips = "lpips" in cache
    if has_lpips:
        lp_grid_min = deserialize_grid(cache["lpips"]["classes"][worst_min_c]["grid"])
        lp_tr_min = cache["lpips"]["classes"][worst_min_c]["tr_sigma"]
        lp_grid_maj = deserialize_grid(cache["lpips"]["classes"][ref_maj_c]["grid"])
        lp_tr_maj = cache["lpips"]["classes"][ref_maj_c]["tr_sigma"]

    rows = []
    for target_eps in args.eps_list:
        sigma = calibrate_sigma_for_eps(q_base, T, target_eps, delta)
        gam_maj = gamma_bits(q_base, sigma, T)
        fl_pix_maj = eval_floor_from_grid(pix_grid_maj, pix_tr_maj, gam_maj)
        fl_lp_maj = eval_floor_from_grid(lp_grid_maj, lp_tr_maj, gam_maj) if has_lpips else None

        print("\n" + "=" * 84)
        print(f"EPS <= {target_eps:.1f} | sigma={sigma:.4f}, gam_maj={gam_maj:.3f} bits | "
              f"RefMaj({ref_maj_c}) pix_rho*={fl_pix_maj['rho_lb']:.3f}, pix_Abs={fl_pix_maj['abs_rmse_lb']:.1f}")
        print("=" * 84)

        for mode in args.modes:
            for q_mult in args.q_mults:
                q_min = q_base * q_mult
                eps_min = compute_eps_rdp(q_min, sigma, T, delta)
                gam_min = gamma_bits(q_min, sigma, T)

                fl_pix_min = eval_floor_from_grid(pix_grid_min, pix_tr_min, gam_min)
                fl_lp_min = eval_floor_from_grid(lp_grid_min, lp_tr_min, gam_min) if has_lpips else None

                print(f"\n  [RUN] eps={target_eps}, mode={mode}, q_mult={q_mult:.2f} "
                      f"(eps_min={eps_min:.2f}, gam_min={gam_min:.3f} bits, "
                      f"pix_rho*_min={fl_pix_min['rho_lb']:.3f})")

                res = train_and_eval_one_run(
                    X_tr, y_tr, is_min_tr, X_te, y_te_np, minority_classes,
                    q_maj=q_base, q_min=q_min, sigma=sigma, T=T,
                    lr=args.lr, augmult=args.augmult, microbatch_size=args.microbatch,
                    reweight_mode=mode, public_class_weights=public_class_weights,
                    use_bf16=use_bf16, seed=args.seed,
                )

                row = {
                    "eps_overall": target_eps, "mode": mode, "q_mult": q_mult,
                    "eps_min": round(eps_min, 3), "gamma_min": round(gam_min, 4),
                    "maj_pix_rho": round(fl_pix_maj["rho_lb"], 4),
                    "min_pix_rho": round(fl_pix_min["rho_lb"], 4),
                    "maj_pix_abs": round(fl_pix_maj["abs_rmse_lb"], 2),
                    "min_pix_abs": round(fl_pix_min["abs_rmse_lb"], 2),
                    "maj_lpips_rho": round(fl_lp_maj["rho_lb"], 4) if has_lpips else "",
                    "min_lpips_rho": round(fl_lp_min["rho_lb"], 4) if has_lpips else "",
                    "acc_all": round(res["acc_all"] * 100, 2),
                    "acc_maj": round(res["acc_maj"] * 100, 2),
                    "acc_min": round(res["acc_min"] * 100, 2),
                    "acc_min_la": round(res["acc_min_la"] * 100, 2),
                    "acc_all_la": round(res["acc_all_la"] * 100, 2),
                    "train_sec": round(res["train_sec"], 1),
                }
                rows.append(row)
                print(
                    f"  --> Acc_All={row['acc_all']:.2f}% | Acc_Maj={row['acc_maj']:.2f}% | "
                    f"Acc_Min={row['acc_min']:.2f}% (LogitAdj: {row['acc_min_la']:.2f}%) | "
                    f"Pix_rho*: {row['min_pix_rho']:.3f} vs Maj {row['maj_pix_rho']:.3f}"
                )

                # Save incrementally after every run so partial progress is never lost
                csv_path = os.path.join(args.out_dir, "cifar10_step2b_pareto.csv")
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(rows)

    summary_path = os.path.join(args.out_dir, "cifar10_step2b_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "minority_classes": minority_classes,
            "ref_maj_class": int(ref_maj_c),
            "n_train": n_train, "q_base": q_base, "T": T, "delta": delta,
            "rows": rows,
        }, f, indent=2)
    print(f"\n[DONE] Saved Pareto CSV & JSON in {args.out_dir}/")


if __name__ == "__main__":
    main()
