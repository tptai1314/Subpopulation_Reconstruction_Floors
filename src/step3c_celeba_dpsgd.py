#!/usr/bin/env python3
"""
M10 Step 3C: CelebA 64x64 3-Seed DP-SGD Pareto Sweep (ResNet-18 GroupNorm)
--------------------------------------------------------------------------
Architecture & Training Protocol (matching Anchor #33028 Section G.4):
  - Self-contained ResNet-18 with GroupNorm (zero BatchNorm, zero inplace ReLU
    -> 100% Opacus GradSampleModule & Lemma D.2 compliant)
  - Default target label: binary `Smiling` (balanced across BOTH `attr_minority`
    and `male_young` subgroups -> avoids target/grouping attribute leakage!)
  - Exact Heterogeneous Poisson Subsampling (q_maj vs q_min for worst-off subgroup)
  - BF16/TF32 forward/backward + pure FP32 per-example L2 clipping (C=1.0)
  - Vectorized GPU Augmentation Multiplicity (augmult=4) + Warmup EMA (0.999,
    deepcopied BEFORE GradSampleModule!)
  - Strictly identity-disjoint D_train from Step 3B splits (Req 6 compliant)
  - Full CSV auto-resume across seeds/configs.

Compares (0 extra DP cost, strictly <= C L2 sensitivity per example):
  1. `plain`    @ q_mult = 1.00 (standard DP-SGD baseline, C_maj = C_min = C)
  2. `reweight` @ q_mult in {1.00, 0.75, 0.50, 0.30}:
     Asymmetric Group Clipping (C_min = C, C_maj = beta * C <= C with
     beta = clip(0.85 * (q_min/q_maj)^0.35, 0.45, 0.85)) + Group-Conditional
     Logit Adjustment (public D_perp prior) + LDAM Minority Margin.
     Why Asymmetric Clipping is mathematically necessary for binary (K=2) DP-SGD:
     for a single binary example, dL/dz = (p - y) * [1, -1] lies on a 1D ray, so
     any scalar loss weight, logit shift, or margin is canceled by L2 clipping
     whenever ||g_i|| >= C. Setting C_maj = beta * C < C = C_min boosts minority's
     relative gradient norm by 1/beta EVEN at 100% clip rate, requires NO group ID
     at test time, and incurs ZERO extra DP cost (in fact strictly lowering
     majority leakage via effective sigma_maj = sigma / beta >= sigma)!
"""

import argparse
import copy
import csv
import json
import math
import os
import time
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from opacus import GradSampleModule

from m10_core import (
    apply_augmult_gpu,
    calibrate_sigma_for_eps,
    compute_eps_rdp,
    deserialize_grid,
    enable_fast_cuda,
    eval_floor_from_grid,
    gamma_bits,
    solve_q_for_relative_equalisation,
    warmup_ema_update,
)


# =============================================================================
# 1. Self-Contained Opacus-Safe ResNet-18 GroupNorm (Zero BN, Zero Inplace ReLU)
# =============================================================================

class BasicBlockGN(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1, num_groups: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(num_groups, planes), planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(num_groups, planes), planes)
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(min(num_groups, planes), planes),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.gn1(self.conv1(x)), inplace=False)
        out = self.gn2(self.conv2(out))
        out = F.relu(out + self.shortcut(x), inplace=False)
        return out


class ResNet18_GN(nn.Module):
    """Opacus-safe ResNet-18 [2, 2, 2, 2] for 64x64 faces (stride-2 stem, GroupNorm, base_width=32 -> 2.80M params for high DP-SGD SNR)."""
    def __init__(self, num_classes: int = 2, num_groups: int = 16, base_width: int = 32):
        super().__init__()
        self.in_planes = base_width
        self.conv1 = nn.Conv2d(3, base_width, kernel_size=3, stride=2, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(num_groups, base_width), base_width)
        self.layer1 = self._make_layer(base_width, 2, stride=1, num_groups=num_groups)
        self.layer2 = self._make_layer(base_width * 2, 2, stride=2, num_groups=num_groups)
        self.layer3 = self._make_layer(base_width * 4, 2, stride=2, num_groups=num_groups)
        self.layer4 = self._make_layer(base_width * 8, 2, stride=2, num_groups=num_groups)
        self.fc = nn.Linear(base_width * 8, num_classes)

    def _make_layer(self, planes: int, num_blocks: int, stride: int, num_groups: int):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlockGN(self.in_planes, planes, stride=s, num_groups=num_groups))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.gn1(self.conv1(x)), inplace=False)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


def make_resnet18_gn(num_classes: int = 2, num_groups: int = 16, base_width: int = 32) -> nn.Module:
    return ResNet18_GN(num_classes=num_classes, num_groups=num_groups, base_width=base_width)


def train_one_celeba_run(
    imgs_tr_uint8: np.ndarray,
    y_tr_np: np.ndarray,
    is_min_tr: np.ndarray,
    imgs_te_uint8: np.ndarray,
    y_te_np: np.ndarray,
    is_min_te: np.ndarray,
    log_pi_maj: np.ndarray,
    log_pi_min: np.ndarray,
    q_maj: float,
    q_min: float,
    sigma: float,
    T: int,
    mode: str = "reweight",
    tau_la: float = 1.0,
    tau_margin: float = 0.75,
    C: float = 1.0,
    c_maj_ratio: float = 1.0,
    lr: float = 1.0,
    momentum: float = 0.9,
    augmult: int = 2,
    microbatch_size: int = 256,
    ema_decay: float = 0.985,
    use_bf16: bool = True,
    seed: int = 0,
    device: torch.device = torch.device("cuda"),
):
    """
    Zero-extra-DP-cost Asymmetric Group Clipping + Group-Conditional LA/LDAM DP-SGD:
      - Minority examples clip at C_min = C (exact noise multiplier sigma, exact eps_min/gamma_min)
      - Majority examples clip at C_maj = c_maj_ratio * C <= C (effective sigma_maj = sigma / c_maj_ratio >= sigma)
      - Uses public D_perp conditional label priors log_pi_maj, log_pi_min (0 DP cost)
      - Keeps uint8 training images (~294 MB) in GPU VRAM to eliminate CPU->GPU transfer stalls.
      - Uses 15-step linear LR warmup (pure post-processing -> 0 extra DP cost).
      - Requires NO group ID at test time.
    """
    assert 0.0 < c_maj_ratio <= 1.0, f"c_maj_ratio must be in (0, 1] for zero extra DP cost, got {c_maj_ratio}"
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    base_model = make_resnet18_gn(num_classes=2, num_groups=16, base_width=32).to(device)
    # Deepcopy EMA BEFORE Opacus GradSampleModule wrap (zero Opacus hooks in EMA!)
    ema_model = copy.deepcopy(base_model).eval()
    model = GradSampleModule(base_model)

    params = [p for p in model.parameters() if p.requires_grad]
    velocities = [torch.zeros_like(p, dtype=torch.float32) for p in params]

    # Pre-stage uint8 training images & labels on GPU (~294 MB for 24k 64x64 images)
    imgs_tr_gpu = torch.from_numpy(imgs_tr_uint8).permute(0, 3, 1, 2).contiguous().to(device)
    y_tr_gpu = torch.from_numpy(y_tr_np).to(device)
    is_min_tr_gpu = torch.from_numpy(is_min_tr).to(device)

    n_train = len(y_tr_np)
    probs = np.where(is_min_tr, q_min, q_maj).astype(np.float64)
    exp_batch = float(np.sum(probs))

    use_reweight = (mode == "reweight")
    log_pi_maj_t = torch.tensor(log_pi_maj, device=device, dtype=torch.float32).view(1, 2)
    log_pi_min_t = torch.tensor(log_pi_min, device=device, dtype=torch.float32).view(1, 2)
    ldam_margin_min = float(tau_margin * math.log(max(1.0, q_maj / max(q_min, 1e-6)))) if use_reweight else 0.0

    amp_enabled = use_bf16 and (device.type == "cuda") and torch.cuda.is_bf16_supported()
    t_start = time.time()

    clip_cnt_maj = tot_cnt_maj = 0
    clip_cnt_min = tot_cnt_min = 0

    for step in range(1, T + 1):
        batch_idx = np.where(rng.random(n_train) < probs)[0]
        grad_sums = [torch.zeros_like(p, dtype=torch.float32) for p in params]

        if len(batch_idx) > 0:
            for mb_start in range(0, len(batch_idx), microbatch_size):
                mb_idx = batch_idx[mb_start : mb_start + microbatch_size]
                B_mb = len(mb_idx)
                idx_t = torch.from_numpy(mb_idx).to(device)

                imgs = imgs_tr_gpu[idx_t].float() / 127.5 - 1.0
                imgs = apply_augmult_gpu(imgs, augmult=augmult, pad_px=4)
                ys = y_tr_gpu[idx_t].repeat(augmult)
                min_mask_mb = is_min_tr_gpu[idx_t]
                min_mask_rep = min_mask_mb.repeat(augmult)

                model.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    logits = model(imgs)
                    if use_reweight:
                        # Group-conditional logit adjustment (public D_perp prior)
                        la_shift = torch.where(min_mask_rep.unsqueeze(1), log_pi_min_t, log_pi_maj_t)
                        logits_loss = logits + tau_la * la_shift
                        # LDAM positive margin on true class for minority subgroup
                        if ldam_margin_min > 0.0:
                            one_hot = F.one_hot(ys, num_classes=2).to(logits_loss.dtype)
                            margin_vec = one_hot * (min_mask_rep.to(logits_loss.dtype).unsqueeze(1) * ldam_margin_min)
                            logits_loss = logits_loss - margin_vec
                    else:
                        logits_loss = logits
                    loss = F.cross_entropy(logits_loss, ys, reduction="sum") / float(augmult)
                loss.backward()

                # Pure FP32 per-example norm & L2 clipping at fixed C=1.0
                avg_grads = []
                sq_norms = torch.zeros(B_mb, device=device, dtype=torch.float32)
                for p in params:
                    gs = p.grad_sample.float().view(augmult, B_mb, *p.shape).sum(dim=0)
                    avg_grads.append(gs)
                    sq_norms += torch.sum(gs.reshape(B_mb, -1) ** 2, dim=1)

                norms = torch.sqrt(sq_norms).clamp(min=1e-12)
                c_per_ex = torch.where(
                    min_mask_mb,
                    torch.full_like(norms, C),
                    torch.full_like(norms, C * c_maj_ratio),
                )
                clipped = norms > c_per_ex
                if min_mask_mb.any():
                    clip_cnt_min += int(clipped[min_mask_mb].sum().item())
                    tot_cnt_min += int(min_mask_mb.sum().item())
                if (~min_mask_mb).any():
                    clip_cnt_maj += int(clipped[~min_mask_mb].sum().item())
                    tot_cnt_maj += int((~min_mask_mb).sum().item())

                clip_factors = torch.clamp(c_per_ex / norms, max=1.0)
                for p_idx, gs in enumerate(avg_grads):
                    view_shape = (B_mb,) + (1,) * (gs.ndim - 1)
                    grad_sums[p_idx] += torch.sum(gs * clip_factors.view(view_shape), dim=0)
                for p in params:
                    p.grad_sample = None

        lr_cur = lr * min(1.0, step / 15.0)
        with torch.no_grad():
            for p_idx, p in enumerate(params):
                noise = torch.randn(p.shape, device=device, dtype=torch.float32) * (sigma * C)
                g_noisy = (grad_sums[p_idx] + noise) / max(1.0, exp_batch)
                velocities[p_idx].mul_(momentum).add_(g_noisy)
                p.add_(velocities[p_idx].to(p.dtype), alpha=-lr_cur)
            warmup_ema_update(ema_model, base_model, step=step, base_decay=ema_decay)

        if step == 1 or step % max(1, T // 3) == 0 or step == T:
            print(f"    step {step:4d}/{T} | batch={len(batch_idx):4d} | elapsed={time.time()-t_start:.1f}s", flush=True)

    ema_model.eval()
    preds_list = []
    with torch.no_grad():
        for start in range(0, len(imgs_te_uint8), 256):
            imgs = torch.from_numpy(imgs_te_uint8[start : start + 256]).permute(0, 3, 1, 2).to(device).float() / 127.5 - 1.0
            preds_list.append(ema_model(imgs).argmax(dim=1).cpu().numpy())
    preds = np.concatenate(preds_list)

    acc_all = float(np.mean(preds == y_te_np))
    acc_maj = float(np.mean(preds[~is_min_te] == y_te_np[~is_min_te]))
    acc_min = float(np.mean(preds[is_min_te] == y_te_np[is_min_te]))
    min_y0 = is_min_te & (y_te_np == 0)
    min_y1 = is_min_te & (y_te_np == 1)
    min_bal_acc = 0.5 * (
        (float(np.mean(preds[min_y0] == 0)) if np.any(min_y0) else acc_min)
        + (float(np.mean(preds[min_y1] == 1)) if np.any(min_y1) else acc_min)
    )

    del model, base_model, ema_model, velocities, imgs_tr_gpu, y_tr_gpu, is_min_tr_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "acc_all": acc_all, "acc_maj": acc_maj, "acc_min": acc_min,
        "min_bal_acc": min_bal_acc,
        "clip_frac_maj": clip_cnt_maj / max(1, tot_cnt_maj),
        "clip_frac_min": clip_cnt_min / max(1, tot_cnt_min),
        "train_sec": time.time() - t_start,
    }


def _row_key(r: dict):
    return (round(float(r["eps_overall"]), 4), str(r["mode"]), round(float(r["q_mult"]), 4), int(r["seed"]))


def load_existing_rows(csv_path: str) -> list:
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_summary(rows: list, out_path: str):
    if not rows:
        return
    grouped = defaultdict(list)
    for r in rows:
        grouped[(float(r["eps_overall"]), str(r["mode"]), float(r["q_mult"]))].append(r)
    agg = []
    for (eps, mode, qm), grp in sorted(grouped.items()):
        r0 = grp[0]
        def ms(col):
            v = [float(x[col]) for x in grp]
            return round(float(np.mean(v)), 2), round(float(np.std(v)), 2)
        aa_m, aa_s = ms("acc_all")
        amaj_m, amaj_s = ms("acc_maj")
        amin_m, amin_s = ms("acc_min")
        mbal_m, mbal_s = ms("min_bal_acc")
        agg.append({
            "grouping": r0["grouping"], "target_attr": r0["target_attr"], "min_group": r0["min_group"],
            "eps_overall": eps, "mode": mode, "q_mult": qm, "n_seeds": len(grp),
            "c_maj_ratio": r0["c_maj_ratio"], "eps_maj_eff": r0["eps_maj_eff"],
            "eps_min": r0["eps_min"], "gamma_min": r0["gamma_min"],
            "maj_pix_rho": r0["maj_pix_rho"], "maj_eff_pix_rho": r0["maj_eff_pix_rho"],
            "min_pix_rho": r0["min_pix_rho"],
            "maj_pix_abs": r0["maj_pix_abs"], "min_pix_abs": r0["min_pix_abs"],
            "maj_lpips_rho": r0["maj_lpips_rho"], "min_lpips_rho": r0["min_lpips_rho"],
            "prior_ceiling_pix": r0["prior_ceiling_pix"],
            "acc_all_mean": aa_m, "acc_all_std": aa_s,
            "acc_maj_mean": amaj_m, "acc_maj_std": amaj_s,
            "acc_min_mean": amin_m, "acc_min_std": amin_s,
            "min_bal_acc_mean": mbal_m, "min_bal_acc_std": mbal_s,
        })
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(agg[0].keys()))
        writer.writeheader()
        writer.writerows(agg)


def main():
    parser = argparse.ArgumentParser(description="M10 Step 3C: CelebA 3-Seed DP-SGD (ResNet-18 GN)")
    parser.add_argument("--audit-cache", type=str, required=True, help="Path to celeba_audit_cache.json")
    parser.add_argument("--grouping", type=str, default="attr_minority", choices=["attr_minority", "male_young"])
    parser.add_argument("--target-attr", type=str, default="Smiling", choices=["Smiling", "Male"],
                        help="Binary classification label (default: Smiling, clean across all groupings)")
    parser.add_argument("--min-group", type=str, default=None, help="Override minority group (default: worst pixel floor)")
    parser.add_argument("--out-dir", type=str, default="./results_step3c_celeba")
    parser.add_argument("--max-train", type=int, default=24000, help="Total D_train cap (100% minority preserved)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--eps-list", type=float, nargs="+", default=[4.0, 8.0, 16.0])
    parser.add_argument("--q-mults", type=float, nargs="+", default=[1.0, 0.75, 0.50, 0.30])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--microbatch", type=int, default=256)
    parser.add_argument("--augmult", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.985)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--include-plain-sweep", action="store_true",
                        help="Also run plain (C_maj=1.0) across all q_mults for Pareto comparison")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    # Scientific rigor guard: never predict the sensitive grouping attribute itself!
    if args.grouping == "male_young" and args.target_attr == "Male":
        raise ValueError(
            "Invalid setup: cannot use --target-attr Male with --grouping male_young "
            "(every subgroup would have 100% single-class label!). Use --target-attr Smiling."
        )

    enable_fast_cuda()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.audit_cache, "r", encoding="utf-8") as f:
        cache = json.load(f)
    cache_dir_abs = os.path.dirname(os.path.abspath(args.audit_cache))
    gcache = cache["groupings"][args.grouping]
    splits_path = gcache["splits_path"]
    if not os.path.exists(splits_path):
        cand = os.path.join(cache_dir_abs, os.path.basename(splits_path))
        if os.path.exists(cand):
            splits_path = cand
    splits = np.load(splits_path)
    npz_path = cache["cache_npz"]
    if not os.path.exists(npz_path):
        cand_npz = os.path.join(cache_dir_abs, os.path.basename(npz_path))
        if os.path.exists(cand_npz):
            npz_path = cand_npz
    pack = np.load(npz_path)
    imgs_all = pack["imgs"]
    y_all = pack[f"attr_{args.target_attr}"]

    maj_name = gcache["maj_name"]
    min_name = args.min_group or gcache["pixel"]["worst_min_group"]
    print(f"[INFO] CelebA Task={args.target_attr} | Grouping={args.grouping} | Maj={maj_name} vs. Worst-off Min={min_name}")

    if args.smoke:
        args.seeds = [0]
        args.eps_list = [8.0]
        args.q_mults = [1.0, 0.5]
        args.epochs = 2
        args.augmult = 2
        args.max_train = 4000
        args.microbatch = 64

    rng = np.random.default_rng(2027)
    group_names = list(gcache["pixel"]["groups"].keys())

    # Estimate group-conditional label priors STRICTLY on public D_perp (zero extra DP cost!)
    def _perp_log_prior(idx_arr):
        ys = y_all[idx_arr]
        p1 = (float(np.sum(ys == 1)) + 1.0) / (len(ys) + 2.0)  # Laplace-smoothed public prior
        p0 = 1.0 - p1
        return np.log(np.array([p0, p1], dtype=np.float64)), p1

    min_perp_idx = splits[f"{min_name}_perp"]
    other_perp_idx = np.concatenate([splits[f"{gn}_perp"] for gn in group_names if gn != min_name])
    log_pi_min, p1_min = _perp_log_prior(min_perp_idx)
    log_pi_maj, p1_maj = _perp_log_prior(other_perp_idx)
    print(f"[INFO] Public D_perp P({args.target_attr}=1): Maj={p1_maj:.3f}, Min={p1_min:.3f} (0 DP cost)")

    min_tr_idx = splits[f"{min_name}_train"]
    other_tr_idx = np.concatenate([splits[f"{gn}_train"] for gn in group_names if gn != min_name])
    if len(min_tr_idx) + len(other_tr_idx) > args.max_train:
        keep_other = max(1000, args.max_train - len(min_tr_idx))
        other_tr_idx = rng.choice(other_tr_idx, size=min(keep_other, len(other_tr_idx)), replace=False)

    tr_idx = np.concatenate([other_tr_idx, min_tr_idx])
    is_min_tr = np.concatenate([np.zeros(len(other_tr_idx), dtype=bool), np.ones(len(min_tr_idx), dtype=bool)])

    te_idx_list, is_min_te_list = [], []
    for gn in group_names:
        idx_te = splits[f"{gn}_test"]
        te_idx_list.append(idx_te)
        is_min_te_list.append(np.full(len(idx_te), gn == min_name, dtype=bool))
    te_idx = np.concatenate(te_idx_list)
    is_min_te = np.concatenate(is_min_te_list)

    imgs_tr = imgs_all[tr_idx]
    y_tr = y_all[tr_idx]
    imgs_te = imgs_all[te_idx]
    y_te = y_all[te_idx]

    n_train = len(tr_idx)
    q_base = min(0.5, args.batch_size / float(n_train))
    T = max(2, int(round(args.epochs / q_base)))
    delta = n_train ** (-1.1)
    print(f"[INFO] Req-6 identity-disjoint D_train: n={n_train} (min={np.sum(is_min_tr)}) | q_0={q_base:.5f}, T={T}, delta={delta:.2e}")

    pix_grid_maj = deserialize_grid(gcache["pixel"]["groups"][maj_name]["grid"])
    pix_tr_maj = gcache["pixel"]["groups"][maj_name]["tr_sigma"]
    pix_grid_min = deserialize_grid(gcache["pixel"]["groups"][min_name]["grid"])
    pix_tr_min = gcache["pixel"]["groups"][min_name]["tr_sigma"]

    has_lpips = "lpips" in gcache
    if has_lpips:
        lp_grid_maj = deserialize_grid(gcache["lpips"]["groups"][maj_name]["grid"])
        lp_tr_maj = gcache["lpips"]["groups"][maj_name]["tr_sigma"]
        lp_grid_min = deserialize_grid(gcache["lpips"]["groups"][min_name]["grid"])
        lp_tr_min = gcache["lpips"]["groups"][min_name]["tr_sigma"]

    if args.include_plain_sweep:
        schedule = [("plain", qm) for qm in args.q_mults] + [("reweight", qm) for qm in args.q_mults]
    else:
        schedule = [("plain", 1.0)] + [("reweight", qm) for qm in args.q_mults]
    raw_csv = os.path.join(args.out_dir, f"celeba_step3c_{args.grouping}_{args.target_attr.lower()}_raw.csv")
    agg_csv = os.path.join(args.out_dir, f"celeba_step3c_{args.grouping}_{args.target_attr.lower()}_summary.csv")

    rows = [] if args.no_resume else load_existing_rows(raw_csv)
    done_keys = {_row_key(r) for r in rows}
    if done_keys:
        print(f"[RESUME] Loaded {len(done_keys)} completed runs from {raw_csv}")

    for target_eps in args.eps_list:
        sigma = calibrate_sigma_for_eps(q_base, T, target_eps, delta)
        gam_maj = gamma_bits(q_base, sigma, T)
        fl_pix_maj = eval_floor_from_grid(pix_grid_maj, pix_tr_maj, gam_maj)
        fl_pix_min0 = eval_floor_from_grid(pix_grid_min, pix_tr_min, 0.0)
        prior_ceiling_pix = fl_pix_min0["abs_rmse_lb"] < fl_pix_maj["abs_rmse_lb"]
        fl_lp_maj = eval_floor_from_grid(lp_grid_maj, lp_tr_maj, gam_maj) if has_lpips else None

        feas, q_star, rho0 = solve_q_for_relative_equalisation(
            pix_grid_min, pix_tr_min, fl_pix_maj["rho_lb"], q_base, sigma, T
        )
        print(f"\n[EPS={target_eps}] sigma={sigma:.3f} | Maj pix_Abs={fl_pix_maj['abs_rmse_lb']:.1f}, "
              f"Min ceiling={fl_pix_min0['abs_rmse_lb']:.1f} (prior_ceiling={prior_ceiling_pix}) | "
              f"Rel-Eq feasible={feas}, q*/q0={q_star/q_base:.3f}")

        for mode, q_mult in schedule:
            q_min = q_base * q_mult
            c_maj_ratio = float(np.clip(0.85 * (q_mult ** 0.35), 0.45, 0.85)) if mode == "reweight" else 1.0
            sigma_maj_eff = sigma / c_maj_ratio
            eps_maj_eff = compute_eps_rdp(q_base, sigma_maj_eff, T, delta)
            gam_maj_eff = gamma_bits(q_base, sigma_maj_eff, T)
            fl_pix_maj_eff = eval_floor_from_grid(pix_grid_maj, pix_tr_maj, gam_maj_eff)

            eps_min = compute_eps_rdp(q_min, sigma, T, delta)
            gam_min = gamma_bits(q_min, sigma, T)
            fl_pix_min = eval_floor_from_grid(pix_grid_min, pix_tr_min, gam_min)
            fl_lp_min = eval_floor_from_grid(lp_grid_min, lp_tr_min, gam_min) if has_lpips else None

            for sd in args.seeds:
                key = (round(float(target_eps), 4), str(mode), round(float(q_mult), 4), int(sd))
                if key in done_keys:
                    print(f"  [SKIP DONE] eps={target_eps} | mode={mode:<8} | q_mult={q_mult:.2f} | seed={sd}")
                    continue

                print(f"\n  [RUN] eps={target_eps} | mode={mode:<8} | q_mult={q_mult:.2f} | C_maj/C={c_maj_ratio:.2f} | seed={sd}", flush=True)
                res = train_one_celeba_run(
                    imgs_tr, y_tr, is_min_tr, imgs_te, y_te, is_min_te,
                    log_pi_maj=log_pi_maj, log_pi_min=log_pi_min,
                    q_maj=q_base, q_min=q_min, sigma=sigma, T=T, mode=mode,
                    c_maj_ratio=c_maj_ratio,
                    lr=args.lr, augmult=args.augmult, microbatch_size=args.microbatch,
                    ema_decay=args.ema_decay,
                    use_bf16=True, seed=2027 + sd, device=device,
                )
                rows.append({
                    "grouping": args.grouping, "target_attr": args.target_attr, "min_group": min_name,
                    "eps_overall": target_eps, "mode": mode, "q_mult": q_mult, "seed": sd,
                    "c_maj_ratio": round(c_maj_ratio, 3), "eps_maj_eff": round(eps_maj_eff, 3),
                    "eps_min": round(eps_min, 3), "gamma_min": round(gam_min, 4),
                    "maj_pix_rho": round(fl_pix_maj["rho_lb"], 4),
                    "maj_eff_pix_rho": round(fl_pix_maj_eff["rho_lb"], 4),
                    "min_pix_rho": round(fl_pix_min["rho_lb"], 4),
                    "maj_pix_abs": round(fl_pix_maj["abs_rmse_lb"], 2), "min_pix_abs": round(fl_pix_min["abs_rmse_lb"], 2),
                    "maj_lpips_rho": round(fl_lp_maj["rho_lb"], 4) if has_lpips else "",
                    "min_lpips_rho": round(fl_lp_min["rho_lb"], 4) if has_lpips else "",
                    "prior_ceiling_pix": prior_ceiling_pix,
                    "acc_all": round(res["acc_all"] * 100, 2),
                    "acc_maj": round(res["acc_maj"] * 100, 2),
                    "acc_min": round(res["acc_min"] * 100, 2),
                    "min_bal_acc": round(res["min_bal_acc"] * 100, 2),
                    "clip_frac_maj": round(res["clip_frac_maj"], 3),
                    "clip_frac_min": round(res["clip_frac_min"], 3),
                    "train_sec": round(res["train_sec"], 1),
                })
                done_keys.add(key)
                with open(raw_csv, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(rows)
                write_summary(rows, agg_csv)

    print(f"\n[DONE] Step 3C CelebA complete -> {agg_csv}")


if __name__ == "__main__":
    main()
