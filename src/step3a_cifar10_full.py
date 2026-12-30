#!/usr/bin/env python3
"""
M10 Step 3A: CIFAR-10 Full 3-Seed GPU Suite (Pruned Grid + Ablations + Auto-Resume)
-----------------------------------------------------------------------------------
Builds on Step 2 Pilot (which proved `plain` collapses for q<1 and
Logit-Adjusted DP-SGD achieves Strict Pareto Dominance):
  1. Auditing Tax Curve (Ablation): smooth n_est in {200, 400, 800, 1200, 1700}
     on Pixel & LPIPS for representative worst-floor / highest-floor / LPIPS-reversal classes.
  2. Multi-step Subsampled Attack Audit: compares (q=1, T=1) vs (q=0.02, T=100)
     at matched gamma in {2.0, 5.0, 8.0} bits across all 10 classes (0 violations).
  3. Full 3-Seed DP-SGD (WRN-16-4 GroupNorm + BF16/TF32 + Warmup EMA + augmult=4):
     Pruned efficient grid:
       - plain    @ q_mult = 1.00 (standard DP-SGD baseline)
       - reweight @ q_mult in {1.00, 0.75, 0.50, 0.30} (Logit-Adjusted DP-SGD,
         Menon et al. ICLR 2021, with public/D_perp prior pi_y -> 0 extra DP cost)
     across eps in {8.0, 16.0} and seeds {0, 1, 2}.
     Includes strict pre-GradSampleModule EMA deepcopy, restricted audit-only LPIPS
     extraction, vectorized GPU augmult, microbatch=128 default, and CSV auto-resume.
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
from torchvision import datasets
from opacus import GradSampleModule

from m10_core import (
    ExactLPIPSFeatureExtractor,
    apply_augmult_gpu,
    calibrate_group_gpu,
    calibrate_sigma_for_eps,
    compute_eps_rdp,
    deserialize_grid,
    enable_fast_cuda,
    eval_floor_from_grid,
    gamma_bits,
    get_kronecker_factors,
    precompute_entropy_grid_mom_gpu,
    run_posterior_mean_attack_gpu,
    solve_q_for_relative_equalisation,
    warmup_ema_update,
)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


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
        self.block1 = self._make_layer(ch[0], ch[1], 2, 1, num_groups)
        self.block2 = self._make_layer(ch[1], ch[2], 2, 2, num_groups)
        self.block3 = self._make_layer(ch[2], ch[3], 2, 2, num_groups)
        self.gn_final = nn.GroupNorm(min(num_groups, ch[3]), ch[3])
        self.fc = nn.Linear(ch[3], num_classes)

    def _make_layer(self, in_p, out_p, n_blocks, stride, num_groups):
        layers = [WRNBlockGN(in_p, out_p, stride, num_groups)]
        for _ in range(1, n_blocks):
            layers.append(WRNBlockGN(out_p, out_p, 1, num_groups))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = F.relu(self.gn_final(x))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


@torch.no_grad()
def extract_lpips_indexed(
    imgs_uint8: np.ndarray,
    audit_indices: np.ndarray,
    extractor: ExactLPIPSFeatureExtractor,
    batch_size: int = 256,
):
    """Extracts Psi_LPIPS ONLY for the required audit indices (saves >55% compute & RAM)."""
    uniq = np.unique(audit_indices)
    id_to_pos = {int(idx): pos for pos, idx in enumerate(uniq)}
    out_list = []
    for start in range(0, len(uniq), batch_size):
        sub = imgs_uint8[uniq[start : start + batch_size]]
        b = torch.from_numpy(sub).permute(0, 3, 1, 2).float() / 255.0
        out_list.append(extractor(b).cpu())
    feats = torch.cat(out_list, dim=0)
    return feats, id_to_pos


def _gather_indexed(feats: torch.Tensor, indices: np.ndarray, id_to_pos: dict = None) -> torch.Tensor:
    if id_to_pos is None:
        return feats[indices]
    pos = np.array([id_to_pos[int(i)] for i in indices], dtype=np.int64)
    return feats[pos]


def run_auditing_tax_ablation(
    pixel_feats: torch.Tensor,
    lpips_feats: torch.Tensor,
    lpips_map: dict,
    splits: dict,
    target_classes: list,
    n_est_grid: list,
    gammas: tuple,
    device: torch.device,
    out_dir: str,
    seed: int = 2027,
):
    print("\n" + "=" * 84)
    print(f"STEP 3A-1: AUDITING TAX CURVE ABLATION | classes={target_classes} | n_est={n_est_grid}")
    print("=" * 84)

    rows = []
    modalities = [("pixel", pixel_feats, None, 3072, [4, 8, 16, 32])]
    if lpips_feats is not None:
        modalities.append(("lpips", lpips_feats, lpips_map, 32768, [4, 8, 16, 32]))

    nu2_grid = [0.2, 0.4, 0.8, 1.6, 3.2, 6.4]

    for mod_name, feats_cpu, idx_map, m, K_grid in modalities:
        factors = get_kronecker_factors(m, device=device, dtype=torch.float32)
        for c in target_classes:
            Xp = _gather_indexed(feats_cpu, splits[f"c{c}_perp"], idx_map).to(device)
            calib = calibrate_group_gpu(Xp, m=m, seed=seed + c + 1)
            del Xp
            c_est_all = splits[f"c{c}_est"]
            for n_est in n_est_grid:
                n_use = min(int(n_est), len(c_est_all))
                Xe = _gather_indexed(feats_cpu, c_est_all[:n_use], idx_map).to(device)
                g_stats = precompute_entropy_grid_mom_gpu(
                    Xe, calib, K_grid, nu2_grid, factors,
                    n_mc_per_rep=2, seed=seed + 1000 + n_use + c,
                )
                del Xe
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                for gamma in gammas:
                    fl = eval_floor_from_grid(g_stats, calib["tr_sigma"], gamma)
                    rows.append({
                        "modality": mod_name, "class_id": c, "class_name": CIFAR10_CLASSES[c],
                        "n_est": n_use, "gamma_bits": gamma,
                        "rho_lb": round(fl["rho_lb"], 4), "rho_pt": round(fl["rho_pt"], 4),
                        "abs_lb": round(fl["abs_rmse_lb"], 4), "margin_bits": round(fl["margin_bits"], 4),
                    })
            print(f"  [Tax Curve] {mod_name:<5} class {c}_{CIFAR10_CLASSES[c]} done.", flush=True)

    csv_path = os.path.join(out_dir, "cifar10_step3a_auditing_tax_curve.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[SAVED] {csv_path}")


def run_multistep_attack_audit(
    pixel_feats: torch.Tensor,
    lpips_feats: torch.Tensor,
    lpips_map: dict,
    splits: dict,
    cache: dict,
    gammas: tuple,
    device: torch.device,
    out_dir: str,
    seed: int = 2027,
):
    print("\n" + "=" * 84)
    print("STEP 3A-2: SINGLE-STEP (q=1,T=1) vs. MULTI-STEP (q=0.02,T=100) ATTACK AUDIT")
    print("=" * 84)

    rows = []
    violations = 0
    modalities = [("pixel", pixel_feats, None)]
    if lpips_feats is not None and "lpips" in cache:
        modalities.append(("lpips", lpips_feats, lpips_map))

    for mod_name, feats_cpu, idx_map in modalities:
        for gamma in gammas:
            for c in range(10):
                grid_c = deserialize_grid(cache[mod_name]["classes"][str(c)]["grid"])
                tr_c = cache[mod_name]["classes"][str(c)]["tr_sigma"]
                fl = eval_floor_from_grid(grid_c, tr_c, gamma)

                Xt = _gather_indexed(feats_cpu, splits[f"c{c}_targ"], idx_map).to(device)
                Xsh = _gather_indexed(feats_cpu, splits[f"c{c}_est"], idx_map).to(device)
                atk_1 = run_posterior_mean_attack_gpu(Xt, Xsh, gamma=gamma, q=1.0, T=1, C=0.3, seed=seed + c)
                atk_100 = run_posterior_mean_attack_gpu(Xt, Xsh, gamma=gamma, q=0.02, T=100, C=0.3, seed=seed + 50 + c)
                del Xt, Xsh

                v1 = (atk_1["abs_rmse"] + 2.0 * atk_1["se_abs_rmse"]) < fl["abs_rmse_lb"]
                v100 = (atk_100["abs_rmse"] + 2.0 * atk_100["se_abs_rmse"]) < fl["abs_rmse_lb"]
                violations += int(v1) + int(v100)

                rows.append({
                    "modality": mod_name, "gamma_bits": gamma, "class_id": c, "class_name": CIFAR10_CLASSES[c],
                    "abs_lb": round(fl["abs_rmse_lb"], 4), "rho_lb": round(fl["rho_lb"], 4),
                    "atk1_abs": round(atk_1["abs_rmse"], 4), "atk1_rho": round(atk_1["rho_emp"], 4),
                    "atk1_se": round(atk_1["se_abs_rmse"], 4),
                    "atk100_abs": round(atk_100["abs_rmse"], 4), "atk100_rho": round(atk_100["rho_emp"], 4),
                    "atk100_se": round(atk_100["se_abs_rmse"], 4),
                })
        print(f"  [Attack Audit] {mod_name} done (cumulative violations={violations}).", flush=True)

    csv_path = os.path.join(out_dir, "cifar10_step3a_multistep_attacks.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[SAVED] {csv_path} (total violations={violations})")


def train_one_cifar10_run(
    X_train_gpu: torch.Tensor,
    y_train_gpu: torch.Tensor,
    is_min_train: np.ndarray,
    X_test_gpu: torch.Tensor,
    y_test_np: np.ndarray,
    minority_classes: list,
    public_class_counts: np.ndarray,
    q_maj: float,
    q_min: float,
    sigma: float,
    T: int,
    mode: str = "reweight",
    tau_train: float = 1.0,
    C: float = 1.0,
    lr: float = 1.0,
    momentum: float = 0.9,
    augmult: int = 4,
    microbatch_size: int = 128,
    ema_decay: float = 0.999,
    use_bf16: bool = True,
    seed: int = 0,
):
    """
    Logit-Adjusted DP-SGD (Menon et al., ICLR 2021) under heterogeneous Poisson subsampling:
      - Effective public sampling prior pi_eff[c] proportional to q_c * public_count[c]
      - Training loss adds tau_train * log(pi_eff) to logits BEFORE C=1.0 L2 clipping
        (zero extra DP cost: sensitivity remains strictly C and pi_eff uses public/D_perp counts)
      - BF16 autocast for forward/backward; pure FP32 for per-sample norm, clipping, noise & SGD update.
    """
    device = X_train_gpu.device
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    base_model = WideResNet16_4_GN(num_classes=10, widen_factor=4, num_groups=16).to(device)
    # Deepcopy EMA BEFORE wrapping with Opacus GradSampleModule (prevents copying Opacus hooks!)
    ema_model = copy.deepcopy(base_model).eval()
    model = GradSampleModule(base_model)

    params = [p for p in model.parameters() if p.requires_grad]
    velocities = [torch.zeros_like(p, dtype=torch.float32) for p in params]

    n_train = len(is_min_train)
    probs = np.where(is_min_train, q_min, q_maj).astype(np.float64)
    exp_batch = float(np.sum(probs))

    # Effective class prior from public/D_perp counts * public sampling rates q_c (0 DP cost!)
    q_per_class = np.array([q_min if c in minority_classes else q_maj for c in range(10)], dtype=np.float64)
    eff_counts = public_class_counts * q_per_class
    pi_eff = eff_counts / np.sum(eff_counts)
    log_pi_gpu = torch.tensor(np.log(np.maximum(pi_eff, 1e-12)), device=device, dtype=torch.float32).view(1, 10)
    use_la_train = (mode == "reweight")

    amp_enabled = use_bf16 and (device.type == "cuda") and torch.cuda.is_bf16_supported()
    t_start = time.time()

    for step in range(1, T + 1):
        batch_idx = np.where(rng.random(n_train) < probs)[0]
        grad_sums = [torch.zeros_like(p, dtype=torch.float32) for p in params]

        if len(batch_idx) > 0:
            for mb_start in range(0, len(batch_idx), microbatch_size):
                mb_idx = batch_idx[mb_start : mb_start + microbatch_size]
                B_mb = len(mb_idx)
                idx_t = torch.from_numpy(mb_idx).to(device)

                imgs = apply_augmult_gpu(X_train_gpu[idx_t], augmult=augmult, pad_px=4)
                ys = y_train_gpu[idx_t].repeat(augmult)

                model.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    logits = model(imgs)
                    logits_loss = (logits + tau_train * log_pi_gpu) if use_la_train else logits
                    loss = F.cross_entropy(logits_loss, ys, reduction="sum") / float(augmult)
                loss.backward()

                # Pure FP32 per-example norm & L2 clipping at C=1.0
                avg_grads = []
                sq_norms = torch.zeros(B_mb, device=device, dtype=torch.float32)
                for p in params:
                    gs = p.grad_sample.float().view(augmult, B_mb, *p.shape).sum(dim=0)
                    avg_grads.append(gs)
                    sq_norms += torch.sum(gs.reshape(B_mb, -1) ** 2, dim=1)

                norms = torch.sqrt(sq_norms).clamp(min=1e-12)
                clip_factors = torch.clamp(C / norms, max=1.0)

                for p_idx, gs in enumerate(avg_grads):
                    view_shape = (B_mb,) + (1,) * (gs.ndim - 1)
                    grad_sums[p_idx] += torch.sum(gs * clip_factors.view(view_shape), dim=0)

                for p in params:
                    p.grad_sample = None

        with torch.no_grad():
            for p_idx, p in enumerate(params):
                noise = torch.randn(p.shape, device=device, dtype=torch.float32) * (sigma * C)
                g_noisy = (grad_sums[p_idx] + noise) / max(1.0, exp_batch)
                velocities[p_idx].mul_(momentum).add_(g_noisy)
                p.add_(velocities[p_idx].to(p.dtype), alpha=-lr)
            warmup_ema_update(ema_model, base_model, step=step, base_decay=ema_decay)

        if step == 1 or step % max(1, T // 3) == 0 or step == T:
            print(f"    step {step:4d}/{T} | batch={len(batch_idx):4d} | elapsed={time.time()-t_start:.1f}s", flush=True)

    ema_model.eval()
    logits_list = []
    with torch.no_grad():
        for start in range(0, len(X_test_gpu), 256):
            logits_list.append(ema_model(X_test_gpu[start : start + 256]).float().cpu())
    all_logits = torch.cat(logits_list, dim=0)

    def eval_logits(lg: torch.Tensor):
        preds = lg.argmax(dim=1).numpy()
        min_mask = np.isin(y_test_np, minority_classes)
        return (
            float(np.mean(preds == y_test_np)),
            float(np.mean(preds[~min_mask] == y_test_np[~min_mask])),
            float(np.mean(preds[min_mask] == y_test_np[min_mask])),
        )

    # Raw EMA accuracy (no post-hoc shift -> clean evaluation of training method)
    acc_all, acc_maj, acc_min = eval_logits(all_logits)

    # Clean post-hoc Logit Adjustment (tau_post=1.0 on plain; incremental +0.5*log(q_0/q_g) on reweight)
    log_pi_cpu = torch.tensor(np.log(np.maximum(pi_eff, 1e-12)), dtype=torch.float32).view(1, 10)
    if mode == "plain":
        la_logits = all_logits - 1.0 * log_pi_cpu
    else:
        q_adj = torch.tensor(
            [math.log(q_maj / max(q_min, 1e-6)) if c in minority_classes else 0.0 for c in range(10)],
            dtype=torch.float32,
        ).view(1, 10)
        la_logits = all_logits + 0.5 * q_adj
    acc_all_la, acc_maj_la, acc_min_la = eval_logits(la_logits)

    del model, base_model, ema_model, velocities
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "acc_all": acc_all, "acc_maj": acc_maj, "acc_min": acc_min,
        "acc_all_la": acc_all_la, "acc_maj_la": acc_maj_la, "acc_min_la": acc_min_la,
        "train_sec": time.time() - t_start,
    }


def _row_key(r: dict):
    return (round(float(r["eps_overall"]), 4), str(r["mode"]), round(float(r["q_mult"]), 4), int(r["seed"]))


def load_existing_rows(csv_path: str) -> list:
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def write_aggregated_csv(rows: list, out_path: str):
    if not rows:
        return
    grouped = defaultdict(list)
    for r in rows:
        key = (float(r["eps_overall"]), str(r["mode"]), float(r["q_mult"]))
        grouped[key].append(r)

    agg_rows = []
    for (eps, mode, qm), grp in sorted(grouped.items()):
        r0 = grp[0]
        def ms(col):
            vals = [float(x[col]) for x in grp]
            return round(float(np.mean(vals)), 2), round(float(np.std(vals)), 2)
        aa_m, aa_s = ms("acc_all")
        amaj_m, amaj_s = ms("acc_maj")
        amin_m, amin_s = ms("acc_min")
        ala_m, ala_s = ms("acc_all_la")
        mla_m, mla_s = ms("acc_min_la")
        agg_rows.append({
            "eps_overall": eps, "mode": mode, "q_mult": qm, "n_seeds": len(grp),
            "eps_min": r0["eps_min"], "gamma_min": r0["gamma_min"],
            "maj_pix_rho": r0["maj_pix_rho"], "min_pix_rho": r0["min_pix_rho"],
            "maj_lpips_rho": r0["maj_lpips_rho"], "min_lpips_rho": r0["min_lpips_rho"],
            "acc_all_mean": aa_m, "acc_all_std": aa_s,
            "acc_maj_mean": amaj_m, "acc_maj_std": amaj_s,
            "acc_min_mean": amin_m, "acc_min_std": amin_s,
            "acc_min_la_mean": mla_m, "acc_min_la_std": mla_s,
            "acc_all_la_mean": ala_m, "acc_all_la_std": ala_s,
        })
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        writer.writeheader()
        writer.writerows(agg_rows)


def main():
    parser = argparse.ArgumentParser(description="M10 Step 3A: CIFAR-10 Full 3-Seed Suite")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--audit-cache", type=str, required=True, help="Path to cifar10_audit_cache.json from Step 2A")
    parser.add_argument("--out-dir", type=str, default="./results_step3a_cifar10")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--eps-list", type=float, nargs="+", default=[8.0, 16.0])
    parser.add_argument("--q-mults", type=float, nargs="+", default=[1.0, 0.75, 0.50, 0.30])
    parser.add_argument("--min-train-cap", type=int, default=700)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--microbatch", type=int, default=128)
    parser.add_argument("--augmult", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--overwrite-ablations", action="store_true")
    parser.add_argument("--skip-lpips", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    enable_fast_cuda()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Step 3A Device: {device} | microbatch={args.microbatch}")

    with open(args.audit_cache, "r", encoding="utf-8") as f:
        cache = json.load(f)
    splits_path = cache["splits_path"]
    if not os.path.exists(splits_path):
        cand = os.path.join(os.path.dirname(os.path.abspath(args.audit_cache)), os.path.basename(splits_path))
        if os.path.exists(cand):
            splits_path = cand
    splits = np.load(splits_path)
    minority_classes = cache["pixel"]["lowest_floor_classes"]
    ref_maj_c = str(cache["pixel"]["highest_floor_classes"][0])
    worst_min_c = str(minority_classes[0])

    train_ds = datasets.CIFAR10(root=args.data_dir, train=True, download=True)
    test_ds = datasets.CIFAR10(root=args.data_dir, train=False, download=True)

    if args.smoke:
        args.seeds = [0]
        args.eps_list = [8.0]
        args.q_mults = [1.0, 0.5]
        args.epochs = 2
        args.augmult = 2
        args.microbatch = 64

    # 1 & 2. Run Auditing Tax curve & Multi-step Attack audit (skip if already saved unless --overwrite-ablations)
    tax_csv = os.path.join(args.out_dir, "cifar10_step3a_auditing_tax_curve.csv")
    atk_csv = os.path.join(args.out_dir, "cifar10_step3a_multistep_attacks.csv")
    need_tax = (not args.skip_ablations) and (args.overwrite_ablations or not os.path.exists(tax_csv))
    need_atk = (not args.skip_ablations) and (args.overwrite_ablations or not os.path.exists(atk_csv))

    if need_tax or need_atk:
        pixel_feats = torch.from_numpy(train_ds.data.reshape(len(train_ds.data), -1)).float()
        lpips_feats, lpips_map = None, None
        if not args.skip_lpips and "lpips" in cache:
            audit_idx_list = []
            for c in range(10):
                audit_idx_list.extend([splits[f"c{c}_perp"], splits[f"c{c}_est"], splits[f"c{c}_targ"]])
            all_audit_idx = np.concatenate(audit_idx_list)
            extractor = ExactLPIPSFeatureExtractor(device=device)
            dim_lp, err_lp = extractor.verify_exactness()
            print(f"[VERIFIED] Psi_LPIPS dim={dim_lp}, max_err={err_lp:.2e} | extracting {len(np.unique(all_audit_idx))} audit imgs...")
            lpips_feats, lpips_map = extract_lpips_indexed(train_ds.data, all_audit_idx, extractor)

        n_est_grid = [200, 400, 800, 1200, 1700] if not args.smoke else [200, 300]
        # Deduplicated representative classes: worst pixel, highest pixel (often 1_automobile), plus 9_truck
        tax_classes = list(dict.fromkeys([int(worst_min_c), int(ref_maj_c), 1, 9]))[:3]
        gammas = (2.0, 5.0, 8.0) if not args.smoke else (2.0,)
        if need_tax:
            run_auditing_tax_ablation(
                pixel_feats, lpips_feats, lpips_map, splits, tax_classes, n_est_grid, gammas, device, args.out_dir
            )
        if need_atk:
            run_multistep_attack_audit(
                pixel_feats, lpips_feats, lpips_map, splits, cache, gammas, device, args.out_dir
            )
        del pixel_feats, lpips_feats, lpips_map
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 3. Prepare Req-6 disjoint D_train & exact public class ratio (4:1 imbalance)
    train_idx_list = []
    public_ratios = np.ones(10, dtype=np.float64)
    for c in range(10):
        c_idx = splits[f"c{c}_train"]
        if c in minority_classes:
            c_idx = c_idx[: min(args.min_train_cap, len(c_idx))]
            public_ratios[c] = 0.25  # declared public 4:1 imbalance ratio (zero DP cost)
        train_idx_list.append(c_idx)
    train_idx = np.concatenate(train_idx_list)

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

    pix_grid_min = deserialize_grid(cache["pixel"]["classes"][worst_min_c]["grid"])
    pix_tr_min = cache["pixel"]["classes"][worst_min_c]["tr_sigma"]
    pix_grid_maj = deserialize_grid(cache["pixel"]["classes"][ref_maj_c]["grid"])
    pix_tr_maj = cache["pixel"]["classes"][ref_maj_c]["tr_sigma"]

    has_lpips = "lpips" in cache and not args.skip_lpips
    if has_lpips:
        lp_grid_min = deserialize_grid(cache["lpips"]["classes"][worst_min_c]["grid"])
        lp_tr_min = cache["lpips"]["classes"][worst_min_c]["tr_sigma"]
        lp_grid_maj = deserialize_grid(cache["lpips"]["classes"][ref_maj_c]["grid"])
        lp_tr_maj = cache["lpips"]["classes"][ref_maj_c]["tr_sigma"]

    # Pruned schedule: plain @ q=1.0 + reweight @ all q_mults
    schedule = [("plain", 1.0)] + [("reweight", qm) for qm in args.q_mults]
    raw_csv = os.path.join(args.out_dir, "cifar10_step3a_3seed_raw.csv")
    agg_csv = os.path.join(args.out_dir, "cifar10_step3a_3seed_summary.csv")

    rows = [] if args.no_resume else load_existing_rows(raw_csv)
    done_keys = {_row_key(r) for r in rows}
    if done_keys:
        print(f"[RESUME] Loaded {len(done_keys)} completed runs from {raw_csv}")

    for target_eps in args.eps_list:
        sigma = calibrate_sigma_for_eps(q_base, T, target_eps, delta)
        gam_maj = gamma_bits(q_base, sigma, T)
        fl_pix_maj = eval_floor_from_grid(pix_grid_maj, pix_tr_maj, gam_maj)
        fl_lp_maj = eval_floor_from_grid(lp_grid_maj, lp_tr_maj, gam_maj) if has_lpips else None

        feas, q_star, rho0 = solve_q_for_relative_equalisation(
            pix_grid_min, pix_tr_min, fl_pix_maj["rho_lb"], q_base, sigma, T
        )
        print(f"\n[THEOREM 1(3) BISECTION @ eps={target_eps}] Exact Pixel rel-eq: "
              f"feasible={feas}, q*/q0={q_star/q_base:.3f} (rho0={rho0:.3f} vs Maj={fl_pix_maj['rho_lb']:.3f})")

        for mode, q_mult in schedule:
            q_min = q_base * q_mult
            eps_min = compute_eps_rdp(q_min, sigma, T, delta)
            gam_min = gamma_bits(q_min, sigma, T)
            fl_pix_min = eval_floor_from_grid(pix_grid_min, pix_tr_min, gam_min)
            fl_lp_min = eval_floor_from_grid(lp_grid_min, lp_tr_min, gam_min) if has_lpips else None

            for sd in args.seeds:
                key = (round(float(target_eps), 4), str(mode), round(float(q_mult), 4), int(sd))
                if key in done_keys:
                    print(f"  [SKIP DONE] eps={target_eps} | mode={mode:<8} | q_mult={q_mult:.2f} | seed={sd}")
                    continue

                print(f"\n  [RUN] eps={target_eps} | mode={mode:<8} | q_mult={q_mult:.2f} | seed={sd}", flush=True)
                res = train_one_cifar10_run(
                    X_tr, y_tr, is_min_tr, X_te, y_te_np, minority_classes, public_ratios,
                    q_maj=q_base, q_min=q_min, sigma=sigma, T=T, mode=mode,
                    lr=args.lr, augmult=args.augmult, microbatch_size=args.microbatch,
                    use_bf16=True, seed=2027 + sd,
                )
                rows.append({
                    "eps_overall": target_eps, "mode": mode, "q_mult": q_mult, "seed": sd,
                    "eps_min": round(eps_min, 3), "gamma_min": round(gam_min, 4),
                    "maj_pix_rho": round(fl_pix_maj["rho_lb"], 4), "min_pix_rho": round(fl_pix_min["rho_lb"], 4),
                    "maj_lpips_rho": round(fl_lp_maj["rho_lb"], 4) if has_lpips else "",
                    "min_lpips_rho": round(fl_lp_min["rho_lb"], 4) if has_lpips else "",
                    "acc_all": round(res["acc_all"] * 100, 2),
                    "acc_maj": round(res["acc_maj"] * 100, 2),
                    "acc_min": round(res["acc_min"] * 100, 2),
                    "acc_min_la": round(res["acc_min_la"] * 100, 2),
                    "acc_all_la": round(res["acc_all_la"] * 100, 2),
                    "train_sec": round(res["train_sec"], 1),
                })
                done_keys.add(key)
                with open(raw_csv, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(rows)
                write_aggregated_csv(rows, agg_csv)

    print(f"\n[DONE] Step 3A CIFAR-10 Full Suite saved -> {agg_csv}")


if __name__ == "__main__":
    main()
