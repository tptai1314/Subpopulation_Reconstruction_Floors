#!/usr/bin/env python3
"""
M10 Step 1: Standardized ACSIncome-CA 2024 Tabular Benchmark
------------------------------------------------------------
Upgrades over the Go/No-Go Probe:
  1. Drops sensitive group columns from feature matrix X before computing
     tr(Sigma), Hadamard rotation, and reconstruction error:
       - Race experiment: drops RAC1P (d=9, padded m=16)
       - Intersectional Race x Sex experiment: drops RAC1P & SEX (d=8, m=8)
  2. Uses the tight finite-sample entropy LCB:
       - Goldfeld plug-in + Scale-Invariant MC variance c_MC*(k, r_b)
       - Median-of-Means (B=35, p=1/4, exact binomial tail <= alpha1 / |G|)
  3. Test 2 automatically targets the worst-off subgroup (e.g., Asian_RAC6
     for Race; argmin floor subgroup for Race x Sex) across eps in {4, 8, 16}
     with 5 seeds (0..4).
  4. Supports local psam_p06.csv (with RELSHIPP -> RELP mapping for 2019-2024)
     OR automatic folktables download.
  5. Exports clean CSVs + JSON summary for direct LaTeX table/figure generation.
"""

import argparse
import csv
import json
import math
import os
import time
import numpy as np
from scipy.linalg import hadamard
from scipy.special import gammaln, logsumexp
from scipy.stats import binom


# =============================================================================
# 1. ACCOUNTANTS: PRV CMI LEAKAGE & EXACT POISSON-GAUSSIAN RDP
# =============================================================================

_GH_X, _GH_W = np.polynomial.hermite.hermgauss(128)
_STD_Z = np.sqrt(2.0) * _GH_X
_STD_W = _GH_W / np.sqrt(np.pi)


def prv_kl_bits(q: float, sigma: float) -> float:
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return (1.0 / (2.0 * sigma * sigma)) / np.log(2.0)
    inv_s = 1.0 / sigma
    half_inv_s2 = 0.5 / (sigma * sigma)
    log_1mq = np.log(1.0 - q)
    log_q = np.log(q)
    a0 = _STD_Z * inv_s - half_inv_s2
    a1 = _STD_Z * inv_s + half_inv_s2
    log_r0 = np.logaddexp(log_1mq, log_q + a0)
    log_r1 = np.logaddexp(log_1mq, log_q + a1)
    kl_nats = (1.0 - q) * np.sum(_STD_W * log_r0) + q * np.sum(_STD_W * log_r1)
    return float(max(0.0, kl_nats) / np.log(2.0))


def gamma_bits(q: float, sigma: float, T: int) -> float:
    return T * prv_kl_bits(q, sigma)


def rdp_step_poisson_gaussian(q: float, sigma: float, alpha: int) -> float:
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return alpha / (2.0 * sigma * sigma)
    j = np.arange(0, alpha + 1, dtype=np.float64)
    log_binom = gammaln(alpha + 1) - gammaln(j + 1) - gammaln(alpha - j + 1)
    log_terms = (
        log_binom
        + (alpha - j) * np.log(1.0 - q)
        + j * np.log(q)
        + (j * (j - 1.0)) / (2.0 * sigma * sigma)
    )
    return float(logsumexp(log_terms) / (alpha - 1.0))


def compute_eps_rdp(q: float, sigma: float, T: int, delta: float) -> float:
    if q <= 0.0:
        return 0.0
    alphas = list(range(2, 65)) + [80, 100, 128, 256]
    best_eps = float("inf")
    log_delta = np.log(delta)
    for a in alphas:
        rdp_total = T * rdp_step_poisson_gaussian(q, sigma, a)
        eps = rdp_total + np.log((a - 1.0) / a) - (log_delta + np.log(a)) / (a - 1.0)
        if eps < best_eps:
            best_eps = eps
    return float(max(0.0, best_eps))


def calibrate_sigma_for_eps(q: float, T: int, target_eps: float, delta: float) -> float:
    lo, hi = 0.1, 100.0
    while compute_eps_rdp(q, hi, T, delta) > target_eps:
        hi *= 2.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if compute_eps_rdp(q, mid, T, delta) > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


def solve_sigma_for_gamma(q: float, T: int, target_gamma: float) -> float:
    lo, hi = 0.05, 500.0
    while gamma_bits(q, hi, T) > target_gamma:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if gamma_bits(q, mid, T) > target_gamma:
            lo = mid
        else:
            hi = mid
    return hi


# =============================================================================
# 2. SCALE-INVARIANT MEDIAN-OF-MEANS ENTROPY LCB (Proposition 1)
# =============================================================================

def next_pow2(d: int) -> int:
    return 1 << (d - 1).bit_length()


def binary_entropy_bits(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))


def calibrate_rotation_and_scale(X_perp: np.ndarray, rng: np.random.Generator):
    n_p, d = X_perp.shape
    m = next_pow2(d)
    mu = X_perp.mean(axis=0)
    Xc = X_perp - mu
    if m > d:
        Xc = np.pad(Xc, ((0, 0), (0, m - d)), mode="constant")
    cov = (Xc.T @ Xc) / max(1, n_p - 1)
    tr_sigma = float(np.trace(cov))

    if n_p >= m:
        _, eigvecs = np.linalg.eigh(cov)
        V_T = eigvecs.T
    else:
        signs = rng.choice([-1.0, 1.0], size=m)
        V_T = np.diag(signs)

    H_m = hadamard(m).astype(np.float64)
    U = (H_m @ V_T) / np.sqrt(m)
    return {"mu": mu, "d": d, "m": m, "tr_sigma": tr_sigma, "U": U}


def project_and_pad(X: np.ndarray, calib: dict) -> np.ndarray:
    Xc = X - calib["mu"]
    m, d = calib["m"], calib["d"]
    if m > d:
        Xc = np.pad(Xc, ((0, 0), (0, m - d)), mode="constant")
    return Xc @ calib["U"].T


def select_mom_blocks(G_size: int, alpha1: float, p_fail: float = 0.25) -> int:
    """Smallest odd B such that Pr[Bin(B, p_fail) >= (B+1)//2] <= alpha1 / G_size."""
    target = alpha1 / G_size
    B = 3
    while True:
        tail = float(binom.sf((B + 1) // 2 - 1, B, p_fail))
        if tail <= target:
            return B
        B += 2


def precompute_entropy_grid_mom(
    X_est: np.ndarray,
    calib: dict,
    K_grid: list,
    nu2_grid: list,
    alpha: float = 0.05,
    rng: np.random.Generator = None,
    batch_size: int = 1024,
    target_tmc_per_dim: float = 0.10,
    max_total_per_rep: int = 2500,
):
    if rng is None:
        rng = np.random.default_rng(0)

    Z = project_and_pad(X_est, calib)
    n_est, m = Z.shape
    tr_sigma = calib["tr_sigma"]
    G_size = len(K_grid) * len(nu2_grid)
    alpha1 = alpha / 2.0
    alpha2 = alpha / 2.0

    B_mom = select_mom_blocks(G_size, alpha1, p_fail=0.25)
    cantelli_mult = np.sqrt(3.0)

    hb = binary_entropy_bits(1.0 / n_est)
    t_md = hb * np.sqrt(0.5 * n_est * np.log(G_size / alpha2))

    grid_stats = {}
    ln2 = np.log(2.0)

    for k in K_grid:
        assert m % k == 0, f"k={k} must divide padded dim m={m}"
        N_k = m // k

        Y_blocks = []
        y_sq_blocks = []
        m_hat_blocks = np.zeros(N_k, dtype=np.float64)
        for b in range(N_k):
            Y_b = np.sqrt(N_k) * Z[:, b * k : (b + 1) * k]
            y_sq = np.sum(Y_b * Y_b, axis=1)
            Y_blocks.append(Y_b)
            y_sq_blocks.append(y_sq)
            m_hat_blocks[b] = float(np.mean(y_sq))

        for nu2 in nu2_grid:
            s = float(np.sqrt(nu2 * tr_sigma / k))
            inv_2s2 = 1.0 / (2.0 * s * s)
            const_log_phi = -0.5 * k * np.log(2.0 * np.pi * s * s) - np.log(n_est)

            # Scale-invariant optimal variance constant c_MC*(k, r_b) (Proposition 1)
            r_blocks = m_hat_blocks / (s * s)
            c_mc_star_blocks = (
                9.0 * k
                + 16.0 * r_blocks
                + 33.0 * np.sqrt(k * r_blocks)
                + 4.0 * np.sqrt(6.0) * (k ** 0.25) * (r_blocks ** 0.75)
            )
            sum_c_mc = float(np.sum(c_mc_star_blocks))

            # Deterministic per-replicate i.i.d. MC budget M_rep (fixed given D_est, D_perp)
            target_t = target_tmc_per_dim * k
            M_req = int(math.ceil((cantelli_mult ** 2) * sum_c_mc / ((ln2 * N_k * target_t) ** 2)))
            M_rep = max(64, min(max(64, max_total_per_rep // N_k), M_req))

            h_rep_blocks = np.zeros((B_mom, N_k), dtype=np.float64)
            n_q = B_mom * M_rep

            for b in range(N_k):
                Y_b = Y_blocks[b]
                y_sq = y_sq_blocks[b]
                idx = rng.integers(0, n_est, size=n_q)
                Q_b = Y_b[idx] + rng.normal(0.0, s, size=(n_q, k))

                log_f_vals = np.empty(n_q, dtype=np.float64)
                for start in range(0, n_q, batch_size):
                    end = min(n_q, start + batch_size)
                    Qb = Q_b[start:end]
                    q_sq = np.sum(Qb * Qb, axis=1, keepdims=True)
                    A = -inv_2s2 * np.maximum(0.0, q_sq + y_sq[None, :] - 2.0 * (Qb @ Y_b.T))
                    mx = np.max(A, axis=1, keepdims=True)
                    log_f_vals[start:end] = const_log_phi + mx[:, 0] + np.log(np.sum(np.exp(A - mx), axis=1))

                h_rep_blocks[:, b] = -np.mean(log_f_vals.reshape(B_mom, M_rep), axis=1) / ln2

            rep_h_vals = np.mean(h_rep_blocks, axis=1)
            h_mom = float(np.median(rep_h_vals))
            sigma_rep2 = float(sum_c_mc / ((ln2 ** 2) * (N_k ** 2) * M_rep))
            t_mc = float(cantelli_mult * np.sqrt(sigma_rep2))
            h_lb = h_mom - t_mc - t_md

            grid_stats[(k, nu2)] = {
                "h_mc": h_mom,
                "t_mc": t_mc,
                "t_md": t_md,
                "h_lb": h_lb,
                "s": s,
                "B_mom": B_mom,
                "M_rep": M_rep,
            }

    return grid_stats


def eval_floor_from_grid(grid_stats: dict, tr_sigma: float, gamma: float):
    best_rho_lb = 0.0
    best_rho_pt = 0.0
    best_pair = None
    best_tax = 0.0

    for (k, nu2), st in grid_stats.items():
        coef = k / (2.0 * np.pi * np.e * tr_sigma)
        val_lb = coef * (2.0 ** (2.0 * (st["h_lb"] - gamma) / k)) - nu2
        val_pt = coef * (2.0 ** (2.0 * (st["h_mc"] - gamma) / k)) - nu2
        rho_lb = np.sqrt(max(0.0, val_lb))
        rho_pt = np.sqrt(max(0.0, val_pt))
        if rho_lb > best_rho_lb:
            best_rho_lb = rho_lb
            best_pair = (k, nu2)
            best_tax = st["t_mc"] + st["t_md"]
        if rho_pt > best_rho_pt:
            best_rho_pt = rho_pt

    rmse_prior = np.sqrt(tr_sigma)
    return {
        "rho_lb": float(best_rho_lb),
        "rho_pt": float(best_rho_pt),
        "abs_rmse_lb": float(best_rho_lb * rmse_prior),
        "abs_rmse_pt": float(best_rho_pt * rmse_prior),
        "rmse_prior": float(rmse_prior),
        "best_pair": best_pair,
        "margin_bits": float(best_tax),
    }


# =============================================================================
# 3. POSTERIOR-MEAN RECONSTRUCTION ATTACK (Section G.5)
# =============================================================================

def run_posterior_mean_attack(
    X_targets: np.ndarray,
    X_shadow: np.ndarray,
    q: float,
    T: int,
    sigma: float,
    C: float = 1.0,
    rng: np.random.Generator = None,
):
    if rng is None:
        rng = np.random.default_rng(42)

    mean_sh = X_shadow.mean(axis=0)
    Z_cand = X_shadow - mean_sh
    U_targ = X_targets - mean_sh

    cand_norms = np.linalg.norm(Z_cand, axis=1, keepdims=True)
    C_cand = Z_cand * np.minimum(1.0, C / np.maximum(cand_norms, 1e-12))
    c_sq = np.sum(C_cand * C_cand, axis=1)

    targ_norms = np.linalg.norm(U_targ, axis=1, keepdims=True)
    C_targ = U_targ * np.minimum(1.0, C / np.maximum(targ_norms, 1e-12))

    n_targ, d = U_targ.shape
    denom = 2.0 * (sigma * C) ** 2
    sq_errors = np.zeros(n_targ, dtype=np.float64)

    for idx in range(n_targ):
        part = np.ones((T, 1)) if q >= 1.0 else (rng.random((T, 1)) < q).astype(np.float64)
        Y = part * C_targ[idx : idx + 1, :] + rng.normal(0.0, sigma * C, size=(T, d))
        L = (2.0 * (Y @ C_cand.T) - c_sq[None, :]) / denom
        if q >= 1.0:
            log_lik = np.sum(L, axis=0)
        else:
            log_lik = np.sum(np.logaddexp(np.log(1.0 - q), np.log(q) + L), axis=0)
        w = np.exp(log_lik - logsumexp(log_lik))
        u_hat = w @ Z_cand
        sq_errors[idx] = float(np.sum((U_targ[idx] - u_hat) ** 2))

    abs_rmse = float(np.sqrt(np.mean(sq_errors)))
    tr_shadow = float(np.sum(np.var(Z_cand, axis=0, ddof=1)))
    return {
        "abs_rmse": abs_rmse,
        "rho_emp": float(abs_rmse / np.sqrt(tr_shadow)),
        "se_abs_rmse": float(np.std(np.sqrt(sq_errors)) / np.sqrt(n_targ)),
    }


# =============================================================================
# 4. ACSINCOME-CA LOADER (STRICTLY DROPPING SENSITIVE GROUP COLUMNS FROM X)
# =============================================================================

ACS_FEATURES = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P"]


def load_raw_acs_df(csv_path: str = None, year: str = "2018"):
    import pandas as pd

    if csv_path and os.path.exists(csv_path):
        print(f"[INFO] Loading local ACS PUMS CSV: {csv_path}")
        df = pd.read_csv(csv_path, low_memory=False)
        if "RELP" not in df.columns and "RELSHIPP" in df.columns:
            df = df.copy()
            df["RELP"] = df["RELSHIPP"]
        df = df[
            (df["AGEP"] > 16)
            & (df["PINCP"] > 100)
            & (df["WKHP"] > 0)
            & (df["PWGTP"] >= 1)
        ].copy()
        for col in ACS_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=ACS_FEATURES + ["PINCP"]).copy()
        y = (df["PINCP"].to_numpy(dtype=np.float64) > 50000.0).astype(np.float64)
        return df, y

    from folktables import ACSDataSource, ACSIncome
    print(f"[INFO] Downloading ACSIncome-CA ({year}, 1-Year) via folktables...")
    ds = ACSDataSource(survey_year=year, horizon="1-Year", survey="person")
    acs_data = ds.get_data(states=["CA"], download=True)
    if "RELP" not in acs_data.columns and "RELSHIPP" in acs_data.columns:
        acs_data["RELP"] = acs_data["RELSHIPP"]
    features, label, _ = ACSIncome.df_to_numpy(acs_data)
    df = pd.DataFrame(features, columns=ACS_FEATURES)
    return df, label.astype(np.float64)


def build_acs_partition(df, y, partition_type: str = "race", seed: int = 2027):
    rng = np.random.default_rng(seed)
    drop_cols = ["RAC1P"] if partition_type == "race" else ["RAC1P", "SEX"]
    feat_cols = [c for c in ACS_FEATURES if c not in drop_cols]

    X_raw = df[feat_cols].to_numpy(dtype=np.float64)
    rac = df["RAC1P"].to_numpy(dtype=int)
    sex = df["SEX"].to_numpy(dtype=int)

    perm = rng.permutation(len(X_raw))
    pub_idx, rem_idx = perm[:5000], perm[5000:]
    mu_pub = X_raw[pub_idx].mean(axis=0)
    sd_pub = np.maximum(X_raw[pub_idx].std(axis=0), 1e-6)

    X_rem = (X_raw[rem_idx] - mu_pub) / sd_pub
    y_rem = y[rem_idx]
    rac_rem = rac[rem_idx]
    sex_rem = sex[rem_idx]

    groups = {}
    counts = {}

    if partition_type == "race":
        specs = [("White_RAC1", rac_rem == 1), ("Asian_RAC6", rac_rem == 6), ("Black_RAC2", rac_rem == 2)]
        maj_name = "White_RAC1"
    else:
        specs = [
            ("White_M", (rac_rem == 1) & (sex_rem == 1)),
            ("White_F", (rac_rem == 1) & (sex_rem == 2)),
            ("Asian_M", (rac_rem == 6) & (sex_rem == 1)),
            ("Asian_F", (rac_rem == 6) & (sex_rem == 2)),
            ("Black_M", (rac_rem == 2) & (sex_rem == 1)),
            ("Black_F", (rac_rem == 2) & (sex_rem == 2)),
        ]
        maj_name = "White_M"

    for name, mask in specs:
        n_g = int(np.sum(mask))
        if n_g >= 1200:
            idx = rng.permutation(np.where(mask)[0])
            cap = min(n_g, 8000)
            groups[name] = (X_rem[idx[:cap]], y_rem[idx[:cap]])
            counts[name] = n_g

    total_c = sum(counts.values())
    natural_weights = {k: counts[k] / total_c for k in groups}
    d = len(feat_cols)
    return {
        "name": f"ACSIncome-CA [{partition_type}] (drop {drop_cols}, d={d}, m={next_pow2(d)})",
        "partition_type": partition_type,
        "dropped_cols": drop_cols,
        "groups": groups,
        "natural_weights": natural_weights,
        "maj_name": maj_name,
    }


# =============================================================================
# 5. TEST 1 & TEST 2 RUNNERS + CSV EXPORTERS
# =============================================================================

def train_dpsgd_logreg_group_subsampling(
    X_train, y_train, g_train, X_test, y_test, g_test,
    q_maj, q_min, sigma, T=300, C=1.0, lr=0.5, momentum=0.9, ema_decay=0.99,
    seeds=(0, 1, 2, 3, 4),
):
    n, d = X_train.shape
    X_tr_b = np.hstack([X_train, np.ones((n, 1))])
    X_te_b = np.hstack([X_test, np.ones((len(X_test), 1))])
    probs_sample = np.where(g_train == 0, q_maj, q_min)
    exp_batch = float(np.sum(probs_sample))

    acc_maj_list, acc_min_list, acc_all_list = [], [], []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        w = np.zeros(d + 1, dtype=np.float64)
        w_ema = np.zeros_like(w)
        v = np.zeros_like(w)
        for _ in range(T):
            mask = rng.random(n) < probs_sample
            if np.any(mask):
                Xb, yb = X_tr_b[mask], y_train[mask]
                logits = np.clip(Xb @ w, -30.0, 30.0)
                preds = 1.0 / (1.0 + np.exp(-logits))
                grads = (preds - yb)[:, None] * Xb
                norms = np.linalg.norm(grads, axis=1, keepdims=True)
                g_sum = np.sum(grads * np.minimum(1.0, C / np.maximum(norms, 1e-12)), axis=0)
            else:
                g_sum = np.zeros(d + 1, dtype=np.float64)
            noisy_grad = (g_sum + rng.normal(0.0, sigma * C, size=d + 1)) / max(1.0, exp_batch)
            v = momentum * v + noisy_grad
            w = w - lr * v
            w_ema = ema_decay * w_ema + (1.0 - ema_decay) * w

        preds_te = (X_te_b @ w_ema > 0.0).astype(np.float64)
        acc_all_list.append(float(np.mean(preds_te == y_test)))
        acc_maj_list.append(float(np.mean(preds_te[g_test == 0] == y_test[g_test == 0])))
        acc_min_list.append(float(np.mean(preds_te[g_test == 1] == y_test[g_test == 1])))

    return {
        "acc_all_mean": float(np.mean(acc_all_list)),
        "acc_maj_mean": float(np.mean(acc_maj_list)),
        "acc_maj_std": float(np.std(acc_maj_list)),
        "acc_min_mean": float(np.mean(acc_min_list)),
        "acc_min_std": float(np.std(acc_min_list)),
    }


def run_experiment_suite(
    dataset: dict,
    out_dir: str,
    gammas=(0.5, 2.0, 5.0),
    eps_list=(4.0, 8.0, 16.0),
    max_n_est: int = 1500,
    n_seeds: int = 5,
    seed: int = 2027,
):
    os.makedirs(out_dir, exist_ok=True)
    tag = dataset["partition_type"]
    rng = np.random.default_rng(seed)
    groups = dataset["groups"]
    weights = dataset["natural_weights"]

    print("\n" + "=" * 82)
    print(f"STEP 1 BENCHMARK | {dataset['name']}")
    print("=" * 82)

    min_group_n = min(len(v[0]) for v in groups.values())
    n_perp = min(600, min_group_n // 5)
    n_targ = 100
    n_te = min(400, min_group_n // 8)
    n_tr_min_reserve = min(600, max(200, min_group_n - n_perp - n_targ - n_te - max_n_est))
    n_est_matched = min(max_n_est, min_group_n - n_perp - n_targ - n_te - n_tr_min_reserve)
    n_est_small = min(300, n_est_matched // 3)

    # Strictly disjoint splits per group (full Req 1-11 & Req 6 compliance)
    pop_perp_parts, pop_est_parts = [], []
    group_splits = {}
    for gname, (Xg, yg) in groups.items():
        perm = rng.permutation(len(Xg))
        Xg_p, yg_p = Xg[perm], yg[perm]
        c0 = 0
        c1 = c0 + n_perp
        c2 = c1 + n_targ
        c3 = c2 + n_est_matched
        c4 = c3 + n_te
        group_splits[gname] = {
            "perp": Xg_p[c0:c1],
            "targ": Xg_p[c1:c2],
            "est_matched": Xg_p[c2:c3],
            "est_small": Xg_p[c2 : c2 + n_est_small],
            "test_X": Xg_p[c3:c4],
            "test_y": yg_p[c3:c4],
            "train_X": Xg_p[c4:],
            "train_y": yg_p[c4:],
        }
        k_p = max(20, int(round(weights[gname] * n_perp)))
        k_e = max(50, int(round(weights[gname] * n_est_matched)))
        pop_perp_parts.append(group_splits[gname]["perp"][: min(k_p, n_perp)])
        pop_est_parts.append(group_splits[gname]["est_matched"][: min(k_e, n_est_matched)])

    pop_perp = np.vstack(pop_perp_parts)
    pop_est = np.vstack(pop_est_parts)
    rng.shuffle(pop_perp)
    rng.shuffle(pop_est)
    pop_perp = pop_perp[:n_perp]
    pop_est = pop_est[:n_est_matched]

    m = next_pow2(pop_perp.shape[1])
    K_grid = [k for k in [1, 2, 4, 8, 16] if k <= m and m % k == 0]
    nu2_grid = [0.2, 0.4, 0.8, 1.6, 3.2, 6.4]

    pop_calib = calibrate_rotation_and_scale(pop_perp, rng)
    pop_grid = precompute_entropy_grid_mom(pop_est, pop_calib, K_grid, nu2_grid, rng=rng)

    g_calibs, g_grids_m, g_grids_s = {}, {}, {}
    for gname, sp in group_splits.items():
        g_calibs[gname] = calibrate_rotation_and_scale(sp["perp"], rng)
        g_grids_m[gname] = precompute_entropy_grid_mom(sp["est_matched"], g_calibs[gname], K_grid, nu2_grid, rng=rng)
        g_grids_s[gname] = precompute_entropy_grid_mom(sp["est_small"], g_calibs[gname], K_grid, nu2_grid, rng=rng)

    t1_rows = []
    worst_group_at_mid = None
    worst_abs_at_mid = float("inf")
    mid_gamma = gammas[len(gammas) // 2]

    for gamma in gammas:
        pop_fl = eval_floor_from_grid(pop_grid, pop_calib["tr_sigma"], gamma)
        t1_rows.append({
            "partition": tag, "gamma_bits": gamma, "group": "POPULATION",
            "rmse_prior": round(pop_fl["rmse_prior"], 4),
            "abs_lb": round(pop_fl["abs_rmse_lb"], 4),
            "abs_pt": round(pop_fl["abs_rmse_pt"], 4),
            "rho_lb": round(pop_fl["rho_lb"], 4),
            "rho_pt": round(pop_fl["rho_pt"], 4),
            "tax_sm_rho": "", "atk_abs": "", "atk_rho": "", "atk_se": "",
        })
        sigma_atk = solve_sigma_for_gamma(q=1.0, T=1, target_gamma=gamma)
        print(f"\n[Test 1] gamma={gamma:.2f} bits | POP Abs_LB={pop_fl['abs_rmse_lb']:.3f}, rho*_LB={pop_fl['rho_lb']:.3f}")
        for gname, sp in group_splits.items():
            fl_m = eval_floor_from_grid(g_grids_m[gname], g_calibs[gname]["tr_sigma"], gamma)
            fl_s = eval_floor_from_grid(g_grids_s[gname], g_calibs[gname]["tr_sigma"], gamma)
            tax_sm = fl_m["rho_lb"] - fl_s["rho_lb"]
            atk = run_posterior_mean_attack(sp["targ"], sp["est_matched"], q=1.0, T=1, sigma=sigma_atk, C=1.0, rng=rng)

            if gamma == mid_gamma and gname != dataset["maj_name"] and fl_m["abs_rmse_lb"] < worst_abs_at_mid:
                worst_abs_at_mid = fl_m["abs_rmse_lb"]
                worst_group_at_mid = gname

            t1_rows.append({
                "partition": tag, "gamma_bits": gamma, "group": gname,
                "rmse_prior": round(fl_m["rmse_prior"], 4),
                "abs_lb": round(fl_m["abs_rmse_lb"], 4),
                "abs_pt": round(fl_m["abs_rmse_pt"], 4),
                "rho_lb": round(fl_m["rho_lb"], 4),
                "rho_pt": round(fl_m["rho_pt"], 4),
                "tax_sm_rho": round(tax_sm, 4),
                "atk_abs": round(atk["abs_rmse"], 4),
                "atk_rho": round(atk["rho_emp"], 4),
                "atk_se": round(atk["se_abs_rmse"], 4),
            })
            print(
                f"  {gname:<12} | RMSE_pr={fl_m['rmse_prior']:.3f} | Abs_LB={fl_m['abs_rmse_lb']:.3f} | "
                f"rho*_LB={fl_m['rho_lb']:.3f} | Tax={tax_sm:+.3f} | Atk_Abs={atk['abs_rmse']:.3f}"
            )

    t1_csv = os.path.join(out_dir, f"acs_test1_{tag}.csv")
    with open(t1_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(t1_rows[0].keys()))
        writer.writeheader()
        writer.writerows(t1_rows)

    maj_name = dataset["maj_name"]
    min_name = "Asian_RAC6" if (tag == "race" and "Asian_RAC6" in groups) else worst_group_at_mid
    sp_maj = group_splits[maj_name]
    sp_min = group_splits[min_name]

    n_tr_min = min(600, len(sp_min["train_X"]))
    n_tr_maj = min(int(n_tr_min * 5.0), len(sp_maj["train_X"]))

    X_tr = np.vstack([sp_maj["train_X"][:n_tr_maj], sp_min["train_X"][:n_tr_min]])
    y_tr = np.concatenate([sp_maj["train_y"][:n_tr_maj], sp_min["train_y"][:n_tr_min]])
    g_tr = np.concatenate([np.zeros(n_tr_maj, dtype=int), np.ones(n_tr_min, dtype=int)])

    X_te = np.vstack([sp_maj["test_X"], sp_min["test_X"]])
    y_te = np.concatenate([sp_maj["test_y"], sp_min["test_y"]])
    g_te = np.concatenate([np.zeros(len(sp_maj["test_X"]), dtype=int), np.ones(len(sp_min["test_X"]), dtype=int)])

    delta = len(X_tr) ** (-1.1)
    q_base = 0.08
    T = 300
    seeds = tuple(range(n_seeds))

    t2_rows = []
    print(f"\n[Test 2] Pair: {maj_name} vs. {min_name} (worst-off) | eps in {eps_list}, seeds={n_seeds}")
    for target_eps in eps_list:
        sigma = calibrate_sigma_for_eps(q_base, T, target_eps, delta)
        gam_maj = gamma_bits(q_base, sigma, T)
        fl_maj = eval_floor_from_grid(g_grids_m[maj_name], g_calibs[maj_name]["tr_sigma"], gam_maj)
        fl_min_zero = eval_floor_from_grid(g_grids_m[min_name], g_calibs[min_name]["tr_sigma"], 0.0)
        prior_ceiling = fl_min_zero["abs_rmse_lb"] < fl_maj["abs_rmse_lb"]

        print(
            f"  eps={target_eps:4.1f} (sigma={sigma:.3f}) | Maj rho*={fl_maj['rho_lb']:.3f}, "
            f"Abs={fl_maj['abs_rmse_lb']:.3f} | Min ceiling Abs={fl_min_zero['abs_rmse_lb']:.3f} "
            f"(prior_ceiling={prior_ceiling})"
        )
        for mult in [1.0, 0.75, 0.50, 0.30, 0.15, 0.05]:
            q_min = q_base * mult
            eps_min = compute_eps_rdp(q_min, sigma, T, delta)
            gam_min = gamma_bits(q_min, sigma, T)
            fl_min = eval_floor_from_grid(g_grids_m[min_name], g_calibs[min_name]["tr_sigma"], gam_min)
            res = train_dpsgd_logreg_group_subsampling(
                X_tr, y_tr, g_tr, X_te, y_te, g_te,
                q_maj=q_base, q_min=q_min, sigma=sigma, T=T, seeds=seeds,
            )
            t2_rows.append({
                "partition": tag, "maj_group": maj_name, "min_group": min_name,
                "eps_overall": target_eps, "q_mult": mult, "eps_min": round(eps_min, 3),
                "gamma_min": round(gam_min, 4),
                "maj_rho_lb": round(fl_maj["rho_lb"], 4), "maj_abs_lb": round(fl_maj["abs_rmse_lb"], 4),
                "min_rho_lb": round(fl_min["rho_lb"], 4), "min_abs_lb": round(fl_min["abs_rmse_lb"], 4),
                "prior_ceiling": prior_ceiling,
                "acc_maj_mean": round(res["acc_maj_mean"], 4), "acc_maj_std": round(res["acc_maj_std"], 4),
                "acc_min_mean": round(res["acc_min_mean"], 4), "acc_min_std": round(res["acc_min_std"], 4),
            })

    t2_csv = os.path.join(out_dir, f"acs_test2_{tag}.csv")
    with open(t2_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(t2_rows[0].keys()))
        writer.writeheader()
        writer.writerows(t2_rows)

    print(f"[SAVED] {t1_csv} & {t2_csv}")
    return {"partition": tag, "maj_group": maj_name, "min_group": min_name, "test1_csv": t1_csv, "test2_csv": t2_csv}


def main():
    parser = argparse.ArgumentParser(description="M10 Step 1: Standardized ACSIncome-CA Benchmark")
    parser.add_argument("--csv", type=str, default=None, help="Path to local psam_p06.csv (optional)")
    parser.add_argument("--year", type=str, default="2018", help="ACS year if downloading via folktables")
    parser.add_argument("--out-dir", type=str, default="results_step1", help="Output directory for CSV/JSON")
    parser.add_argument("--max-n-est", type=int, default=1500, help="Matched n_est per group")
    parser.add_argument("--seeds", type=int, default=5, help="Number of DP-SGD seeds in Test 2")
    args = parser.parse_args()

    t0 = time.time()
    df, y = load_raw_acs_df(csv_path=args.csv, year=args.year)
    summaries = []
    for ptype in ["race", "race_sex"]:
        ds = build_acs_partition(df, y, partition_type=ptype)
        summaries.append(run_experiment_suite(
            ds, args.out_dir, gammas=(0.5, 2.0, 5.0), eps_list=(4.0, 8.0, 16.0),
            max_n_est=args.max_n_est, n_seeds=args.seeds
        ))

    summary_path = os.path.join(args.out_dir, "acs_step1_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print(f"\n[DONE] Saved summary -> {summary_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
