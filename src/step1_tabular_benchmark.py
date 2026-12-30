#!/usr/bin/env python3
"""
M10 Step 1 — Clean Tabular Benchmark Suite (CPU, Strict Req 1-11 Compliance)

Covers three tabular experiments with exact finite-sample certificates:
  1. synthetic      : Synthetic d=16 (Known Priors: Maj_Isotropic, MinA_TightScale, MinB_LowRank)
  2. acs_race       : ACSIncome-CA 2024, RAC1P REMOVED from X (d=9, padded m=16)
                      Groups: White_RAC1, Asian_RAC6, Black_RAC2
                      Test 2 pair: White_RAC1 vs. Asian_RAC6 (weakest group)
  3. acs_race_sex   : ACSIncome-CA 2024, BOTH RAC1P and SEX REMOVED from X (d=8, exact m=8, NO padding)
                      Groups: White_M, White_F, Asian_M, Asian_F, Black_M, Black_F
                      Test 2 pair: White_M vs. weakest group (argmin Abs_LB @ gamma=2.0)

Methodological guarantees (Rank A* rigor):
  - Strictly disjoint splits per group: D_perp (600), D_targ (100), D_est (1500; small_tax=300),
    D_train (3000 maj / 600 min), D_test (400 / 400) — full Req 1-11 & Req 6 compliance.
  - Sensitive group attribute(s) strictly removed from scored feature matrix X before
    trace estimation, Hadamard rotation, entropy LCB, attack evaluation, and DP-SGD training.
  - Pre-specified grid G = K x {0.2, 0.4, 0.8, 1.6, 3.2, 6.4}, alpha = 0.05 (alpha1=alpha2=0.025).
  - Rigorous finite-sample MC integration via Median-of-Means (exact Binomial tail) +
    scale-optimal Lemma E.4(ii) variance constant c_MC*(k, m_hat/s^2).
  - Test 2 sweeps eps in {4, 8, 16} across 5 seeds (0, 1, 2, 3, 4), exporting mean +/- SD
    and per-seed records to clean CSV/JSON artifacts under results/step1_tabular/.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone

import numpy as np

from m10_core import (
    calibrate_rotation_and_scale_cpu as calibrate_rotation_and_scale,
    calibrate_sigma_for_eps,
    compute_eps_rdp,
    eval_floor_from_grid,
    gamma_bits,
    next_pow2,
    precompute_entropy_grid_mom_cpu as precompute_entropy_grid,
    run_posterior_mean_attack_cpu as run_posterior_mean_attack,
    solve_sigma_for_gamma,
)


# =============================================================================
# 4. DATASETS WITH SENSITIVE ATTRIBUTES REMOVED & STRICT DISJOINT SPLITS
# =============================================================================

def make_synthetic_dataset(seed: int = 2027) -> dict:
    """
    Synthetic d=16 dataset with 3 groups (enough rows for strictly disjoint Req 6 splits):
      - Maj_Isotropic  : n=7000, var=1.0 per dim -> tr(Sigma)=16.0
      - MinA_TightScale: n=4000, var=0.25 per dim -> tr(Sigma)=4.0
      - MinB_LowRank   : n=4000, 4 dims var=1.5, 12 dims var=0.04 -> tr(Sigma)=6.48
    """
    rng = np.random.default_rng(seed)
    d = 16
    w_true = rng.normal(0.0, 1.0, size=d)
    w_true /= np.linalg.norm(w_true)

    def sample_group(n, mean_shift, stds, w_offset=0.0):
        X = mean_shift + rng.normal(0.0, stds, size=(n, d))
        logits = 2.2 * (X @ w_true) + w_offset + rng.normal(0.0, 0.5, size=n)
        y = (logits > 0.0).astype(np.float64)
        return X, y

    X0, y0 = sample_group(7000, np.zeros(d), np.ones(d), w_offset=0.0)
    X1, y1 = sample_group(4000, np.full(d, 0.4), np.full(d, 0.5), w_offset=-0.3)
    X2, y2 = sample_group(4000, np.full(d, -0.4), np.array([np.sqrt(1.5)] * 4 + [0.2] * 12), w_offset=0.3)

    return {
        "key": "synthetic",
        "name": "Synthetic (d=16, Known Priors)",
        "d_raw": 16,
        "m_padded": 16,
        "excluded_cols": [],
        "kept_cols": [f"x{i}" for i in range(16)],
        "groups": {
            "Maj_Isotropic": (X0, y0),
            "MinA_TightScale": (X1, y1),
            "MinB_LowRank": (X2, y2),
        },
        "natural_weights": {"Maj_Isotropic": 0.80, "MinA_TightScale": 0.10, "MinB_LowRank": 0.10},
        "test2_maj": "Maj_Isotropic",
        "test2_min": "MinB_LowRank",
    }


def _load_raw_acs_california():
    from folktables import ACSDataSource, ACSIncome

    data_source = ACSDataSource(survey_year="2018", horizon="1-Year", survey="person")
    acs_data = data_source.get_data(states=["CA"], download=False)
    survey_year = str(acs_data["SERIALNO"].iloc[0])[:4] if "SERIALNO" in acs_data.columns else "2018"
    if "RELP" not in acs_data.columns and "RELSHIPP" in acs_data.columns:
        acs_data = acs_data.copy()
        acs_data["RELP"] = acs_data["RELSHIPP"]
    features, label, _ = ACSIncome.df_to_numpy(acs_data)
    feature_names = list(ACSIncome.features)
    return features.astype(np.float64), label.astype(np.float64), feature_names, survey_year, len(acs_data)


def load_acs_partition(partition: str, seed: int = 2027) -> dict:
    """
    partition == 'acs_race':
      - Drops RAC1P from X -> d=9, padded m=16.
      - Groups: White_RAC1, Asian_RAC6, Black_RAC2.
      - Test 2 pair: White_RAC1 vs. Asian_RAC6.
    partition == 'acs_race_sex':
      - Drops BOTH RAC1P and SEX from X -> d=8, exact m=8 (no zero-padding!).
      - Groups: White_M, White_F, Asian_M, Asian_F, Black_M, Black_F.
      - Test 2 pair: White_M vs. weakest group (selected by Test 1 argmin Abs_LB @ gamma=2.0).
    """
    X_full, y_full, cols, survey_year, raw_rows = _load_raw_acs_california()
    race = X_full[:, cols.index("RAC1P")].astype(int)
    sex = X_full[:, cols.index("SEX")].astype(int)

    if partition == "acs_race":
        drop_cols = ["RAC1P"]
    elif partition == "acs_race_sex":
        drop_cols = ["RAC1P", "SEX"]
    else:
        raise ValueError(f"Unknown partition: {partition}")

    keep_idx = [i for i, c in enumerate(cols) if c not in drop_cols]
    kept_cols = [cols[i] for i in keep_idx]
    X_clean = X_full[:, keep_idx]

    # Global public standardization on a strictly disjoint 5,000-row slice (Req 1)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_clean))
    pub_idx, rem_idx = perm[:5000], perm[5000:]
    mu_pub = X_clean[pub_idx].mean(axis=0)
    sd_pub = np.maximum(X_clean[pub_idx].std(axis=0), 1e-6)

    X_rem = (X_clean[rem_idx] - mu_pub) / sd_pub
    y_rem = y_full[rem_idx]
    race_rem = race[rem_idx]
    sex_rem = sex[rem_idx]

    groups = {}
    raw_counts = {}
    if partition == "acs_race":
        defs = [
            ("White_RAC1", race_rem == 1),
            ("Asian_RAC6", race_rem == 6),
            ("Black_RAC2", race_rem == 2),
        ]
    else:
        defs = [
            ("White_M", (race_rem == 1) & (sex_rem == 1)),
            ("White_F", (race_rem == 1) & (sex_rem == 2)),
            ("Asian_M", (race_rem == 6) & (sex_rem == 1)),
            ("Asian_F", (race_rem == 6) & (sex_rem == 2)),
            ("Black_M", (race_rem == 2) & (sex_rem == 1)),
            ("Black_F", (race_rem == 2) & (sex_rem == 2)),
        ]

    for gname, mask in defs:
        idx = rng.permutation(np.where(mask)[0])
        raw_counts[gname] = int(len(idx))
        # Cap at 8000 per group (more than enough for 600+100+1500+3000+400=5600 disjoint rows)
        cap = min(len(idx), 8000)
        groups[gname] = (X_rem[idx[:cap]], y_rem[idx[:cap]])

    # Natural empirical weights across the included groups (from remaining slice)
    tot_in_groups = float(sum(raw_counts.values()))
    natural_weights = {g: raw_counts[g] / tot_in_groups for g in groups}

    d_raw = X_clean.shape[1]
    m_pad = next_pow2(d_raw)
    return {
        "key": partition,
        "name": f"ACSIncome-CA {survey_year} {partition} (d={d_raw}, m={m_pad}, drop={drop_cols})",
        "survey_year": survey_year,
        "raw_csv_rows": raw_rows,
        "filtered_rows": int(len(X_clean)),
        "d_raw": d_raw,
        "m_padded": m_pad,
        "excluded_cols": drop_cols,
        "kept_cols": kept_cols,
        "raw_group_counts": raw_counts,
        "groups": groups,
        "natural_weights": natural_weights,
        "test2_maj": "White_RAC1" if partition == "acs_race" else "White_M",
        "test2_min": "Asian_RAC6" if partition == "acs_race" else None,  # auto-select weakest
    }


def make_strict_disjoint_splits(dataset: dict, seed: int = 2027) -> dict:
    """
    Strictly disjoint partition of every group's data (Req 1-11 & Req 6 compliance):
      [0 : n_perp]                                -> D_perp (600)
      [n_perp : n_perp + n_targ]                  -> D_targ (100)
      [n_perp + n_targ : + n_est_matched]         -> D_est_matched (1500); [:300] = D_est_small
      [remaining]                                 -> D_train_pool & D_test (400)
    """
    rng = np.random.default_rng(seed + 100)
    n_perp = 600
    n_targ = 100
    n_est_matched = 1500
    n_est_small = 300
    n_test = 400
    n_train_min_cap = 600
    n_train_maj_cap = 3000

    splits = {}
    for gname, (Xg, yg) in dataset["groups"].items():
        n_g = len(Xg)
        assert n_g >= n_perp + n_targ + n_est_matched + n_test + n_train_min_cap, (
            f"Group {gname} has only {n_g} rows; need at least {n_perp + n_targ + n_est_matched + n_test + n_train_min_cap}"
        )
        perm = rng.permutation(n_g)
        Xg, yg = Xg[perm], yg[perm]

        c0 = 0
        c1 = c0 + n_perp
        c2 = c1 + n_targ
        c3 = c2 + n_est_matched
        c4 = c3 + n_test
        n_tr_avail = n_g - c4

        splits[gname] = {
            "perp": Xg[c0:c1],
            "targ": Xg[c1:c2],
            "est_matched": Xg[c2:c3],
            "est_small": Xg[c2 : c2 + n_est_small],
            "test_X": Xg[c3:c4],
            "test_y": yg[c3:c4],
            "train_X": Xg[c4 : c4 + min(n_tr_avail, n_train_maj_cap)],
            "train_y": yg[c4 : c4 + min(n_tr_avail, n_train_maj_cap)],
        }

    # Build Population D_perp and D_est strictly from each group's D_perp and D_est slices
    # (so Population audit data is ALSO strictly disjoint from D_train, D_test, D_targ!)
    weights = dataset["natural_weights"]
    pop_perp_parts, pop_est_parts = [], []
    for gname, sp in splits.items():
        k_p = max(20, int(round(weights[gname] * n_perp)))
        k_e = max(50, int(round(weights[gname] * n_est_matched)))
        pop_perp_parts.append(sp["perp"][: min(k_p, len(sp["perp"]))])
        pop_est_parts.append(sp["est_matched"][: min(k_e, len(sp["est_matched"]))])

    X_pop_perp = np.vstack(pop_perp_parts)
    X_pop_est = np.vstack(pop_est_parts)
    rng.shuffle(X_pop_perp)
    rng.shuffle(X_pop_est)
    # Trim/cap to exact n_perp / n_est_matched so population has matched sample size
    X_pop_perp = X_pop_perp[:n_perp]
    X_pop_est = X_pop_est[:n_est_matched]

    return {
        "groups": splits,
        "pop_perp": X_pop_perp,
        "pop_est": X_pop_est,
        "sizes": {
            "n_perp": len(X_pop_perp),
            "n_targ": n_targ,
            "n_est_matched": len(X_pop_est),
            "n_est_small": n_est_small,
            "n_test": n_test,
            "n_train_maj": n_train_maj_cap,
            "n_train_min": n_train_min_cap,
        },
    }


# =============================================================================
# 5. TEST 1: SUBPOPULATION FLOOR DISPARITY + AUDITING TAX + ATTACK AUDIT
# =============================================================================

def run_test1(dataset: dict, splits: dict, gammas=(0.5, 2.0, 5.0), seed: int = 2027):
    print("\n" + "=" * 86)
    print(f"TEST 1 — SUBPOPULATION FLOOR vs. POPULATION FLOOR | {dataset['name']}")
    print("=" * 86)

    rng = np.random.default_rng(seed + 200)
    m = dataset["m_padded"]
    K_grid = [k for k in [1, 2, 4, 8, 16] if k <= m and m % k == 0]
    nu2_grid = [0.2, 0.4, 0.8, 1.6, 3.2, 6.4]

    pop_calib = calibrate_rotation_and_scale(splits["pop_perp"], rng)
    pop_grid = precompute_entropy_grid(splits["pop_est"], pop_calib, K_grid, nu2_grid, rng=rng)

    g_calibs = {}
    g_grids_matched = {}
    g_grids_small = {}
    for gname, sp in splits["groups"].items():
        g_calibs[gname] = calibrate_rotation_and_scale(sp["perp"], rng)
        g_grids_matched[gname] = precompute_entropy_grid(
            sp["est_matched"], g_calibs[gname], K_grid, nu2_grid, rng=rng
        )
        g_grids_small[gname] = precompute_entropy_grid(
            sp["est_small"], g_calibs[gname], K_grid, nu2_grid, rng=rng
        )

    B_mom = next(iter(pop_grid.values()))["B_mom"]
    print(
        f"Disjoint splits: n_perp={splits['sizes']['n_perp']}, "
        f"n_est(matched)={splits['sizes']['n_est_matched']}, "
        f"n_est(small)={splits['sizes']['n_est_small']}, "
        f"n_targ={splits['sizes']['n_targ']}, d={dataset['d_raw']}, m={m}, "
        f"K={K_grid}, |G|={len(K_grid)*len(nu2_grid)}, B_mom={B_mom}"
    )

    rows_csv = []
    records = []

    for gamma in gammas:
        print(f"\n--- Leakage budget gamma = {gamma:.2f} bits ---")
        header = (
            f"{'Group':<16} | {'RMSE_pr':>7} | {'Abs_LB':>7} | {'Abs_Pt':>7} | "
            f"{'rho*_LB':>7} | {'rho*_Pt':>7} | {'Tax(sm)':>7} | {'Atk_Abs':>7} | {'Atk_rho':>7}"
        )
        print(header)
        print("-" * len(header))

        pop_fl = eval_floor_from_grid(pop_grid, pop_calib["tr_sigma"], gamma)
        print(
            f"{'POPULATION':<16} | {pop_fl['rmse_prior']:7.3f} | {pop_fl['abs_rmse_lb']:7.3f} | "
            f"{pop_fl['abs_rmse_pt']:7.3f} | {pop_fl['rho_lb']:7.3f} | {pop_fl['rho_pt']:7.3f} | "
            f"{'---':>7} | {'---':>7} | {'---':>7}"
        )
        rows_csv.append({
            "dataset": dataset["key"],
            "d_raw": dataset["d_raw"],
            "m_padded": m,
            "gamma_bits": gamma,
            "group": "POPULATION",
            "n_est_matched": splits["sizes"]["n_est_matched"],
            "n_est_small": splits["sizes"]["n_est_small"],
            "rmse_prior": pop_fl["rmse_prior"],
            "abs_lb": pop_fl["abs_rmse_lb"],
            "abs_pt": pop_fl["abs_rmse_pt"],
            "rho_lb": pop_fl["rho_lb"],
            "rho_pt": pop_fl["rho_pt"],
            "rho_lb_small": "",
            "abs_lb_small": "",
            "tax_rho_drop": "",
            "tax_abs_drop": "",
            "best_k": pop_fl["best_k"],
            "best_nu2": pop_fl["best_nu2"],
            "t_mc": pop_fl["t_mc"],
            "t_md": pop_fl["t_md"],
            "atk_abs": "",
            "atk_rho": "",
            "atk_se_abs": "",
            "breaches_pop_floor": "",
            "breaches_group_floor": "",
        })

        sigma_atk = solve_sigma_for_gamma(q=1.0, T=1, target_gamma=gamma)
        rec = {"gamma": gamma, "pop": pop_fl, "groups": {}}

        for gname, sp in splits["groups"].items():
            fl_m = eval_floor_from_grid(g_grids_matched[gname], g_calibs[gname]["tr_sigma"], gamma)
            fl_s = eval_floor_from_grid(g_grids_small[gname], g_calibs[gname]["tr_sigma"], gamma)
            tax_rho = fl_m["rho_lb"] - fl_s["rho_lb"]
            tax_abs = fl_m["abs_rmse_lb"] - fl_s["abs_rmse_lb"]

            atk = run_posterior_mean_attack(
                sp["targ"], sp["est_matched"], q=1.0, T=1, sigma=sigma_atk, C=1.0, rng=rng
            )
            breaches_pop = bool(atk["abs_rmse"] < pop_fl["abs_rmse_lb"])
            breaches_grp = bool(atk["abs_rmse"] + 2.0 * atk["se_abs_rmse"] < fl_m["abs_rmse_lb"])
            rec["groups"][gname] = {"floor": fl_m, "floor_small": fl_s, "attack": atk}

            print(
                f"{gname:<16} | {fl_m['rmse_prior']:7.3f} | {fl_m['abs_rmse_lb']:7.3f} | "
                f"{fl_m['abs_rmse_pt']:7.3f} | {fl_m['rho_lb']:7.3f} | {fl_m['rho_pt']:7.3f} | "
                f"{tax_rho:+7.3f} | {atk['abs_rmse']:7.3f} | {atk['rho_emp']:7.3f}"
            )
            rows_csv.append({
                "dataset": dataset["key"],
                "d_raw": dataset["d_raw"],
                "m_padded": m,
                "gamma_bits": gamma,
                "group": gname,
                "n_est_matched": splits["sizes"]["n_est_matched"],
                "n_est_small": splits["sizes"]["n_est_small"],
                "rmse_prior": fl_m["rmse_prior"],
                "abs_lb": fl_m["abs_rmse_lb"],
                "abs_pt": fl_m["abs_rmse_pt"],
                "rho_lb": fl_m["rho_lb"],
                "rho_pt": fl_m["rho_pt"],
                "rho_lb_small": fl_s["rho_lb"],
                "abs_lb_small": fl_s["abs_rmse_lb"],
                "tax_rho_drop": tax_rho,
                "tax_abs_drop": tax_abs,
                "best_k": fl_m["best_k"],
                "best_nu2": fl_m["best_nu2"],
                "t_mc": fl_m["t_mc"],
                "t_md": fl_m["t_md"],
                "atk_abs": atk["abs_rmse"],
                "atk_rho": atk["rho_emp"],
                "atk_se_abs": atk["se_abs_rmse"],
                "breaches_pop_floor": breaches_pop,
                "breaches_group_floor": breaches_grp,
            })

        records.append(rec)

    return {
        "records": records,
        "rows_csv": rows_csv,
        "calibs": g_calibs,
        "grids_matched": g_grids_matched,
        "K_grid": K_grid,
        "nu2_grid": nu2_grid,
        "B_mom": B_mom,
    }


# =============================================================================
# 6. TEST 2: GROUP-AWARE SUBSAMPLING EQUALISATION ACROSS eps in {4, 8, 16} (5 SEEDS)
# =============================================================================

def train_dpsgd_logreg_group_subsampling(
    X_train: np.ndarray,
    y_train: np.ndarray,
    g_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    g_test: np.ndarray,
    q_maj: float,
    q_min: float,
    sigma: float,
    T: int = 300,
    C: float = 1.0,
    lr: float = 0.5,
    momentum: float = 0.9,
    ema_decay: float = 0.99,
    seeds=(0, 1, 2, 3, 4),
):
    n, d = X_train.shape
    X_tr_b = np.hstack([X_train, np.ones((n, 1))])
    X_te_b = np.hstack([X_test, np.ones((len(X_test), 1))])
    probs_sample = np.where(g_train == 0, q_maj, q_min)
    exp_batch = float(np.sum(probs_sample))

    per_seed = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        w = np.zeros(d + 1, dtype=np.float64)
        w_ema = np.zeros_like(w)
        v = np.zeros_like(w)

        for _ in range(T):
            mask = rng.random(n) < probs_sample
            if np.any(mask):
                Xb = X_tr_b[mask]
                yb = y_train[mask]
                logits = np.clip(Xb @ w, -30.0, 30.0)
                preds = 1.0 / (1.0 + np.exp(-logits))
                grads = (preds - yb)[:, None] * Xb
                norms = np.linalg.norm(grads, axis=1, keepdims=True)
                clipped = grads * np.minimum(1.0, C / np.maximum(norms, 1e-12))
                g_sum = np.sum(clipped, axis=0)
            else:
                g_sum = np.zeros(d + 1, dtype=np.float64)

            noisy_grad = (g_sum + rng.normal(0.0, sigma * C, size=d + 1)) / max(1.0, exp_batch)
            v = momentum * v + noisy_grad
            w = w - lr * v
            w_ema = ema_decay * w_ema + (1.0 - ema_decay) * w

        preds_te = (X_te_b @ w_ema > 0.0).astype(np.float64)
        acc_all = float(np.mean(preds_te == y_test))
        acc_maj = float(np.mean(preds_te[g_test == 0] == y_test[g_test == 0]))
        acc_min = float(np.mean(preds_te[g_test == 1] == y_test[g_test == 1]))
        per_seed.append({
            "seed": sd,
            "acc_all": acc_all,
            "acc_maj": acc_maj,
            "acc_min": acc_min,
            "gap_acc": acc_maj - acc_min,
        })

    def _mean_std(key):
        vals = np.array([r[key] for r in per_seed], dtype=np.float64)
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    acc_all_m, acc_all_s = _mean_std("acc_all")
    acc_maj_m, acc_maj_s = _mean_std("acc_maj")
    acc_min_m, acc_min_s = _mean_std("acc_min")
    gap_m, gap_s = _mean_std("gap_acc")
    return {
        "acc_all_mean": acc_all_m,
        "acc_all_std": acc_all_s,
        "acc_maj_mean": acc_maj_m,
        "acc_maj_std": acc_maj_s,
        "acc_min_mean": acc_min_m,
        "acc_min_std": acc_min_s,
        "gap_acc_mean": gap_m,
        "gap_acc_std": gap_s,
        "per_seed": per_seed,
    }


def run_test2_sweep(
    dataset: dict,
    splits: dict,
    t1_out: dict,
    eps_list=(4.0, 8.0, 16.0),
    T: int = 300,
    q_base: float = 0.08,
    mults=(1.0, 0.75, 0.50, 0.30, 0.15, 0.05),
    seeds=(0, 1, 2, 3, 4),
):
    maj_name = dataset["test2_maj"]
    min_name = dataset["test2_min"]

    # Auto-select weakest group (excluding maj_name) from Test 1 @ gamma=2.0 if not fixed
    mid_rec = [r for r in t1_out["records"] if abs(r["gamma"] - 2.0) < 1e-9][0]
    if min_name is None:
        candidates = [(g, d["floor"]["abs_rmse_lb"]) for g, d in mid_rec["groups"].items() if g != maj_name]
        min_name = min(candidates, key=lambda kv: kv[1])[0]

    sp_maj = splits["groups"][maj_name]
    sp_min = splits["groups"][min_name]
    n_tr_min = splits["sizes"]["n_train_min"]
    n_tr_maj = min(splits["sizes"]["n_train_maj"], len(sp_maj["train_X"]))

    X_tr = np.vstack([sp_maj["train_X"][:n_tr_maj], sp_min["train_X"][:n_tr_min]])
    y_tr = np.concatenate([sp_maj["train_y"][:n_tr_maj], sp_min["train_y"][:n_tr_min]])
    g_tr = np.concatenate([np.zeros(n_tr_maj, dtype=int), np.ones(n_tr_min, dtype=int)])

    X_te = np.vstack([sp_maj["test_X"], sp_min["test_X"]])
    y_te = np.concatenate([sp_maj["test_y"], sp_min["test_y"]])
    g_te = np.concatenate([np.zeros(len(sp_maj["test_X"]), dtype=int), np.ones(len(sp_min["test_X"]), dtype=int)])

    n_total = len(X_tr)
    delta = n_total ** (-1.1)

    maj_calib = t1_out["calibs"][maj_name]
    min_calib = t1_out["calibs"][min_name]
    maj_grid = t1_out["grids_matched"][maj_name]
    min_grid = t1_out["grids_matched"][min_name]

    fl_min_zero = eval_floor_from_grid(min_grid, min_calib["tr_sigma"], 0.0)

    print("\n" + "=" * 86)
    print(f"TEST 2 — EQUALISATION SWEEP eps in {list(eps_list)} (5 seeds) | {dataset['name']}")
    print(f"Pair: {maj_name} (n_tr={n_tr_maj}) vs. {min_name} (n_tr={n_tr_min}) | n_te={len(sp_maj['test_X'])}+{len(sp_min['test_X'])} (STRICT DISJOINT)")
    print(f"Minority PRIOR CEILING @ gamma=0: rho*_LB={fl_min_zero['rho_lb']:.3f}, Abs_RMSE_LB={fl_min_zero['abs_rmse_lb']:.3f}")
    print("=" * 86)

    rows_summary = []
    rows_seeds = []
    eps_summaries = {}

    for target_eps in eps_list:
        sigma = calibrate_sigma_for_eps(q_base, T, target_eps, delta)
        gam_maj = gamma_bits(q_base, sigma, T)
        fl_maj = eval_floor_from_grid(maj_grid, maj_calib["tr_sigma"], gam_maj)
        prior_ceiling_blocked = bool(fl_min_zero["abs_rmse_lb"] < fl_maj["abs_rmse_lb"])

        print(
            f"\n--- Target eps = {target_eps:.1f} | sigma={sigma:.3f}, delta={delta:.2e} | "
            f"Maj({maj_name}): gam={gam_maj:.3f}, rho*_LB={fl_maj['rho_lb']:.3f}, Abs_LB={fl_maj['abs_rmse_lb']:.3f} | "
            f"PriorCeilingBlocked={prior_ceiling_blocked} ---"
        )
        header = (
            f"{'q_min/q0':>8} | {'eps_min':>7} | {'gam_min':>7} | {'rho*_min':>8} | {'Abs_min':>7} | "
            f"{'Acc_Maj (mean±sd)':>17} | {'Acc_Min (mean±sd)':>17} | {'Gap_Acc':>8}"
        )
        print(header)
        print("-" * len(header))

        pareto_eps = []
        for mult in mults:
            q_min = q_base * mult
            eps_min = compute_eps_rdp(q_min, sigma, T, delta)
            gam_min = gamma_bits(q_min, sigma, T)
            fl_min = eval_floor_from_grid(min_grid, min_calib["tr_sigma"], gam_min)

            res = train_dpsgd_logreg_group_subsampling(
                X_tr, y_tr, g_tr, X_te, y_te, g_te,
                q_maj=q_base, q_min=q_min, sigma=sigma, T=T, seeds=seeds
            )

            print(
                f"{mult:8.2f} | {eps_min:7.2f} | {gam_min:7.3f} | {fl_min['rho_lb']:8.3f} | {fl_min['abs_rmse_lb']:7.3f} | "
                f"{res['acc_maj_mean']*100:6.2f}% ± {res['acc_maj_std']*100:4.2f}%   | "
                f"{res['acc_min_mean']*100:6.2f}% ± {res['acc_min_std']*100:4.2f}%   | "
                f"{res['gap_acc_mean']*100:+6.2f}%"
            )

            row = {
                "dataset": dataset["key"],
                "maj_group": maj_name,
                "min_group": min_name,
                "target_eps": target_eps,
                "T": T,
                "q_base": q_base,
                "sigma": sigma,
                "delta": delta,
                "mult": mult,
                "q_min": q_min,
                "eps_min": eps_min,
                "gam_maj": gam_maj,
                "gam_min": gam_min,
                "maj_rho_lb": fl_maj["rho_lb"],
                "maj_abs_lb": fl_maj["abs_rmse_lb"],
                "min_prior_ceil_rho_lb": fl_min_zero["rho_lb"],
                "min_prior_ceil_abs_lb": fl_min_zero["abs_rmse_lb"],
                "prior_ceiling_blocked": prior_ceiling_blocked,
                "min_rho_lb": fl_min["rho_lb"],
                "min_abs_lb": fl_min["abs_rmse_lb"],
                "min_rho_pt": fl_min["rho_pt"],
                "min_abs_pt": fl_min["abs_rmse_pt"],
                "rel_equalised": bool(fl_min["rho_lb"] >= fl_maj["rho_lb"]),
                "acc_all_mean": res["acc_all_mean"],
                "acc_all_std": res["acc_all_std"],
                "acc_maj_mean": res["acc_maj_mean"],
                "acc_maj_std": res["acc_maj_std"],
                "acc_min_mean": res["acc_min_mean"],
                "acc_min_std": res["acc_min_std"],
                "gap_acc_mean": res["gap_acc_mean"],
                "gap_acc_std": res["gap_acc_std"],
                "n_seeds": len(seeds),
            }
            rows_summary.append(row)
            pareto_eps.append(row)

            for srow in res["per_seed"]:
                rows_seeds.append({
                    "dataset": dataset["key"],
                    "maj_group": maj_name,
                    "min_group": min_name,
                    "target_eps": target_eps,
                    "mult": mult,
                    "q_min": q_min,
                    "seed": srow["seed"],
                    "acc_all": srow["acc_all"],
                    "acc_maj": srow["acc_maj"],
                    "acc_min": srow["acc_min"],
                    "gap_acc": srow["gap_acc"],
                })

        eps_summaries[str(target_eps)] = {
            "sigma": sigma,
            "gam_maj": gam_maj,
            "maj_rho_lb": fl_maj["rho_lb"],
            "maj_abs_lb": fl_maj["abs_rmse_lb"],
            "prior_ceiling_blocked": prior_ceiling_blocked,
            "delta_rho_at_0.5": pareto_eps[2]["min_rho_lb"] - pareto_eps[0]["min_rho_lb"],
            "acc_min_drop_pp_at_0.5": (pareto_eps[0]["acc_min_mean"] - pareto_eps[2]["acc_min_mean"]) * 100.0,
        }

    return {
        "maj_group": maj_name,
        "min_group": min_name,
        "min_prior_ceiling": fl_min_zero,
        "eps_summaries": eps_summaries,
        "rows_summary": rows_summary,
        "rows_seeds": rows_seeds,
    }


# =============================================================================
# 7. IO HELPERS & MAIN
# =============================================================================

def write_csv(path: str, rows: list):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def sha256_file(path: str) -> str:
    if not os.path.isfile(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_single_dataset(ds_key: str, out_dir: str, seed: int = 2027):
    t0 = time.time()
    if ds_key == "synthetic":
        ds = make_synthetic_dataset(seed=seed)
    elif ds_key in ("acs_race", "acs_race_sex"):
        ds = load_acs_partition(ds_key, seed=seed)
    else:
        raise ValueError(f"Unknown dataset key: {ds_key}")

    splits = make_strict_disjoint_splits(ds, seed=seed)
    t1 = run_test1(ds, splits, gammas=(0.5, 2.0, 5.0), seed=seed)
    t2 = run_test2_sweep(ds, splits, t1, eps_list=(4.0, 8.0, 16.0), T=300, q_base=0.08, seeds=(0, 1, 2, 3, 4))

    write_csv(os.path.join(out_dir, f"test1_{ds_key}.csv"), t1["rows_csv"])
    write_csv(os.path.join(out_dir, f"test2_{ds_key}.csv"), t2["rows_summary"])
    write_csv(os.path.join(out_dir, f"test2_seeds_{ds_key}.csv"), t2["rows_seeds"])

    # Compute summary metrics for JSON
    mid = [r for r in t1["records"] if abs(r["gamma"] - 2.0) < 1e-9][0]
    hi = [r for r in t1["records"] if abs(r["gamma"] - 5.0) < 1e-9][0]
    pop_abs_2 = mid["pop"]["abs_rmse_lb"]
    worst_g_2, worst_v_2 = min(mid["groups"].items(), key=lambda kv: kv[1]["floor"]["abs_rmse_lb"])
    disp_2 = (pop_abs_2 - worst_v_2["floor"]["abs_rmse_lb"]) / max(pop_abs_2, 1e-9)

    pop_abs_5 = hi["pop"]["abs_rmse_lb"]
    worst_g_5, worst_v_5 = min(hi["groups"].items(), key=lambda kv: kv[1]["floor"]["abs_rmse_lb"])
    disp_5 = (pop_abs_5 - worst_v_5["floor"]["abs_rmse_lb"]) / max(pop_abs_5, 1e-9)

    violations = 0
    pop_breaches = []
    for rec in t1["records"]:
        for gname, gdata in rec["groups"].items():
            if gdata["attack"]["abs_rmse"] + 2.0 * gdata["attack"]["se_abs_rmse"] < gdata["floor"]["abs_rmse_lb"]:
                violations += 1
            if gdata["attack"]["abs_rmse"] < rec["pop"]["abs_rmse_lb"]:
                pop_breaches.append({
                    "gamma": rec["gamma"],
                    "group": gname,
                    "atk_abs": gdata["attack"]["abs_rmse"],
                    "pop_abs_lb": rec["pop"]["abs_rmse_lb"],
                    "group_abs_lb": gdata["floor"]["abs_rmse_lb"],
                })

    summary = {
        "dataset": ds_key,
        "name": ds["name"],
        "elapsed_sec": round(time.time() - t0, 2),
        "d_raw": ds["d_raw"],
        "m_padded": ds["m_padded"],
        "excluded_cols": ds["excluded_cols"],
        "kept_cols": ds["kept_cols"],
        "K_grid": t1["K_grid"],
        "nu2_grid": t1["nu2_grid"],
        "B_mom": t1["B_mom"],
        "split_sizes": splits["sizes"],
        "raw_group_counts": ds.get("raw_group_counts"),
        "natural_weights": ds["natural_weights"],
        "test1_summary": {
            "gamma2_pop_abs_lb": pop_abs_2,
            "gamma2_worst_group": worst_g_2,
            "gamma2_worst_abs_lb": worst_v_2["floor"]["abs_rmse_lb"],
            "gamma2_rel_disparity_pct": round(disp_2 * 100.0, 2),
            "gamma5_pop_abs_lb": pop_abs_5,
            "gamma5_worst_group": worst_g_5,
            "gamma5_worst_abs_lb": worst_v_5["floor"]["abs_rmse_lb"],
            "gamma5_rel_disparity_pct": round(disp_5 * 100.0, 2),
            "group_floor_violations": violations,
            "pop_floor_breaches": pop_breaches,
        },
        "test2_summary": {
            "maj_group": t2["maj_group"],
            "min_group": t2["min_group"],
            "min_prior_ceiling_rho_lb": t2["min_prior_ceiling"]["rho_lb"],
            "min_prior_ceiling_abs_lb": t2["min_prior_ceiling"]["abs_rmse_lb"],
            "eps_sweeps": t2["eps_summaries"],
        },
    }
    with open(os.path.join(out_dir, f"summary_{ds_key}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[DONE {ds_key}] Saved CSV/JSON to {out_dir} in {summary['elapsed_sec']:.1f}s.")
    return summary, t1["rows_csv"], t2["rows_summary"], t2["rows_seeds"]


def merge_artifacts(out_dir: str, keys=("synthetic", "acs_race", "acs_race_sex")):
    t1_all, t2_all, t2s_all = [], [], []
    summaries = {}
    for k in keys:
        p1 = os.path.join(out_dir, f"test1_{k}.csv")
        p2 = os.path.join(out_dir, f"test2_{k}.csv")
        p2s = os.path.join(out_dir, f"test2_seeds_{k}.csv")
        ps = os.path.join(out_dir, f"summary_{k}.json")
        if os.path.isfile(p1):
            with open(p1, encoding="utf-8") as f:
                t1_all.extend(list(csv.DictReader(f)))
        if os.path.isfile(p2):
            with open(p2, encoding="utf-8") as f:
                t2_all.extend(list(csv.DictReader(f)))
        if os.path.isfile(p2s):
            with open(p2s, encoding="utf-8") as f:
                t2s_all.extend(list(csv.DictReader(f)))
        if os.path.isfile(ps):
            with open(ps, encoding="utf-8") as f:
                summaries[k] = json.load(f)

    write_csv(os.path.join(out_dir, "test1_all.csv"), t1_all)
    write_csv(os.path.join(out_dir, "test2_all.csv"), t2_all)
    write_csv(os.path.join(out_dir, "test2_seeds_all.csv"), t2s_all)

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "script_sha256": sha256_file(__file__),
        "acs_csv_sha256": sha256_file(os.path.join("data", "2018", "1-Year", "psam_p06.csv")),
        "datasets_included": list(summaries.keys()),
        "summaries": summaries,
    }
    with open(os.path.join(out_dir, "step1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[MERGED] Wrote test1_all.csv, test2_all.csv, test2_seeds_all.csv, step1_summary.json to {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["synthetic", "acs_race", "acs_race_sex", "all", "merge"],
        default="all",
    )
    parser.add_argument("--out-dir", default=os.path.join("results", "step1_tabular"))
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.dataset == "merge":
        merge_artifacts(args.out_dir)
        return

    keys = ["synthetic", "acs_race", "acs_race_sex"] if args.dataset == "all" else [args.dataset]
    for k in keys:
        run_single_dataset(k, args.out_dir, seed=args.seed)

    if args.dataset == "all":
        merge_artifacts(args.out_dir)


if __name__ == "__main__":
    main()
