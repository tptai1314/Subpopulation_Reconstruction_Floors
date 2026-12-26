#!/usr/bin/env python3
"""
M10 Go/No-Go Probe (Test 1 + Test 2)
Bám sát công thức của Anchor #33028 (From Pixels to Privacy-Sensitive Features):
  - Theorem 4.1: Per-sample CMI leakage bound via PRV KL integral
  - Corollary 3.7: Orthogonal Hadamard block tightening
  - Proposition 5.1 + Appendix E: Goldfeld plug-in entropy LCB (Cantelli + McDiarmid)
  - Section G.5: Prior-aware posterior-mean reconstruction attack
  - M10 Test 1: Tách chênh lệch prior thực chất (matched n_est) vs. auditing tax (imbalanced n_est)
  - M10 Test 2: Group-aware subsampling equalisation & Pareto trade-off (floor vs. minority accuracy)
"""

import argparse
import math
import time
import numpy as np
from scipy.linalg import hadamard
from scipy.special import gammaln, logsumexp
from scipy.stats import binom


# =============================================================================
# 1. ACCOUNTANTS: CMI LEAKAGE (Theorem 4.1) & EXACT POISSON-GAUSSIAN RDP
# =============================================================================

_GH_X, _GH_W = np.polynomial.hermite.hermgauss(128)
_STD_Z = np.sqrt(2.0) * _GH_X
_STD_W = _GH_W / np.sqrt(np.pi)


def prv_kl_bits(q: float, sigma: float) -> float:
    """
    K_t^PRV / ln(2) in bits (Theorem 4.1, Eq. 10 of #33028):
      P = (1-q) N(0, sigma^2) + q N(1, sigma^2), Q = N(0, sigma^2)
    """
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return (1.0 / (2.0 * sigma * sigma)) / np.log(2.0)

    inv_s = 1.0 / sigma
    half_inv_s2 = 0.5 / (sigma * sigma)
    log_1mq = np.log(1.0 - q)
    log_q = np.log(q)

    # Under Q: x = sigma * z -> (2x - 1)/(2 sigma^2) = z/sigma - 1/(2 sigma^2)
    a0 = _STD_Z * inv_s - half_inv_s2
    # Under N(1, sigma^2): x = 1 + sigma * z -> z/sigma + 1/(2 sigma^2)
    a1 = _STD_Z * inv_s + half_inv_s2

    log_r0 = np.logaddexp(log_1mq, log_q + a0)
    log_r1 = np.logaddexp(log_1mq, log_q + a1)

    kl_nats = (1.0 - q) * np.sum(_STD_W * log_r0) + q * np.sum(_STD_W * log_r1)
    return float(max(0.0, kl_nats) / np.log(2.0))


def gamma_bits(q: float, sigma: float, T: int) -> float:
    return T * prv_kl_bits(q, sigma)


def rdp_step_poisson_gaussian(q: float, sigma: float, alpha: int) -> float:
    """Exact integer-order RDP for Poisson-subsampled Gaussian (Mironov et al. 2019)."""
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
    """Convert T steps of Poisson-subsampled Gaussian RDP to (eps, delta)-DP."""
    if q <= 0.0:
        return 0.0
    alphas = list(range(2, 65)) + [80, 100, 128, 256]
    best_eps = float("inf")
    log_delta = np.log(delta)
    for a in alphas:
        rdp_total = T * rdp_step_poisson_gaussian(q, sigma, a)
        # Balle et al. (2020) optimal conversion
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
# 2. ORTHOGONAL BLOCK ENTROPY BOUND (Corollary 3.7 + Proposition 5.1)
# =============================================================================

def next_pow2(d: int) -> int:
    return 1 << (d - 1).bit_length()


def binary_entropy_bits(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))


def calibrate_rotation_and_scale(X_perp: np.ndarray, rng: np.random.Generator):
    """
    Calibrate mean, trace(Sigma), and U = m^{-1/2} H_m V^T strictly on D_perp
    (Reqs 3 & 4 of #33028). Pads to next power of 2 for exact Sylvester Hadamard.
    """
    n_p, d = X_perp.shape
    m = next_pow2(d)
    mu = X_perp.mean(axis=0)
    Xc = X_perp - mu
    if m > d:
        Xc = np.pad(Xc, ((0, 0), (0, m - d)), mode="constant")
    cov = (Xc.T @ Xc) / max(1, n_p - 1)
    tr_sigma = float(np.trace(cov))

    if n_p >= m:
        eigvals, eigvecs = np.linalg.eigh(cov)
        V_T = eigvecs.T
    else:
        # Data-free sign flip fallback (Remark C.1 of #33028)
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


def _mom_num_replicates(fail_prob: float, p_single: float = 0.25) -> int:
    """Smallest odd B such that Pr[Binomial(B, p_single) >= (B+1)/2] <= fail_prob."""
    B = 1
    while binom.sf((B - 1) // 2, B, p_single) > fail_prob:
        B += 2
    return B


def precompute_entropy_grid(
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
    """
    Goldfeld plug-in entropy estimator + finite-sample LCB margins (Proposition 5.1),
    tightened rigorously via:
      1. Scale-invariance of conditional MC variance in Lemma E.4(ii)
         (optimising deterministic rescaling a* > 0 given D_est, D_perp).
      2. Median-of-Means (MoM) over B independent MC replicates with exact
         Binomial tail (upgrades Cantelli O(sqrt(|G|/alpha1)) to O(sqrt(log(|G|/alpha1)))
         without any extra distributional assumptions).
    Returns dict keyed by (k, nu2) with h_mc, t_mc, t_md, h_lb, s.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    Z = project_and_pad(X_est, calib)
    n_est, m = Z.shape
    tr_sigma = calib["tr_sigma"]
    G_size = len(K_grid) * len(nu2_grid)
    alpha1 = alpha / 2.0
    alpha2 = alpha / 2.0

    # Sampling margin t_MD depends only on n_est, |G|, alpha2 (Lemma E.6)
    hb = binary_entropy_bits(1.0 / n_est)
    t_md = hb * np.sqrt(0.5 * n_est * np.log(G_size / alpha2))

    # Exact Binomial Median-of-Means replicate count B for single-replicate Cantelli p=1/4
    p_single = 0.25
    cantelli_single = np.sqrt((1.0 - p_single) / p_single)  # sqrt(3)
    B_mom = _mom_num_replicates(alpha1 / G_size, p_single=p_single)

    grid_stats = {}
    ln2 = np.log(2.0)

    for k in K_grid:
        assert m % k == 0, f"k={k} must divide padded dim m={m}"
        N_k = m // k

        # Pre-extract block arrays & mean squared norms (deterministic given D_est, D_perp)
        Y_blocks = []
        y_sq_blocks = []
        m_hat_blocks = np.zeros(N_k, dtype=np.float64)
        for b in range(N_k):
            Y_b = np.sqrt(N_k) * Z[:, b * k : (b + 1) * k]  # (n_est, k)
            y_sq = np.sum(Y_b * Y_b, axis=1)
            Y_blocks.append(Y_b)
            y_sq_blocks.append(y_sq)
            m_hat_blocks[b] = float(np.mean(y_sq))

        for nu2 in nu2_grid:
            s = float(np.sqrt(nu2 * tr_sigma / k))
            inv_2s2 = 1.0 / (2.0 * s * s)
            const_log_phi = -0.5 * k * np.log(2.0 * np.pi * s * s) - np.log(n_est)

            # Scale-optimal Lemma E.4(ii) variance constant (deterministic given D_est, D_perp)
            r_blocks = m_hat_blocks / (s * s)
            c_mc_blocks = (
                9.0 * k
                + 16.0 * r_blocks
                + 33.0 * np.sqrt(k * r_blocks)
                + 4.0 * np.sqrt(6.0) * (k ** 0.25) * (r_blocks ** 0.75)
            )
            sum_c_mc = float(np.sum(c_mc_blocks))

            # Deterministic per-replicate i.i.d. MC sample count M_rep (fixed before MC draws)
            target_t = target_tmc_per_dim * k
            M_req = int(math.ceil((cantelli_single ** 2) * sum_c_mc / ((ln2 * N_k * target_t) ** 2)))
            M_rep = max(64, min(max(64, max_total_per_rep // N_k), M_req))

            h_rep_blocks = np.zeros((B_mom, N_k), dtype=np.float64)
            n_q = B_mom * M_rep

            for b in range(N_k):
                Y_b = Y_blocks[b]
                y_sq = y_sq_blocks[b]

                # Draw n_q = B_mom * M_rep i.i.d. samples from empirical mixture f_hat(.; Pi_b)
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

            h_reps = np.mean(h_rep_blocks, axis=1)  # (B_mom,) independent unbiased replicates
            h_mc = float(np.median(h_reps))
            sigma_mc2_rep = float(sum_c_mc / ((ln2 ** 2) * (N_k ** 2) * M_rep))
            t_mc = float(cantelli_single * np.sqrt(sigma_mc2_rep))
            h_lb = h_mc - t_mc - t_md

            grid_stats[(k, nu2)] = {
                "h_mc": h_mc,
                "t_mc": t_mc,
                "t_md": t_md,
                "h_lb": h_lb,
                "s": s,
                "B_mom": B_mom,
                "M_rep": M_rep,
            }

    return grid_stats


def eval_floor_from_grid(grid_stats: dict, tr_sigma: float, gamma: float):
    """Evaluate relative floor rho* and absolute RMSE floor (both LCB and point estimate)."""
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
# 3. INFORMED-ADVERSARY POSTERIOR-MEAN ATTACK (Section G.5 of #33028)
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
    """
    Linear gradient-release attack (Schwethelm et al. 2024 + Hayes et al. 2023):
      Y_t = 1_t * clip(u, C) + sigma * C * xi_t
    Returns empirical absolute RMSE and normalized rho (using shadow tr_Sigma).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    mean_sh = X_shadow.mean(axis=0)
    Z_cand = X_shadow - mean_sh  # (n_cand, d)
    U_targ = X_targets - mean_sh  # (n_targ, d)

    cand_norms = np.linalg.norm(Z_cand, axis=1, keepdims=True)
    cand_scale = np.minimum(1.0, C / np.maximum(cand_norms, 1e-12))
    C_cand = Z_cand * cand_scale  # clipped candidate gradients (n_cand, d)
    c_sq = np.sum(C_cand * C_cand, axis=1)  # (n_cand,)

    targ_norms = np.linalg.norm(U_targ, axis=1, keepdims=True)
    targ_scale = np.minimum(1.0, C / np.maximum(targ_norms, 1e-12))
    C_targ = U_targ * targ_scale  # (n_targ, d)

    n_targ, d = U_targ.shape
    denom = 2.0 * (sigma * C) ** 2
    sq_errors = np.zeros(n_targ, dtype=np.float64)

    for idx in range(n_targ):
        if q >= 1.0:
            part = np.ones((T, 1), dtype=np.float64)
        else:
            part = (rng.random((T, 1)) < q).astype(np.float64)
        Y = part * C_targ[idx : idx + 1, :] + rng.normal(0.0, sigma * C, size=(T, d))

        # L_{t,j} = (2 <Y_t, c_j> - ||c_j||^2) / (2 sigma^2 C^2)
        dots = Y @ C_cand.T  # (T, n_cand)
        L = (2.0 * dots - c_sq[None, :]) / denom

        if q >= 1.0:
            log_lik = np.sum(L, axis=0)
        else:
            log_lik = np.sum(np.logaddexp(np.log(1.0 - q), np.log(q) + L), axis=0)

        log_w = log_lik - logsumexp(log_lik)
        w = np.exp(log_w)
        u_hat = w @ Z_cand
        sq_errors[idx] = float(np.sum((U_targ[idx] - u_hat) ** 2))

    abs_rmse = float(np.sqrt(np.mean(sq_errors)))
    tr_shadow = float(np.sum(np.var(Z_cand, axis=0, ddof=1)))
    rho_emp = abs_rmse / np.sqrt(tr_shadow)
    return {
        "abs_rmse": abs_rmse,
        "rho_emp": float(rho_emp),
        "se_abs_rmse": float(np.std(np.sqrt(sq_errors)) / np.sqrt(n_targ)),
    }


# =============================================================================
# 4. DATASETS: SYNTHETIC (KNOWN PRIORS) & ACS CALIFORNIA
# =============================================================================

def make_synthetic_dataset(seed: int = 2027):
    """
    Synthetic d=16 dataset with 3 groups:
      - Group 0 (Majority, broad isotropic): var=1.0 per dim -> tr(Sigma)=16.0
      - Group 1 (Minority A, tight scale): var=0.25 per dim -> tr(Sigma)=4.0 (tests Prior Ceiling)
      - Group 2 (Minority B, sharp low-rank manifold): 4 dims var=1.5, 12 dims var=0.04
                -> tr(Sigma)=6.48 (tests sharp conditional prior & relative rho* drop)
    Includes binary label y for Test 2 DP-SGD classification.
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

    std_maj = np.ones(d)
    std_min_tight = np.full(d, 0.5)
    std_min_lowrank = np.array([np.sqrt(1.5)] * 4 + [0.2] * 12)

    X0, y0 = sample_group(6000, np.zeros(d), std_maj, w_offset=0.0)
    X1, y1 = sample_group(3000, np.full(d, 0.4), std_min_tight, w_offset=-0.3)
    X2, y2 = sample_group(3000, np.full(d, -0.4), std_min_lowrank, w_offset=0.3)

    return {
        "name": "Synthetic (d=16, Known Priors)",
        "groups": {
            "Maj_Isotropic": (X0, y0),
            "MinA_TightScale": (X1, y1),
            "MinB_LowRank": (X2, y2),
        },
        "natural_weights": {"Maj_Isotropic": 0.80, "MinA_TightScale": 0.10, "MinB_LowRank": 0.10},
        "test2_pair": ("Maj_Isotropic", "MinB_LowRank"),
    }


def load_acs_california(seed: int = 2027):
    """Load ACSIncome California via folktables; split by Majority vs Minority race group."""
    try:
        from folktables import ACSDataSource, ACSIncome
    except ImportError:
        print("[WARN] Chưa cài 'folktables' -> bỏ qua phần ACS thật (chạy `pip install folktables`).")
        return None

    print("[INFO] Đang tải ACSIncome California (1-Year) qua folktables...")
    data_source = ACSDataSource(survey_year="2018", horizon="1-Year", survey="person")
    acs_data = data_source.get_data(states=["CA"], download=True)
    survey_year = str(acs_data["SERIALNO"].iloc[0])[:4] if "SERIALNO" in acs_data.columns else "2018"
    if "RELP" not in acs_data.columns and "RELSHIPP" in acs_data.columns:
        # Census renamed RELP -> RELSHIPP starting in ACS 2019
        acs_data = acs_data.copy()
        acs_data["RELP"] = acs_data["RELSHIPP"]
    print(f"[INFO] Đã nạp {len(acs_data):,} bản ghi ACS-CA (năm {survey_year}).")
    features, label, group = ACSIncome.df_to_numpy(acs_data)

    # RAC1P: 1 = White alone (Majority), 2 = Black/African American, 6 = Asian, etc.
    # Take White (1) vs Black (2) and Asian (6) to inspect clear demographic subgroups
    rng = np.random.default_rng(seed)
    X = features.astype(np.float64)
    y = label.astype(np.float64)

    # Global public-style scale estimation on a disjoint 5,000-row slice (Req 1 compliance)
    perm = rng.permutation(len(X))
    pub_idx, rem_idx = perm[:5000], perm[5000:]
    mu_pub = X[pub_idx].mean(axis=0)
    sd_pub = np.maximum(X[pub_idx].std(axis=0), 1e-6)
    X_rem = (X[rem_idx] - mu_pub) / sd_pub
    y_rem = y[rem_idx]
    g_rem = group[rem_idx]

    groups = {}
    for name, code in [("White_RAC1", 1), ("Asian_RAC6", 6), ("Black_RAC2", 2)]:
        mask = g_rem == code
        if np.sum(mask) >= 1200:
            idx = rng.permutation(np.where(mask)[0])
            cap = min(len(idx), 6000)
            groups[name] = (X_rem[idx[:cap]], y_rem[idx[:cap]])

    if len(groups) < 2:
        print("[WARN] Không đủ mẫu theo nhóm trong ACS.")
        return None

    min_name = "Black_RAC2" if "Black_RAC2" in groups else list(groups.keys())[-1]
    return {
        "name": f"ACSIncome-CA (d={X.shape[1]}, padded m={next_pow2(X.shape[1])})",
        "groups": groups,
        "natural_weights": {k: (0.75 if k == "White_RAC1" else 0.125) for k in groups},
        "test2_pair": ("White_RAC1", min_name),
    }


# =============================================================================
# 5. TEST 1: SUBPOPULATION FLOOR DISPARITY + ATTACK AUDIT
# =============================================================================

def run_test1(dataset: dict, gammas_to_test=(0.5, 2.0, 5.0), seed: int = 2027):
    print("\n" + "=" * 78)
    print(f"TEST 1 — SUBPOPULATION FLOOR vs. POPULATION FLOOR | {dataset['name']}")
    print("=" * 78)

    rng = np.random.default_rng(seed)
    groups = dataset["groups"]
    weights = dataset["natural_weights"]

    # Determine safe matched split sizes across all groups
    min_group_n = min(len(v[0]) for v in groups.values())
    n_perp = min(600, min_group_n // 5)
    n_targ = 100
    n_est_matched = min(1500, min_group_n - n_perp - n_targ)
    n_est_small = min(300, n_est_matched // 3)

    # Build Population mixture (natural weights)
    pop_X_list = []
    group_splits = {}
    for gname, (Xg, yg) in groups.items():
        perm = rng.permutation(len(Xg))
        Xg_p = Xg[perm]
        D_perp = Xg_p[:n_perp]
        D_targ = Xg_p[n_perp : n_perp + n_targ]
        D_est_full = Xg_p[n_perp + n_targ : n_perp + n_targ + n_est_matched]
        group_splits[gname] = {
            "perp": D_perp,
            "targ": D_targ,
            "est_matched": D_est_full,
            "est_small": D_est_full[:n_est_small],
        }
        take = max(50, int(round(weights[gname] * (n_perp + n_est_matched))))
        pop_X_list.append(Xg_p[: min(take, len(Xg_p))])

    X_pop = np.vstack(pop_X_list)
    rng.shuffle(X_pop)
    pop_perp = X_pop[:n_perp]
    pop_est = X_pop[n_perp : n_perp + n_est_matched]

    m = next_pow2(X_pop.shape[1])
    K_grid = [k for k in [1, 2, 4, 8, 16] if k <= m and m % k == 0]
    nu2_grid = [0.2, 0.4, 0.8, 1.6, 3.2, 6.4]

    # Calibrate & compute entropy grids
    pop_calib = calibrate_rotation_and_scale(pop_perp, rng)
    pop_grid = precompute_entropy_grid(pop_est, pop_calib, K_grid, nu2_grid, rng=rng)

    g_calibs = {}
    g_grids_matched = {}
    g_grids_small = {}
    for gname, sp in group_splits.items():
        g_calibs[gname] = calibrate_rotation_and_scale(sp["perp"], rng)
        g_grids_matched[gname] = precompute_entropy_grid(
            sp["est_matched"], g_calibs[gname], K_grid, nu2_grid, rng=rng
        )
        g_grids_small[gname] = precompute_entropy_grid(
            sp["est_small"], g_calibs[gname], K_grid, nu2_grid, rng=rng
        )

    print(
        f"Split sizes: n_perp={n_perp}, n_est(matched)={n_est_matched}, "
        f"n_est(small_tax)={n_est_small}, n_targets={n_targ}, m={m}, K={K_grid}"
    )

    gate1_records = []
    for gamma in gammas_to_test:
        print(f"\n--- Leakage budget gamma = {gamma:.2f} bits ---")
        header = (
            f"{'Group':<18} | {'RMSE_pr':>7} | {'Abs_LB':>7} | {'Abs_Pt':>7} | "
            f"{'rho*_LB':>7} | {'rho*_Pt':>7} | {'Tax(sm)':>7} | {'Atk_Abs':>7} | {'Atk_rho':>7}"
        )
        print(header)
        print("-" * len(header))

        pop_fl = eval_floor_from_grid(pop_grid, pop_calib["tr_sigma"], gamma)
        print(
            f"{'POPULATION':<18} | {pop_fl['rmse_prior']:7.3f} | {pop_fl['abs_rmse_lb']:7.3f} | "
            f"{pop_fl['abs_rmse_pt']:7.3f} | {pop_fl['rho_lb']:7.3f} | {pop_fl['rho_pt']:7.3f} | "
            f"{'---':>7} | {'---':>7} | {'---':>7}"
        )

        # Single-step linear attack calibrated to exact gamma (q=1, T=1)
        sigma_atk = solve_sigma_for_gamma(q=1.0, T=1, target_gamma=gamma)
        row_results = {"gamma": gamma, "pop": pop_fl, "groups": {}}

        for gname, sp in group_splits.items():
            fl_m = eval_floor_from_grid(g_grids_matched[gname], g_calibs[gname]["tr_sigma"], gamma)
            fl_s = eval_floor_from_grid(g_grids_small[gname], g_calibs[gname]["tr_sigma"], gamma)
            tax_drop = fl_m["rho_lb"] - fl_s["rho_lb"]

            # Group-informed adversary (knows group prior via group shadow)
            atk = run_posterior_mean_attack(
                sp["targ"], sp["est_matched"], q=1.0, T=1, sigma=sigma_atk, C=1.0, rng=rng
            )
            row_results["groups"][gname] = {"floor": fl_m, "floor_small": fl_s, "attack": atk}

            print(
                f"{gname:<18} | {fl_m['rmse_prior']:7.3f} | {fl_m['abs_rmse_lb']:7.3f} | "
                f"{fl_m['abs_rmse_pt']:7.3f} | {fl_m['rho_lb']:7.3f} | {fl_m['rho_pt']:7.3f} | "
                f"{tax_drop:+7.3f} | {atk['abs_rmse']:7.3f} | {atk['rho_emp']:7.3f}"
            )
        gate1_records.append(row_results)

    return {
        "records": gate1_records,
        "calibs": g_calibs,
        "grids_matched": g_grids_matched,
    }


# =============================================================================
# 6. TEST 2: GROUP-AWARE SUBSAMPLING EQUALISATION & DP-SGD ACCURACY TRADE-OFF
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
    seeds=(0, 1, 2),
):
    """
    Exact per-sample clipped DP-SGD for binary logistic regression with
    heterogeneous Poisson subsampling: group 0 sampled at q_maj, group 1 at q_min.
    """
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
                Xb = X_tr_b[mask]
                yb = y_train[mask]
                logits = np.clip(Xb @ w, -30.0, 30.0)
                preds = 1.0 / (1.0 + np.exp(-logits))
                grads = (preds - yb)[:, None] * Xb  # (B, d+1)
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
        acc_all_list.append(float(np.mean(preds_te == y_test)))
        acc_maj_list.append(float(np.mean(preds_te[g_test == 0] == y_test[g_test == 0])))
        acc_min_list.append(float(np.mean(preds_te[g_test == 1] == y_test[g_test == 1])))

    return {
        "acc_all": float(np.mean(acc_all_list)),
        "acc_maj": float(np.mean(acc_maj_list)),
        "acc_min": float(np.mean(acc_min_list)),
        "acc_min_std": float(np.std(acc_min_list)),
    }


def run_test2(dataset: dict, test1_out: dict, target_eps: float = 8.0, T: int = 300, seed: int = 2027):
    print("\n" + "=" * 78)
    print(f"TEST 2 — EQUALISATION & ACCURACY TRADE-OFF (eps <= {target_eps}) | {dataset['name']}")
    print("=" * 78)

    rng = np.random.default_rng(seed + 1)
    maj_name, min_name = dataset["test2_pair"]
    X_maj, y_maj = dataset["groups"][maj_name]
    X_min, y_min = dataset["groups"][min_name]

    # Build imbalanced training set (85% maj, 15% min) and balanced test set
    n_te = min(400, len(X_min) // 4)
    n_tr_min = min(600, len(X_min) - n_te)
    n_tr_maj = min(int(n_tr_min * 5.0), len(X_maj) - n_te)

    X_tr = np.vstack([X_maj[:n_tr_maj], X_min[:n_tr_min]])
    y_tr = np.concatenate([y_maj[:n_tr_maj], y_min[:n_tr_min]])
    g_tr = np.concatenate([np.zeros(n_tr_maj, dtype=int), np.ones(n_tr_min, dtype=int)])

    X_te = np.vstack([X_maj[n_tr_maj : n_tr_maj + n_te], X_min[n_tr_min : n_tr_min + n_te]])
    y_te = np.concatenate([y_maj[n_tr_maj : n_tr_maj + n_te], y_min[n_tr_min : n_tr_min + n_te]])
    g_te = np.concatenate([np.zeros(n_te, dtype=int), np.ones(n_te, dtype=int)])

    n_total = len(X_tr)
    delta = n_total ** (-1.1)
    q_base = 0.08
    sigma = calibrate_sigma_for_eps(q_base, T, target_eps, delta)

    maj_calib = test1_out["calibs"][maj_name]
    min_calib = test1_out["calibs"][min_name]
    maj_grid = test1_out["grids_matched"][maj_name]
    min_grid = test1_out["grids_matched"][min_name]

    gamma_maj = gamma_bits(q_base, sigma, T)
    fl_maj = eval_floor_from_grid(maj_grid, maj_calib["tr_sigma"], gamma_maj)
    fl_min_zero = eval_floor_from_grid(min_grid, min_calib["tr_sigma"], 0.0)

    print(
        f"Pair: {maj_name} (n_tr={n_tr_maj}) vs {min_name} (n_tr={n_tr_min}) | "
        f"T={T}, q_base={q_base}, sigma={sigma:.3f}, delta={delta:.2e}"
    )
    print(
        f"Majority baseline @ q={q_base}: gamma={gamma_maj:.3f} bits, "
        f"rho*_LB={fl_maj['rho_lb']:.3f}, Abs_RMSE_LB={fl_maj['abs_rmse_lb']:.3f}"
    )
    print(
        f"Minority PRIOR CEILING @ gamma=0: "
        f"rho*_LB={fl_min_zero['rho_lb']:.3f}, Abs_RMSE_LB={fl_min_zero['abs_rmse_lb']:.3f}"
    )
    prior_ceiling_blocked = fl_min_zero["abs_rmse_lb"] < fl_maj["abs_rmse_lb"]
    if prior_ceiling_blocked:
        print(
            "[FINDING] PRIOR-CEILING REGIME DETECTED: Ngay cả khi q_min -> 0, "
            "sàn tuyệt đối nhóm thiểu số vẫn thấp hơn sàn nhóm đa số "
            "(chỉ cân bằng được sàn tương đối rho* hoặc cần mục tiêu lai)."
        )

    header = (
        f"{'q_min/q0':>8} | {'eps_min':>7} | {'gam_min':>7} | "
        f"{'rho*_min':>8} | {'Abs_min':>7} | {'Acc_Maj':>7} | {'Acc_Min':>7} | {'Gap_Acc':>7}"
    )
    print("\n" + header)
    print("-" * len(header))

    pareto_rows = []
    for mult in [1.0, 0.75, 0.50, 0.30, 0.15, 0.05]:
        q_min = q_base * mult
        eps_min = compute_eps_rdp(q_min, sigma, T, delta)
        gam_min = gamma_bits(q_min, sigma, T)
        fl_min = eval_floor_from_grid(min_grid, min_calib["tr_sigma"], gam_min)

        res = train_dpsgd_logreg_group_subsampling(
            X_tr, y_tr, g_tr, X_te, y_te, g_te,
            q_maj=q_base, q_min=q_min, sigma=sigma, T=T, seeds=(0, 1, 2)
        )
        gap_acc = res["acc_maj"] - res["acc_min"]
        pareto_rows.append({"mult": mult, "q_min": q_min, "floor": fl_min, "acc": res})
        print(
            f"{mult:8.2f} | {eps_min:7.2f} | {gam_min:7.3f} | "
            f"{fl_min['rho_lb']:8.3f} | {fl_min['abs_rmse_lb']:7.3f} | "
            f"{res['acc_maj']*100:6.2f}% | {res['acc_min']*100:6.2f}% | {gap_acc*100:+6.2f}%"
        )

    return {
        "maj_floor": fl_maj,
        "min_zero_floor": fl_min_zero,
        "prior_ceiling_blocked": prior_ceiling_blocked,
        "pareto": pareto_rows,
    }


# =============================================================================
# 7. AUTOMATED GO / NO-GO SUMMARY
# =============================================================================

def summarize_gates(name: str, t1: dict, t2: dict):
    print("\n" + "#" * 78)
    print(f"GO / NO-GO VERDICT — {name}")
    print("#" * 78)

    # Gate 1A: Significant disparity at middle gamma (matched n_est)
    mid = t1["records"][len(t1["records"]) // 2]
    pop_abs = mid["pop"]["abs_rmse_lb"]
    min_abs = min(v["floor"]["abs_rmse_lb"] for v in mid["groups"].values())
    rel_abs_gap = (pop_abs - min_abs) / max(pop_abs, 1e-9)

    # Gate 1B: Soundness (attack never violates lower bound beyond 2*SE)
    violations = 0
    for rec in t1["records"]:
        for gname, gdata in rec["groups"].items():
            if gdata["attack"]["abs_rmse"] + 2.0 * gdata["attack"]["se_abs_rmse"] < gdata["floor"]["abs_rmse_lb"]:
                violations += 1

    # Gate 2: Equalisation utility retention at mult=0.50 vs mult=1.0
    base_acc = t2["pareto"][0]["acc"]["acc_min"]
    eq_acc = t2["pareto"][2]["acc"]["acc_min"]  # mult=0.50
    acc_drop_pp = (base_acc - eq_acc) * 100.0
    rho_gain = t2["pareto"][2]["floor"]["rho_lb"] - t2["pareto"][0]["floor"]["rho_lb"]

    g1a = "PASS" if rel_abs_gap >= 0.15 else "WARN (gap nhỏ)"
    g1b = "PASS" if violations == 0 else f"FAIL ({violations} vi phạm cận dưới)"
    g2 = "PASS" if acc_drop_pp <= 5.0 else "WARN (tụt accuracy mạnh -> nên pivot cơ chế)"

    print(f"  Gate 1A (Matched-n_est Abs Disparity @ gamma={mid['gamma']}): {rel_abs_gap*100:5.1f}%  -> {g1a}")
    print(f"  Gate 1B (Attack Soundness >= Certified Floor):             {violations} viol. -> {g1b}")
    print(f"  Gate 2  (q_min=0.5*q0: delta_rho*={rho_gain:+.3f}, acc_drop={acc_drop_pp:+.2f}pp) -> {g2}")
    if t2["prior_ceiling_blocked"]:
        print("  Insight: Vùng Prior-Ceiling xuất hiện rõ -> có thể đóng gói thành Định lý/Nhận xét chính!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["synthetic", "acs", "all"], default="synthetic")
    parser.add_argument("--eps", type=float, default=8.0, help="Overall DP budget for Test 2")
    args = parser.parse_args()

    t0 = time.time()
    datasets = []
    if args.mode in ("synthetic", "all"):
        datasets.append(make_synthetic_dataset())
    if args.mode in ("acs", "all"):
        acs = load_acs_california()
        if acs is not None:
            datasets.append(acs)

    for ds in datasets:
        t1 = run_test1(ds, gammas_to_test=(0.5, 2.0, 5.0))
        t2 = run_test2(ds, t1, target_eps=args.eps, T=300)
        summarize_gates(ds["name"], t1, t2)

    print(f"\n[DONE] Hoàn tất trong {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()