#!/usr/bin/env python3
"""
M10 Core Library — Unified CPU (Tabular) & GPU (Vision) Engine
--------------------------------------------------------------
Single Source of Truth for Anchor #33028 + M10 Section 4 Theory:
  - Lemma 1: Exact PRV CMI leakage & Poisson-Gaussian RDP accountant (NumPy/SciPy)
  - Theorem 1: Floor evaluation (absolute & relative) for Prior-Ceiling / Equalisation
  - Proposition 1: Scale-invariant c_MC*(k, r_b) + Exact Binomial Median-of-Means LCB
      * CPU engine (NumPy/SciPy, no PyTorch required) for low-d tabular benchmarks (Step 1)
      * GPU engine (PyTorch, lazy/optional import) for Pixel & LPIPS vision benchmarks (Steps 2-3):
          - Kronecker Hadamard rotations (H_3072 = H_12 x H_64 x H_4; H_32768 = H_64 x H_64 x H_8)
          - Exact LPIPS AlexNet feature map Psi_LPIPS with runtime distance assertion
          - GPU-batched MoM entropy LCB & Posterior-Mean reconstruction attack
"""

import math
import numpy as np
from scipy.linalg import hadamard
from scipy.special import gammaln, logsumexp
from scipy.stats import binom

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None     # type: ignore[assignment]
    F = None      # type: ignore[assignment]
    _HAS_TORCH = False


def _require_torch():
    if not _HAS_TORCH:
        raise ImportError(
            "PyTorch is required for GPU/vision functions in m10_core. "
            "Install requirements_ec2.txt on your GPU environment."
        )


def _no_grad(fn):
    return torch.no_grad()(fn) if _HAS_TORCH else fn


# =============================================================================
# 1. ACCOUNTANTS: CMI LEAKAGE (Theorem 4.1) & EXACT POISSON-GAUSSIAN RDP
# =============================================================================

_GH_X, _GH_W = np.polynomial.hermite.hermgauss(128)
_STD_Z = np.sqrt(2.0) * _GH_X
_STD_W = _GH_W / np.sqrt(np.pi)


def prv_kl_bits(q: float, sigma: float) -> float:
    """K_t^PRV / ln(2) in bits (Theorem 4.1, Eq. 10 of #33028)."""
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return float((1.0 / (2.0 * sigma * sigma)) / np.log(2.0))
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
    """Convert T steps of Poisson-subsampled Gaussian RDP to (eps, delta)-DP (Balle et al. 2020)."""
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
    lo, hi = 0.05, 100.0
    while compute_eps_rdp(q, hi, T, delta) > target_eps:
        hi *= 2.0
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if compute_eps_rdp(q, mid, T, delta) > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


def solve_sigma_for_gamma(q: float, T: int, target_gamma: float) -> float:
    lo, hi = 0.01, 500.0
    while gamma_bits(q, hi, T) > target_gamma:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if gamma_bits(q, mid, T) > target_gamma:
            lo = mid
        else:
            hi = mid
    return hi


def solve_q_for_relative_equalisation(
    grid_min: dict,
    tr_min: float,
    target_rho: float,
    q_max: float,
    sigma: float,
    T: int,
):
    """
    Theorem 1(3) exact 1D bisection on [0, q_max] to find q_g* achieving
    rho_min*(gamma(q_g*, sigma, T)) >= target_rho with zero extra DP cost.
    Returns (feasible, q_star, rho_at_zero).
    """
    rho_zero = eval_floor_from_grid(grid_min, tr_min, 0.0)["rho_lb"]
    if rho_zero < target_rho:
        return False, 0.0, rho_zero
    rho_at_max = eval_floor_from_grid(grid_min, tr_min, gamma_bits(q_max, sigma, T))["rho_lb"]
    if rho_at_max >= target_rho:
        return True, q_max, rho_zero

    lo, hi = 0.0, q_max
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        r_mid = eval_floor_from_grid(grid_min, tr_min, gamma_bits(mid, sigma, T))["rho_lb"]
        if r_mid >= target_rho:
            lo = mid
        else:
            hi = mid
    return True, lo, rho_zero


# =============================================================================
# 2. SHARED ENTROPY LCB & FLOOR EVALUATION PRIMITIVES (Proposition 1)
# =============================================================================

def next_pow2(d: int) -> int:
    return 1 << (d - 1).bit_length()


def binary_entropy_bits(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p))


def select_mom_blocks(G_size: int, alpha1: float, p_fail: float = 0.25) -> int:
    """Smallest odd B such that Pr[Binomial(B, p_fail) >= (B+1)/2] <= alpha1 / G_size."""
    target = alpha1 / G_size
    B = 1
    while float(binom.sf((B - 1) // 2, B, p_fail)) > target:
        B += 2
    return B


def scale_optimal_c_mc(k: int, r_blocks: np.ndarray) -> np.ndarray:
    """
    Scale-invariant optimal variance constant c_MC*(k, r_b) (Proposition 1, Eq. 5):
      c_MC*(k, r) = 9k + 16r + 33 sqrt(k r) + 4 sqrt(6) k^{1/4} r^{3/4},  r = m_hat / s^2.
    """
    r = np.asarray(r_blocks, dtype=np.float64)
    return (
        9.0 * k
        + 16.0 * r
        + 33.0 * np.sqrt(k * r)
        + 4.0 * np.sqrt(6.0) * (k ** 0.25) * (r ** 0.75)
    )


def eval_floor_from_grid(grid_stats: dict, tr_sigma: float, gamma: float) -> dict:
    """Evaluate relative floor rho* and absolute RMSE floor (both LCB and point estimate)."""
    best_rho_lb = 0.0
    best_rho_pt = 0.0
    best_pair = None
    best_t_mc = 0.0
    best_t_md = 0.0

    for (k, nu2), st in grid_stats.items():
        coef = k / (2.0 * math.pi * math.e * tr_sigma)
        val_lb = coef * (2.0 ** (2.0 * (st["h_lb"] - gamma) / k)) - nu2
        val_pt = coef * (2.0 ** (2.0 * (st["h_mc"] - gamma) / k)) - nu2
        rho_lb = math.sqrt(max(0.0, val_lb))
        rho_pt = math.sqrt(max(0.0, val_pt))
        if rho_lb > best_rho_lb:
            best_rho_lb = rho_lb
            best_pair = (k, nu2)
            best_t_mc = float(st["t_mc"])
            best_t_md = float(st["t_md"])
        if rho_pt > best_rho_pt:
            best_rho_pt = rho_pt

    rmse_prior = math.sqrt(tr_sigma)
    return {
        "rho_lb": float(best_rho_lb),
        "rho_pt": float(best_rho_pt),
        "abs_rmse_lb": float(best_rho_lb * rmse_prior),
        "abs_rmse_pt": float(best_rho_pt * rmse_prior),
        "rmse_prior": float(rmse_prior),
        "best_pair": best_pair,
        "best_k": best_pair[0] if best_pair else None,
        "best_nu2": best_pair[1] if best_pair else None,
        "t_mc": best_t_mc,
        "t_md": best_t_md,
        "margin_bits": float(best_t_mc + best_t_md),
    }


def serialize_grid(grid_stats: dict) -> dict:
    return {f"{k}_{nu2}": v for (k, nu2), v in grid_stats.items()}


def deserialize_grid(d: dict) -> dict:
    out = {}
    for key, val in d.items():
        k_str, nu_str = key.split("_")
        out[(int(k_str), float(nu_str))] = val
    return out


# =============================================================================
# 3. CPU TABULAR ENGINE (NumPy/SciPy, No PyTorch Required — Step 1)
# =============================================================================

def calibrate_rotation_and_scale_cpu(X_perp: np.ndarray, rng: np.random.Generator) -> dict:
    """Calibrate mean, tr(Sigma), and U = m^{-1/2} H_m V^T strictly on D_perp (Reqs 3 & 4)."""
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


def project_and_pad_cpu(X: np.ndarray, calib: dict) -> np.ndarray:
    Xc = X - calib["mu"]
    m, d = calib["m"], calib["d"]
    if m > d:
        Xc = np.pad(Xc, ((0, 0), (0, m - d)), mode="constant")
    return Xc @ calib["U"].T


def precompute_entropy_grid_mom_cpu(
    X_est: np.ndarray,
    calib: dict,
    K_grid: list,
    nu2_grid: list,
    alpha: float = 0.05,
    rng: np.random.Generator = None,
    batch_size: int = 1024,
    target_tmc_per_dim: float = 0.10,
    max_total_per_rep: int = 2500,
) -> dict:
    """
    CPU Goldfeld plug-in entropy estimator with exact finite-sample LCB (Proposition 1):
      - Scale-invariant c_MC*(k, m_hat / s^2)
      - Median-of-Means over B independent i.i.d. MC replicates (exact Binomial tail)
      - Fast float64 max-shift log-sum-exp
    """
    if rng is None:
        rng = np.random.default_rng(0)

    Z = project_and_pad_cpu(X_est, calib)
    n_est, m = Z.shape
    tr_sigma = calib["tr_sigma"]
    G_size = len(K_grid) * len(nu2_grid)
    alpha1 = alpha / 2.0
    alpha2 = alpha / 2.0

    hb = binary_entropy_bits(1.0 / n_est)
    t_md = hb * math.sqrt(0.5 * n_est * math.log(G_size / alpha2))

    p_single = 0.25
    cantelli_mult = math.sqrt((1.0 - p_single) / p_single)  # sqrt(3)
    B_mom = select_mom_blocks(G_size, alpha1, p_fail=p_single)

    grid_stats = {}
    ln2 = math.log(2.0)

    for k in K_grid:
        assert m % k == 0, f"k={k} must divide padded dim m={m}"
        N_k = m // k

        Y_blocks = []
        y_sq_blocks = []
        m_hat_blocks = np.zeros(N_k, dtype=np.float64)
        for b in range(N_k):
            Y_b = math.sqrt(N_k) * Z[:, b * k : (b + 1) * k]
            y_sq = np.sum(Y_b * Y_b, axis=1)
            Y_blocks.append(Y_b)
            y_sq_blocks.append(y_sq)
            m_hat_blocks[b] = float(np.mean(y_sq))

        for nu2 in nu2_grid:
            s = math.sqrt(nu2 * tr_sigma / k)
            inv_2s2 = 1.0 / (2.0 * s * s)
            const_log_phi = -0.5 * k * math.log(2.0 * math.pi * s * s) - math.log(n_est)

            c_mc_blocks = scale_optimal_c_mc(k, m_hat_blocks / (s * s))
            sum_c_mc = float(np.sum(c_mc_blocks))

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

            h_reps = np.mean(h_rep_blocks, axis=1)
            h_mc = float(np.median(h_reps))
            sigma_mc2_rep = float(sum_c_mc / ((ln2 ** 2) * (N_k ** 2) * M_rep))
            t_mc = float(cantelli_mult * math.sqrt(sigma_mc2_rep))
            h_lb = h_mc - t_mc - t_md

            grid_stats[(int(k), float(nu2))] = {
                "h_mc": h_mc,
                "t_mc": t_mc,
                "t_md": t_md,
                "h_lb": h_lb,
                "s": s,
                "B_mom": B_mom,
                "M_rep": M_rep,
            }

    return grid_stats


def run_posterior_mean_attack_cpu(
    X_targets: np.ndarray,
    X_shadow: np.ndarray,
    q: float,
    T: int,
    sigma: float,
    C: float = 1.0,
    rng: np.random.Generator = None,
) -> dict:
    """CPU informed-adversary posterior-mean reconstruction attack (Section G.5)."""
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
        part = np.ones((T, 1), dtype=np.float64) if q >= 1.0 else (rng.random((T, 1)) < q).astype(np.float64)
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
        "rho_emp": float(abs_rmse / math.sqrt(tr_shadow)),
        "se_abs_rmse": float(np.std(np.sqrt(sq_errors)) / math.sqrt(n_targ)),
    }


# =============================================================================
# 4. GPU VISION ENGINE: KRONECKER HADAMARD, LPIPS, MoM LCB & ATTACK (Steps 2-3)
# =============================================================================

def make_hadamard_12() -> np.ndarray:
    """Exact Paley Type-I Hadamard matrix of order 12 (H @ H.T == 12 I)."""
    p = 11
    qr = {1, 3, 4, 5, 9}
    Q = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            if diff != 0:
                Q[i, j] = 1.0 if diff in qr else -1.0
    H = np.ones((12, 12), dtype=np.float64)
    H[0, 0] = 1.0
    H[0, 1:] = 1.0
    H[1:, 0] = -1.0
    H[1:, 1:] = Q + np.eye(p)
    assert np.max(np.abs(H @ H.T - 12.0 * np.eye(12))) < 1e-11
    return H


def get_kronecker_factors(m: int, device, dtype=None):
    _require_torch()
    if dtype is None:
        dtype = torch.float32
    if m == 3072:
        mats = [make_hadamard_12(), hadamard(64).astype(np.float64), hadamard(4).astype(np.float64)]
    elif m == 12288:
        mats = [make_hadamard_12(), hadamard(64).astype(np.float64), hadamard(16).astype(np.float64)]
    elif m == 32768:
        mats = [hadamard(64).astype(np.float64), hadamard(64).astype(np.float64), hadamard(8).astype(np.float64)]
    else:
        raise ValueError(f"Unsupported Kronecker Hadamard dimension m={m}")
    return [torch.tensor(H, device=device, dtype=dtype) for H in mats]


@_no_grad
def apply_kron_hadamard_gpu(X, mu, signs, m: int, factors: list, chunk_size: int = 1024):
    """Applies U = m^{-1/2} H_m D to (X - mu), zero-padding if d < m."""
    _require_torch()
    N, d = X.shape
    dims = [H.shape[0] for H in factors]
    assert int(np.prod(dims)) == m
    inv_sqrt_m = 1.0 / math.sqrt(m)
    out = torch.empty((N, m), device=X.device, dtype=X.dtype)

    for start in range(0, N, chunk_size):
        end = min(N, start + chunk_size)
        xc = X[start:end] - mu
        if m > d:
            xc = F.pad(xc, (0, m - d), value=0.0)
        y = xc * signs
        y = y.view(end - start, *dims)
        y = torch.einsum("nabc,da->ndbc", y, factors[0])
        y = torch.einsum("nabc,db->nadc", y, factors[1])
        y = torch.einsum("nabc,dc->nabd", y, factors[2])
        out[start:end] = y.reshape(end - start, m) * inv_sqrt_m
    return out


_ModuleBase = nn.Module if _HAS_TORCH else object


class ExactLPIPSFeatureExtractor(_ModuleBase):
    """
    Extracts Psi_LPIPS(x) in R^{31872} for images resized to 64x64 so that:
        || Psi_LPIPS(x) - Psi_LPIPS(x') ||_2^2 == LPIPS_alex(x, x')
    Verified by runtime assertion against lpips.LPIPS(net='alex').
    """
    def __init__(self, device):
        _require_torch()
        super().__init__()
        import lpips
        # PyTorch >= 2.6 defaults torch.load(..., weights_only=True), which rejects
        # lpips==0.1.4's bundled pre-1.6 legacy checkpoint weights/v0.1/alex.pth.
        _orig_load = torch.load
        def _compat_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _orig_load(*args, **kwargs)
        torch.load = _compat_load
        try:
            self.loss_fn = lpips.LPIPS(net="alex").to(device).eval()
        finally:
            torch.load = _orig_load
        for p in self.loss_fn.parameters():
            p.requires_grad_(False)
        self.device = device
        self.sqrt_weights = []
        for lin in self.loss_fn.lins:
            w = lin.model[1].weight.detach().view(1, -1, 1, 1).clamp(min=0.0)
            self.sqrt_weights.append(torch.sqrt(w).to(device))

    @_no_grad
    def forward(self, imgs_01):
        x = imgs_01.to(self.device)
        if x.shape[-2:] != (64, 64):
            x = F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False)
        x = x * 2.0 - 1.0
        in_scaled = self.loss_fn.scaling_layer(x)
        outs = self.loss_fn.net.forward(in_scaled)
        feats = []
        for l_idx, feat in enumerate(outs):
            norm = torch.sqrt(torch.sum(feat ** 2, dim=1, keepdim=True) + 1e-10)
            f_norm = feat / norm
            _, _, H_l, W_l = f_norm.shape
            scale = self.sqrt_weights[l_idx] / math.sqrt(H_l * W_l)
            feats.append((f_norm * scale).reshape(x.shape[0], -1))
        return torch.cat(feats, dim=1)

    @_no_grad
    def verify_exactness(self):
        x = torch.rand(4, 3, 32, 32, device=self.device)
        y = torch.rand(4, 3, 32, 32, device=self.device)
        psi_x = self.forward(x)
        psi_y = self.forward(y)
        sq_dist = torch.sum((psi_x - psi_y) ** 2, dim=1)

        x64 = F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False) * 2.0 - 1.0
        y64 = F.interpolate(y, size=(64, 64), mode="bilinear", align_corners=False) * 2.0 - 1.0
        lpips_ref = self.loss_fn(x64, y64).view(-1)
        max_err = float(torch.max(torch.abs(sq_dist - lpips_ref)).item())
        assert max_err < 1e-4, f"LPIPS feature map mismatch! max_err={max_err}"
        return int(psi_x.shape[1]), max_err


@_no_grad
def calibrate_group_gpu(X_perp, m: int, seed: int = 0):
    """Computes mu, tr_Sigma, and fixed random diagonal sign flip D on D_perp."""
    _require_torch()
    n_p, d = X_perp.shape
    mu = X_perp.mean(dim=0)
    xc = X_perp - mu
    tr_sigma = float((torch.sum(xc * xc) / max(1, n_p - 1)).item())
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (m,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(X_perp.device)
    return {"mu": mu, "d": d, "m": m, "tr_sigma": tr_sigma, "signs": signs}


@_no_grad
def precompute_entropy_grid_mom_gpu(
    X_est,
    calib: dict,
    K_grid: list,
    nu2_grid: list,
    factors: list,
    alpha: float = 0.05,
    n_mc_per_rep: int = 2,
    seed: int = 0,
    block_chunk: int = 64,
    target_tmc_per_dim: float = 0.02,
):
    """
    GPU-batched Goldfeld plug-in + Scale-Invariant c_MC*(k, r_b) + Exact MoM LCB (Proposition 1).
    Draws M_rep i.i.d. samples per block per MoM replicate (determined strictly from D_est, D_perp
    before MC sampling) targeting t_mc / k <= target_tmc_per_dim for 10-50x speedup on high-dim
    LPIPS/Pixel while keeping finite-sample coverage exact.
    """
    _require_torch()
    device = X_est.device
    Z = apply_kron_hadamard_gpu(X_est, calib["mu"], calib["signs"], calib["m"], factors)
    n_est, m = Z.shape
    tr_sigma = calib["tr_sigma"]
    G_size = len(K_grid) * len(nu2_grid)
    alpha1 = alpha / 2.0
    alpha2 = alpha / 2.0

    B_mom = select_mom_blocks(G_size, alpha1, p_fail=0.25)
    cantelli_mult = math.sqrt(3.0)
    hb = binary_entropy_bits(1.0 / n_est)
    t_md = hb * math.sqrt(0.5 * n_est * math.log(G_size / alpha2))
    ln2 = math.log(2.0)

    gen = torch.Generator(device=device).manual_seed(seed)
    grid_stats = {}

    for k in K_grid:
        assert m % k == 0, f"k={k} must divide m={m}"
        N_k = m // k
        sqrt_Nk = math.sqrt(N_k)
        Y_all = (Z.view(n_est, N_k, k).permute(1, 0, 2).contiguous()) * sqrt_Nk
        y_sq_all = torch.sum(Y_all * Y_all, dim=2)
        m_hat_all = torch.mean(y_sq_all, dim=1).double().cpu().numpy()

        for nu2 in nu2_grid:
            s = math.sqrt(nu2 * tr_sigma / k)
            inv_2s2 = 1.0 / (2.0 * s * s)
            const_log_phi = -0.5 * k * math.log(2.0 * math.pi * s * s) - math.log(n_est)

            c_mc_star = scale_optimal_c_mc(k, m_hat_all / (s * s))
            sum_c_mc = float(np.sum(c_mc_star))

            # Deterministic per-replicate i.i.d. MC sample count M_rep (fixed given D_est, D_perp)
            target_t = target_tmc_per_dim * k
            M_req = int(math.ceil((cantelli_mult ** 2) * sum_c_mc / ((ln2 * N_k * target_t) ** 2)))
            M_rep = max(64, min(n_est * n_mc_per_rep, M_req))

            sigma_rep2 = float(sum_c_mc / ((ln2 ** 2) * (N_k ** 2) * M_rep))
            t_mc = float(cantelli_mult * math.sqrt(sigma_rep2))

            cur_chunk = max(1, min(block_chunk, N_k, int(64_000_000 // max(1, n_est * M_rep))))

            rep_sums = torch.zeros(B_mom, device=device, dtype=torch.float64)
            for b0 in range(0, N_k, cur_chunk):
                b1 = min(N_k, b0 + cur_chunk)
                cb = b1 - b0
                Yb = Y_all[b0:b1]          # (cb, n_est, k)
                y_sq_b = y_sq_all[b0:b1]   # (cb, n_est)
                Yb_T = Yb.transpose(1, 2)  # (cb, k, n_est)

                for rep in range(B_mom):
                    idx = torch.randint(0, n_est, (cb, M_rep), generator=gen, device=device)
                    centers = torch.gather(Yb, 1, idx.unsqueeze(-1).expand(-1, -1, k))
                    noise = torch.randn((cb, M_rep, k), generator=gen, device=device, dtype=Yb.dtype) * s
                    Qb = centers + noise
                    q_sq = torch.sum(Qb * Qb, dim=2, keepdim=True)
                    dists2 = torch.clamp(q_sq + y_sq_b.unsqueeze(1) - 2.0 * torch.bmm(Qb, Yb_T), min=0.0)
                    lse = torch.logsumexp(-dists2 * inv_2s2, dim=2)
                    h_chunk_sum = -torch.sum(torch.mean(const_log_phi + lse, dim=1).double()) / ln2
                    rep_sums[rep] += h_chunk_sum

            rep_h = (rep_sums / N_k).cpu().numpy()
            h_mom = float(np.median(rep_h))
            h_lb = h_mom - t_mc - t_md

            grid_stats[(int(k), float(nu2))] = {
                "h_mc": h_mom,
                "t_mc": t_mc,
                "t_md": t_md,
                "h_lb": h_lb,
                "s": s,
                "B_mom": B_mom,
                "M_rep": M_rep,
            }

    return grid_stats


@_no_grad
def run_posterior_mean_attack_gpu(
    X_targets,
    X_shadow,
    gamma: float,
    q: float = 1.0,
    T: int = 1,
    C: float = 0.3,
    seed: int = 42,
) -> dict:
    """
    Informed-adversary posterior-mean attack (Section G.5, Eqs. 38-39 of #33028):
      - Single-step full-batch: (q=1.0, T=1)
      - Multi-step subsampled : (q=0.02, T=100)
    Calibrates sigma so exact Theorem 4.1 leakage equals `gamma` bits.
    """
    _require_torch()
    device = X_targets.device
    sigma = solve_sigma_for_gamma(q=q, T=T, target_gamma=gamma)
    gen = torch.Generator(device=device).manual_seed(seed)

    mean_sh = X_shadow.mean(dim=0, keepdim=True)
    Z_cand = X_shadow - mean_sh
    U_targ = X_targets - mean_sh

    cand_norms = torch.linalg.norm(Z_cand, dim=1, keepdim=True).clamp(min=1e-12)
    C_cand = Z_cand * torch.clamp(C / cand_norms, max=1.0)
    c_sq = torch.sum(C_cand * C_cand, dim=1, keepdim=True).T

    targ_norms = torch.linalg.norm(U_targ, dim=1, keepdim=True).clamp(min=1e-12)
    C_targ = U_targ * torch.clamp(C / targ_norms, max=1.0)

    n_targ, d = U_targ.shape
    n_cand = Z_cand.shape[0]
    denom = 2.0 * (sigma * C) ** 2

    if q >= 1.0 and T == 1:
        noise = torch.randn((n_targ, d), generator=gen, device=device, dtype=C_targ.dtype) * (sigma * C)
        Y = C_targ + noise
        L = (2.0 * (Y @ C_cand.T) - c_sq) / denom
        w = torch.softmax(L.double(), dim=1).to(Z_cand.dtype)
        U_hat = w @ Z_cand
    else:
        log_1mq = math.log(1.0 - q)
        log_q = math.log(q)
        log_lik = torch.zeros((n_targ, n_cand), device=device, dtype=torch.float64)
        for _ in range(T):
            part = (torch.rand((n_targ, 1), generator=gen, device=device) < q).to(C_targ.dtype)
            noise = torch.randn((n_targ, d), generator=gen, device=device, dtype=C_targ.dtype) * (sigma * C)
            Y_t = part * C_targ + noise
            L_t = ((2.0 * (Y_t @ C_cand.T) - c_sq) / denom).double()
            log_lik += torch.logaddexp(torch.full_like(L_t, log_1mq), log_q + L_t)
        w = torch.softmax(log_lik, dim=1).to(Z_cand.dtype)
        U_hat = w @ Z_cand

    sq_errs = torch.sum((U_targ - U_hat) ** 2, dim=1).double().cpu().numpy()
    abs_rmse = float(np.sqrt(np.mean(sq_errs)))
    tr_shadow = float((torch.sum(Z_cand * Z_cand) / max(1, n_cand - 1)).item())
    return {
        "abs_rmse": abs_rmse,
        "rho_emp": float(abs_rmse / math.sqrt(tr_shadow)),
        "se_abs_rmse": float(np.std(np.sqrt(sq_errs)) / math.sqrt(len(sq_errs))),
        "sigma": float(sigma),
    }


# =============================================================================
# 6. SHARED GPU UTILITIES (Vectorized Augmult, Warmup EMA, TF32/cuDNN)
# =============================================================================

def enable_fast_cuda():
    _require_torch()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


@_no_grad
def apply_augmult_gpu(imgs, augmult: int, pad_px: int = 4):
    """
    Fully vectorized GPU random reflect-pad crop + horizontal flip for `augmult`
    independent copies per image (zero Python loop over batch size B).
    Supports arbitrary (B, C, H, W) including CIFAR-10 (32x32) and CelebA (64x64).
    """
    _require_torch()
    if augmult == 1:
        return imgs
    B, C, H, W = imgs.shape
    padded_nhwc = F.pad(imgs, (pad_px, pad_px, pad_px, pad_px), mode="reflect").permute(0, 2, 3, 1).contiguous()
    max_off = 2 * pad_px + 1
    batch_idx = torch.arange(B, device=imgs.device).view(B, 1, 1)
    base_h = torch.arange(H, device=imgs.device).view(1, H, 1)
    base_w = torch.arange(W, device=imgs.device).view(1, 1, W)
    outs = []
    for _ in range(augmult):
        top = torch.randint(0, max_off, (B, 1, 1), device=imgs.device)
        left = torch.randint(0, max_off, (B, 1, 1), device=imgs.device)
        cropped = padded_nhwc[batch_idx, top + base_h, left + base_w].permute(0, 3, 1, 2).contiguous()
        flip = torch.rand(B, device=imgs.device) < 0.5
        if flip.any():
            cropped[flip] = torch.flip(cropped[flip], dims=[3])
        outs.append(cropped)
    return torch.cat(outs, dim=0)


def warmup_ema_update(ema_model, raw_model, step: int, base_decay: float = 0.999):
    """Bias-corrected EMA update (pure post-processing -> 0 extra DP cost)."""
    _require_torch()
    decay = min(base_decay, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for p_ema, p_raw in zip(ema_model.parameters(), raw_model.parameters()):
            p_ema.mul_(decay).add_(p_raw, alpha=1.0 - decay)
