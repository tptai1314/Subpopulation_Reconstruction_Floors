# SRFDP v05 → v06 Artifact Verification Report (`F11 → F05 → F06 + F15/F16/F12`)

- **Target baseline evaluated:** SRFDP v05 (`paper/main.pdf`, 30 pages, 771,128 bytes, SHA-256 `a8645e0719ff1a9fe0235783e38312f9becb1fdc10bc92f40e7006edd5d229df`).
- **Verification script:** [verify_v05_artifacts.py](file:///d:/Documents/NCKH/M10_Subpopulation_Reconstruction_Floors/paper/audit/verify_v05_artifacts.py) (read-only against `src/` and `results/`).
- **Policy compliance:** Zero retraining, zero re-simulation, zero GPU/API usage, zero modification of saved CSV/JSON/NPZ results.

---

## 1. F11 — Provenance, Manifest Hashes, Run Accounting, SD Denominators, EMA & DP Parameters

### 1.1 Manifest & File Integrity
- **GPU CSV manifest (`results/sha256sums.txt`):** **17/17 MATCH** bit-for-bit across Step 2A/2B, Step 3A, Step 3B, and Step 3C.
- **CPU CSVs & JSON caches hashed locally:**
  - `results/step1_tabular/test1_all.csv` (`12,667 B`, SHA-256 `5ba4bb6b8a2b...`)
  - `results/step1_tabular/test2_all.csv` (`24,935 B`, SHA-256 `8ecb65f9dc2e...`)
  - `results/step1_tabular/test2_seeds_all.csv` (`23,829 B`, SHA-256 `4f7a3eda1933...`)
  - `results/step1_tabular/step1_summary.json` (`10,313 B`, SHA-256 `2b9b2dd62722...`)
  - `results/step1_tabular/summary_synthetic.json` (`3,153 B`, SHA-256 `123c1ace361e...`)
  - `results/step1_tabular/summary_acs_race.json` (`2,613 B`, SHA-256 `4dd54ae16d17...`)
  - `results/step1_tabular/summary_acs_race_sex.json` (`2,728 B`, SHA-256 `a53b10e1576b...`)
  - `results/step2_cifar10_pilot/cifar10_audit_cache.json` (`150,482 B`, SHA-256 `8293a3ee833e...`)
  - `results/step2_cifar10_pilot/cifar10_step2b_summary.json` (`7,635 B`, SHA-256 `5c743c7e6952...`)
  - `results/step3b_celeba/celeba_audit_cache.json` (`154,197 B`, SHA-256 `ac1c1b214580...`)

### 1.2 Run Accounting, Test Denominators & SD Conventions
| Batch | Source Script & CSV | Runs / Configs | Exact SD Formula (Verified) | Max Diff vs. CSV |
|---|---|---|---|---:|
| Step 1 Tabular | `src/step1_tabular_benchmark.py` (`test2_all.csv`, `test2_seeds_all.csv`) | `54` configs × `5` seeds = `270` runs | `np.std(vals, ddof=1)` (sample SD, denom $n-1=4$) on unrounded accuracies; exact integer counts out of `400` maj / `400` min / `800` all (`max_err = 0.00e+00`) | `0.00e+00` |
| Step 2B Pilot | `src/step2b_cifar10_dpsgd_pilot.py` (`cifar10_step2b_pareto.csv`) | `16` configs × `1` seed (`2027`) = `16` runs (`63,993.9 s = 17.78 h`) | Single seed; `microbatch=64`, FP32 CE cast, **warmup EMA `0.999`** | exact |
| Step 3A CIFAR-10 | `src/step3a_cifar10_full.py` (`cifar10_step3a_3seed_{raw,summary}.csv`) | `10` configs × `3` seeds `{0,1,2}` (`RNG 2027+s`) = `30` runs (`120,190.7 s = 33.39 h` train) | `np.std(vals, ddof=0)` (population SD, denom $n=3$) on per-seed 2-decimal rounded percentage accuracies; `microbatch=128`, **warmup EMA `0.999`** | `0.0000` |
| Step 3C CelebA | `src/step3c_celeba_dpsgd.py` (`celeba_step3c_*_smiling_{raw,summary}.csv`) | `48` configs × `3` seeds `{0,1,2}` (`RNG 2027+s`) = `144` runs (`42,567.2 s + 36,776.6 s = 22.04 h`) | `np.std(vals, ddof=0)` (population SD, denom $n=3$) on per-seed 2-decimal rounded percentage accuracies; `microbatch=256`, **warmup EMA `0.985`** | `0.0000` |

- **Code-vs-Prose Discrepancy Caught & Fixed in v06 (EMA):** v05 mistakenly described Step 2B as "fixed EMA 0.999" and Step 3A as "warmup EMA 0.99". Code inspection (`src/step2b_cifar10_dpsgd_pilot.py:229`, `src/step3a_cifar10_full.py:258`, `src/m10_core.py:769`, `scripts/run_step3_suite.sh`) confirms **both Step 2B and Step 3A used bias-corrected warmup EMA with base decay `0.999`** (`min(0.999, (1+t)/(10+t))`), differing in seed count (`1` vs `3`), microbatch (`64` vs `128`), and CE precision cast (`logits.float()` vs BF16). Corrected in v06 (`experiments.tex`, `implementation_details.tex`, `app_tab_cifar_pilot.tex`).
- **CIFAR-10 Table 3 (`eps=8, logit-adj, r=0.50`) Integer-Count Proof:**
  - `seed=0`: `48.85%` (`4,885/10,000` = `4,663/8,000` maj `58.2875%` + `222/2,000` min `11.1000%`)
  - `seed=1`: `48.57%` (`4,857/10,000` = `4,666/8,000` maj `58.3250%` + `191/2,000` min `9.5500%`)
  - `seed=2`: `50.31%` (`5,031/10,000` = `4,772/8,000` maj `59.6500%` + `259/2,000` min `12.9500%`)
  - Exact 3-seed mean = `49.2433% → 49.24%`, `ddof=0` SD = `0.7629% → 0.76%`.
- **Disjoint Splits & Identity Disjointness:**
  - `splits_cifar10_seed2027.npz`: `perp=4,000`, `est=17,000`, `targ=1,000`, `train=28,000`, **0 pairwise overlap**.
  - `splits_celeba_attr_minority_seed2027.npz`: image counts `perp=2,000`, `est=6,400`, `targ=400`, `train=160,380`, `test=19,962`, **0 pairwise overlap**; `POP_perp=500 ⊂ perp`, `POP_est=1,600 ⊂ est`; `celeba_audit_cache.json` + `step3bc.log` verify `0` cross-split `celeb_id` overlap (`273+774+50+8,079+1,000 = 10,176` IDs; 1 ID truncated past fixed audit caps).
  - `splits_celeba_male_young_seed2027.npz`: image counts `perp=2,000`, `est=6,400`, `targ=400`, `train=173,324`, `test=19,962`, **0 pairwise overlap**; `POP_perp=499 ⊂ perp` (rounding of proportional slices), `POP_est=1,600 ⊂ est`; `0` cross-split `celeb_id` overlap (`111+351+22+8,693+1,000 = 10,177` IDs).
  - *Note on local raw ID table:* `celeba_64x64_pack.npz` (~2.4 GB) was kept on EC2 / regenerated on demand from `flwrlabs/celeba`, so independent post-hoc re-mapping from image index to `celeb_id` uses the runtime assertion logged in `results/step3b_celeba/step3bc.log` (`[VERIFIED] 0 Identity Overlap`) together with `celeba_audit_cache.json` and the zero image-index overlap directly verified in `splits_celeba_*_seed2027.npz`.
- **Full-Precision DP Calibration & Mechanisms (`src/m10_core.py`):**
  - RDP order grid: `alphas = list(range(2, 65)) + [80, 100, 128, 256]`, Balle et al. (2020) RDP-to-$(\varepsilon,\delta)$ conversion.
  - Tabular (`q0=0.08, T=300, delta=1.22480584e-4`): $\sigma = 1.6559063000, 1.0804209599, 0.7689809116$ ($\varepsilon_{\mathrm{RDP}}=4,8,16$ to `1e-8`).
  - CIFAR-10 (`q0=1024/23800, T=1395, delta=1.53378804e-5`): $\sigma = 1.2544603433, 0.8950016047$ ($\varepsilon_{\mathrm{RDP}}=8,16$ to `1e-8`).
  - CelebA (`q0=1024/24000, T=469, delta=1.51973419e-5`): $\sigma = 1.3268524535, 0.9167171594, 0.6851088014$ ($\varepsilon_{\mathrm{RDP}}=4,8,16$ to `1e-8`).
  - Public normalization constant `exp_batch = sum_i probs[i]` is treated as fixed by design on neighboring datasets; empty Poisson batches still add full Gaussian noise $\mathcal{N}(0,\sigma^2 C^2 I)$; `seed = 2027 + s` is the reproducibility seed for PyTorch/NumPy initialization, augmentation, subsampling, and noise draws (not a private key).
  - LPIPS linearization exactness logged in EC2 runs: `max_err = 1.49e-08` (Step 2A & Step 3B) and `2.98e-08` (Step 3A), all `< 1e-4`.

---

## 2. F05 — Realized Monte Carlo Margins, $t_{\mathrm{MD}}$, Auditing Tax, & 5 Unrounded Pixel Roots

- **Order of operations verified in `src/m10_core.py` (CPU lines 349–373, GPU lines 649–666):**
  1. Centering: $Z_i = U_g(X_i - \hat\mu_g)$ with $\hat\mu_g$ fixed on $D_\perp$, $Y_{i,b} = \sqrt{N_k} Z_{i,b}$, $\hat m_b = n_{\mathrm{est}}^{-1}\sum_i \|Y_{i,b}\|_2^2$, $r_b = \hat m_b / s^2$.
  2. Within each replicate $r \in \{1,\dots,B\}$: average $M_{\mathrm{rep}}$ i.i.d. draws within each block $b$, then average across the $N_k$ blocks; take `np.median` across the $B$ independent replicates (`B=35` for $|\mathcal G|=30$; `B=33` for $|\mathcal G|=24$).
  3. Coefficient validity: $c_b = c_{\mathrm{MC}}^\star(k, r_b) \ge k + 16 r_b \ge k + (2+\ln n_{\mathrm{est}})r_b$ for every audited $n_{\mathrm{est}} \le 1{,}700 \le e^{14}$.
- **Primary Vision Grids (`cifar10_audit_cache.json`, `celeba_audit_cache.json`):**
  - CIFAR-10 (`528` cells = `2 × 11 × 24`, `n_est=1700, B=33`): exact $t_{\mathrm{MD}}=0.547092$ (`max_err=0.00e+00`), `h_lb = h_mc - t_mc - t_md` (`max_err=0.00e+00`), $M_{\mathrm{rep}} \in [64, 1026]$ (cap `3,400`), $t_{\mathrm{MC}}/k \in [0.00895, 0.02000]$ (**0 cells > 0.02**).
  - CelebA (`480` cells = `2 × 2 × 5 × 24`, `n_est=1600, B=33`): exact $t_{\mathrm{MD}}=0.559877$ (`max_err=0.00e+00`), `h_lb = h_mc - t_mc - t_md` (`max_err=0.00e+00`), $M_{\mathrm{rep}} \in [64, 259]$ (cap `3,200`), $t_{\mathrm{MC}}/k \in [0.00894, 0.02000]$ (**0 cells > 0.02**).
- **Tabular Winning Cells (`test1_all.csv`):**
  - Synthetic (`n_est=1500, |G|=30`): $t_{\mathrm{MD}}=0.583030$, winning $t_{\mathrm{MC}}/k \in [0.1093, 0.3565]$.
  - ACS Race (`|G|=30`): $t_{\mathrm{MD}}=0.583030$ (subgroups `n_est=1500`) and $0.583178$ (pooled `n_est=1499`), winning $t_{\mathrm{MC}}/k \in [0.1738, 0.1982]$.
  - ACS Race$\times$Sex (`n_est=1500, |G|=24`, 14 active / 7 zero rows): $t_{\mathrm{MD}}=0.573782$, winning $t_{\mathrm{MC}}/k \in [0.1564, 0.2471]$.
  - *Storage note:* Non-winning tabular cells and small-$n_{\mathrm{est}}=300$ cell grids were not serialized to JSON; only winning margins at matched $n_{\mathrm{est}}$ and final $n_{\mathrm{est}}=300$ floors are stored in `test1_all.csv`.
- **Small-$n_{\mathrm{est}}$ Auditing Tax Curves (`90` CIFAR-10 + `160` CelebA points):**
  - Monotonicity: CIFAR-10 `66 inc, 6 eq@0, 0 dec`; CelebA `120 inc, 8 eq@0, 0 dec`.
  - Exact $t_{\mathrm{MD}}$ (bits/block, $|\mathcal G|=24$): `1.19008` ($n=200$), `0.93433` ($400$), `0.72624` ($800$), `0.62428` ($1200$), `0.55988` ($1600$), `0.54709` ($1700$).
  - Implied winning $t_{\mathrm{MC}} = \mathrm{margin\_bits} - t_{\mathrm{MD}}$ across active ($\widehat\rho_g>0$) points: `[0.2415, 0.4858]` bits/block (CIFAR-10) and `[0.1595, 0.4913]` bits/block (CelebA).
  - *Storage note:* Tax CSVs log winning `margin_bits` without the winning block size $k$ or non-winning cells, so per-coordinate $t_{\mathrm{MC}}/k$ for $n_{\mathrm{est}} < 1600/1700$ is not individually archived.
- **Exact Unrounded Pixel Bisection Roots & Residuals (Recomputed from JSON Caches):**
  - `CIFAR-10 4_deer vs 9_truck`: $\varepsilon=8 \Rightarrow r^\star = 0.7280197352$ (`resid = +1.718e-13`, $d_{\mathrm{pix}}(0.75)=-0.005613$, $d_{\mathrm{lp}}(0.75)=+0.061008$); $\varepsilon=16 \Rightarrow r^\star = 0.8884857714$ (`resid = +8.710e-14`, $d_{\mathrm{pix}}(0.75)=+0.071089$, $d_{\mathrm{lp}}(0.75)=+0.121648$).
  - `CelebA Bald vs No_Accessory`: $\varepsilon=4 \Rightarrow r^\star = 0.7976312865$ (`resid = +2.032e-14`, $d_{\mathrm{pix}}(0.75)=+0.004838$, $d_{\mathrm{lp}}(0.75)=+0.013635$); $\varepsilon=8 \Rightarrow r^\star = 0.9009415572$ (`resid = +1.343e-14`, $d_{\mathrm{pix}}(0.75)=+0.033322$, $d_{\mathrm{lp}}(0.75)=+0.046798$); $\varepsilon=16 \Rightarrow r^\star = 0.9638776008$ (`resid = +1.297e-13`, $d_{\mathrm{pix}}(0.75)=+0.087716$, $d_{\mathrm{lp}}(0.75)=+0.085405$).
  - `CelebA Female_Old vs Female_Young`: already met at $r=1.0000$ across $\varepsilon\in\{4,8,16\}$ (`+0.007912`, `+0.006642`, `+0.003586`).

---

## 3. F06 — Complete Decoder Bounds Across All Batches & ACS Pooled Weights

### 3.1 Complete Non-Overlapping Decoder Verification (`364/364` Above Floor)
| Batch & Source CSV | Rows / Checks | All Above Floor? | Exact Minimum $\mathrm{RMSE} - \underline L_g$ | Attained At |
|---|---:|---|---:|---|
| Tabular Step 1 (`test1_all.csv`) | `45` rows (`9` pooled + `36` decoder) | **36 / 36** | `+0.600219` (`+0.723311` at $\gamma=2$) | `synthetic / MinA_TightScale / gamma=0.5` |
| CIFAR-10 Step 2A Pixel (`cifar10_test1_pixel.csv`) | `44` rows (`4` pooled + `40` decoder) | **40 / 40** | `+692.0891` | `7_horse / gamma=0.5` (`3245.3286 - 2553.2395`) |
| CIFAR-10 Step 2A LPIPS (`cifar10_test1_lpips.csv`) | `44` rows (`4` pooled + `40` decoder) | **40 / 40** | `+0.0751` | `7_horse / gamma=0.5` (`0.4558 - 0.3807`) |
| CIFAR-10 Step 3A (`cifar10_step3a_multistep_attacks.csv`) | `60` cells × `2` channels = `120` | **120 / 120** (`60/60` Atk100 > Atk1) | `+1004.5815` (Pix), `+0.1362` (LPIPS) | `horse / gamma=2.0` |
| CelebA Step 3B (`celeba_test1_*_{pixel,lpips}.csv`) | `80` rows (`16` pooled + `64×2` = `128`) | **128 / 128** (`64/64` Atk100 > Atk1) | `+1950.4602` (Pix), `+0.0517` (LPIPS) | `male_young / Female_Young / gamma=0.5` |

### 3.2 ACS Pooled Population Weights & Sampling Mechanism (`src/step1_tabular_benchmark.py`, `summary_acs_*.json`)
- **Eligible record pool & denominator:** From `203,591` filtered unweighted California 2024 PUMS records, a disjoint `5,000`-row public-standardization slice is removed first (`seed=2027`), leaving `198,591` records. Within this `198,591`-row pool (prior to per-stratum 8,000-row capping), $N_g$ counts all eligible records in each audited stratum $g \in \mathcal H$, yielding total denominator $\sum_{h\in\mathcal H} N_h = 126{,}816$ for both partitions:
  - `acs_race` ($\mathcal H=\{\text{White\_RAC1}, \text{Asian\_RAC6}, \text{Black\_RAC2}\}$): $N_g=(81{,}348,\ 37{,}650,\ 7{,}818)$, $p_g=(0.641465,\ 0.296887,\ 0.061648)$.
  - `acs_race_sex` ($\mathcal H=\{\text{White\_M}, \text{White\_F}, \text{Asian\_M}, \text{Asian\_F}, \text{Black\_M}, \text{Black\_F}\}$): $N_g=(43{,}256,\ 38{,}092,\ 18{,}659,\ 18{,}991,\ 3{,}938,\ 3{,}880)$, $p_g=(0.341093,\ 0.300372,\ 0.147134,\ 0.149752,\ 0.031053,\ 0.030596)$.
- **Pooled construction rule:** From each stratum's disjoint $D_\perp$ (600) and $D_{\mathrm{est}}$ (1,500) splits, take the first $k_{\perp,g}=\max(20,\mathrm{round}(600 p_g))$ and $k_{\mathrm{est},g}=\max(50,\mathrm{round}(1500 p_g))$ rows **without replacement**, stack, shuffle, and trim to at most `600` / `1,500`:
  - `acs_race`: $k_\perp=(385,178,37)\to 600$; $k_{\mathrm{est}}=(962,445,92)\to \mathbf{1{,}499}$ (realized pooled $n_{\mathrm{est}}=1{,}499$; subgroup $n_{\mathrm{est}}=1{,}500$).
  - `acs_race_sex`: $k_\perp=(205,180,88,90,20,20)\to 603$ trimmed to `600`; $k_{\mathrm{est}}=(512,451,221,225,50,50)\to 1{,}509$ trimmed to `1,500`.

---

## 4. Local P2 Items Verified & Resolved in v06 (`F15`, `F16`, `F12`)

- **F15 (SE naming):** Confirmed in `src/m10_core.py` (lines 405, 728): CSV column `se_abs_rmse` / `atk_se_abs` computes `np.std(np.sqrt(sq_errs), ddof=0) / sqrt(n_targ)` — i.e., standard error of the mean per-target Euclidean error norm $\|u_i-\hat u_i\|_2$, not a delta-method SE of RMSE. Fixed in Table 13, §6.1, and Appendix C so all three locations match the code verbatim.
- **F16 (`Bald, ε=4, r=0.30` rounding):** Exact unrounded value from `celeba_audit_cache.json` is $\widehat\rho_g = 0.7384702169$ (`3dp = 0.738`, `4dp = 0.7385`), $\underline L_g = 5788.7440$, $\widehat S_g = 7838.8321$. Table 5 previously formatted the 4-decimal CSV column (`0.7385`) to 3 decimals (`0.739`), causing double rounding. Fixed `build_m10_figures_and_tables.py` so Table 5 prints 4 decimals (`0.6994 / 0.7385`), matching Table 12 digit-for-digit with zero double rounding.
- **F12 (CIFAR-10 data-use phrasing):** Clarified in Appendix C that CIFAR-10 is distributed with its technical report (Krizhevsky, 2009) without a separate upstream SPDX license file, and no images are redistributed.
