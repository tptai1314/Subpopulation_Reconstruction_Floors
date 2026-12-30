# M10 Project Handoff & Progress Log (Agent Context)

**Last updated:** 2026-12-30 (02:05 VN — ALL GPU EXPERIMENTS 100% COMPLETE; 144/144 CelebA + 30/30 CIFAR-10 + 16/16 Pilot; Ready to Stop/Terminate EC2)  
**Project ID:** M10 — *Subpopulation Reconstruction Floors under Differential Privacy*  
**Decision Status:** **FULL GO** (selected over R01 *Girsanov Smoothing Certificates* after Go/No-Go probing)  
**Target Venue:** NeurIPS 2027 (approx. May 2027, 8-page body + appendix; backup: ICML 2028)

---

## 1. Core Thesis, Anchor Paper & Architectural Decisions

### Anchor Paper & Novelty Boundary
- **Primary Technical Anchor (`#33028`):** *From Pixels to Privacy-Sensitive Features: An Information-Theoretic Framework for Reconstruction Bounds* (ICLR 2027 under review, mean rating 3.67).
  - Derives a priori expected-distortion lower bounds for DP-SGD by combining per-sample CMI leakage $\gamma$ (Theorem 4.1, PRV KL integral), Hadamard orthogonal block tightening (Corollary 3.7), and finite-sample Goldfeld plug-in entropy LCB (Proposition 5.1).
  - Explicitly notes in Section 7 (Limitations & Future Work) that its guarantee is population-average only and does not bound subpopulations; Appendix H leaves open per-record/per-group $\gamma_i$.
- **Secondary Context Papers Audited:**
  - `#30670` (*Universal Privacy Is All-or-Nothing*): Background context only (Blackwell order, not DP-SGD reconstruction).
  - `#23220` (*TASKLEAK — World Action Models*): Not technically related; at most a minor Related Work citation.

### Key Design Refinements Locked in Test 0
1. **Metric Alignment:** Use squared Euclidean error after admissible map $\Psi$ (**Pixel MSE** and **LPIPS AlexNet $64\times 64$**) rather than SSIM, so Hadamard orthogonal rotation preserves squared error and dither $ks^2$ subtracts exactly.
2. **Attack Alignment:** Use the informed-adversary posterior-mean reconstruction attack from `#33028` Section G.5 (Hayes et al., 2023 + Schwethelm et al., 2024 linear gradient-release model), evaluated under both single-step $(q=1, T=1)$ and multi-step subsampled $(q=0.02, T=100)$ schedules at matched $\gamma$ bits.
3. **Strict Data Disjointness (Req 1–11 & Req 6):** $D_\perp$ (calibrates $\mu, \mathrm{tr}\,\hat{\Sigma}, U$), $D_{\text{est}}$ (entropy LCB), $D_{\text{targets}}$ (attack eval), $D_{\text{train}}$ (DP-SGD training), and $D_{\text{test}}$ (utility eval) are strictly disjoint whenever the bound informs the sampling schedule $q_g$.
4. **Core Narrative (4 Pillars):**
   - **Empirical Counterexample:** Real attacks on minority subpopulations breach the population-average certified floor while subgroup-conditioned floors hold with 0 violations.
   - **Three-Way Disparity Decomposition:** Cleanly separates (i) *Prior Scale* ($\mathrm{tr}\,\Sigma_g$), (ii) *Prior Geometry / Low-Rank Concentration* ($\rho^*_g$), and (iii) *Small-Group Auditing Tax* ($t_{\text{MD}}(n_{\text{est}})$).
   - **Representation-Dependent Vulnerability:** Vulnerability rankings reverse between Pixel space and perceptual LPIPS space (e.g., CIFAR-10 `1_automobile`).
   - **Prior-Ceiling Impossibility + Zero-DP-Cost Equalisation:** Proves absolute floor equalisation is impossible when $\sqrt{\mathrm{tr}\,\Sigma_g} < L^{\text{abs}}_{g'}$, proves exact relative equalisation is feasible via 1D bisection on $q_g \in [0, q_0)$ with zero extra DP cost, and resolves CNN utility collapse using **Group-Aware Subsampling + Logit-Adjusted DP-SGD**.

---

## 2. Completed Milestones & Verified Numbers

### Milestone A — Go/No-Go Probe on Synthetic Data ($d=16$, Known Priors)
- **Report:** `M10_Go_NoGo_Synthetic_Report.pdf` (also merged in `M10_Go_NoGo_Full_Report.pdf`)
- **Setup:** $n_\perp=600$, $n_{\text{est}}(\text{matched})=1500$, $n_{\text{est}}(\text{small})=300$, $n_{\text{targets}}=100$, $|\mathcal{G}|=30$, $B_{\text{MoM}}=35$. Runtime: `458.3s` on CPU.
- **Groups:** `Maj_Isotropic` ($\text{RMSE}_{\text{pr}}=3.992$), `MinA_TightScale` ($1.993$), `MinB_LowRank` ($2.492$).
- **Key Verified Findings (3/3 Gates PASS):**
  - **Gate 1A (Matched-$n_{\text{est}}$ Disparity @ $\gamma=2.0$):** `55.3%` (`MinB_LowRank` `Abs_LB=0.916` vs. `POPULATION` `2.049`).
  - **Gate 1B (Attack Soundness):** **0 violations** across all groups and $\gamma \in \{0.5, 2.0, 5.0\}$.
  - **Empirical Counterexample (Breaching Population Floor):**
    - At $\gamma=0.50$: `POPULATION Abs_LB = 2.530`, breached by `MinA` (`Atk_Abs = 1.958`) and `MinB` (`Atk_Abs = 2.390`).
    - At $\gamma=2.00$: `POPULATION Abs_LB = 2.049`, breached by `MinA` (`Atk_Abs = 1.849`).
  - **Three-Way Separation:** `MinA` shows pure *prior scale* ($\rho^*_{\text{LB}} = 0.568 \approx 0.564$ of majority); `MinB` shows *prior geometry* ($\rho^*_{\text{LB}}$ drops `0.564 -> 0.368`, `Atk_rho` drops `0.907 -> 0.807` @ $\gamma=2.0$); *Auditing Tax* (`1500 -> 300`) drops $\rho^*_{\text{LB}}$ by `0.104–0.299` and zeroes floors at $\gamma=5.0$.
  - **Test 2 (Prior-Ceiling + Pareto @ $\varepsilon \le 8.0$, `Maj_Isotropic` vs. `MinB_LowRank`):**
    - Minority prior ceiling at $\gamma=0$: `Abs_LB = 1.583 < 2.363` (majority baseline) $\Rightarrow$ **Prior-Ceiling Regime confirmed**.
    - Relative equalisation attained at `q_mult = 0.30`: $\rho^*_{\min}$ rises `0.393 -> 0.609` (exceeds majority `0.592`), `Abs_min` increases `+55%` (`0.980 -> 1.516`), while `Acc_Min` drops only `0.50pp` (`92.67% -> 92.17%`).
  - **Technical Discovery:** `#33028`'s single-shot Cantelli margin collapsed to `0.000` on low-dim/small groups. Upgrading to **Scale-Invariant $c_{\text{MC}}^*(k, r_b)$ + Exact Binomial Median-of-Means** restored tight, non-vacuous finite-sample floors (11.4× MC cost reduction at $|\mathcal{G}|=30, B=35$).

---

### Milestone B — Step 1 Theory Lock-in (`Step1_Section4_Theory.pdf`)
Status: **LOCKED & VERIFIED** (ready for Section 4 & Appendix):
1. **Lemma 1 (Shared DP Ceiling & Monotone Group Leakage):** Proves shared $(\varepsilon(\max_h q_h, \sigma, T, \delta), \delta)$-DP under heterogeneous Poisson subsampling and strict monotonicity of $q_g \mapsto \gamma_g(q_g, \sigma, T)$ via $h''(q) = \mathbb{E}_Q[(L-1)^2/r_q] > 0$. *(Minor notation fix pending for LaTeX: add subscript $i$ to write $I(X_i; \theta_{0:T} \mid X_{-i}, G_i = g)$.)*
2. **Theorem 1 (Prior-Ceiling Impossibility & Exact Relative Equalisation):**
   - Part 1: Fundamental Prior-Ceiling Impossibility ($\sqrt{\mathrm{tr}\,\Sigma_g} < L^{\text{abs}}_{g'}(\gamma_{g'})$).
   - Part 2: Certified Prior-Ceiling Impossibility ($\sup_{q_g \in [0,1]} \underline{L}^{\text{abs}}_g = \underline{L}^{\text{abs}}_g(0)$).
   - Part 3: Necessary & Sufficient Condition ($\underline{\rho}^*_g(0) \ge \underline{\rho}^*_{g'}(\gamma_{g'}(q_0))$) for exact zero-DP-cost relative equalisation via 1D bisection on $[0, q_0)$.
3. **Proposition 1 (Scale-Invariant Median-of-Means Entropy LCB):**
   - Optimal AM-GM scale-invariant variance constant: $c_{\text{MC}}^*(k, r_b) = 9k + 16r_b + 33\sqrt{kr_b} + 4\sqrt{6}k^{1/4}r_b^{3/4}$.
   - Exact binomial tail $\Pr[\mathrm{Bin}(B, 1/4) \ge (B+1)/2] \le \alpha_1 / |\mathcal{G}_{\text{grid}}|$ ($B=35$ for $|\mathcal{G}|=30$, $B=33$ for $|\mathcal{G}|=24$, $B=37$ for $|\mathcal{G}| \in \{36, 48\}$).
   - Isolates irreducible finite-sample **Auditing Tax** cleanly to $t_{\text{MD}}(n_{\text{est}}) = \tilde{O}(n_{\text{est}}^{-1/2})$.

---

### Milestone C — Step 1 Standardized Tabular Benchmark (ACSIncome California 2024)
- **Script:** `m10_step1_acs_standardized.py --csv psam_p06.csv` (`393,725` records, `RELSHIPP -> RELP`, runtime `961.1s`).
- **Report:** `M10_Step1_ACS2024_Report.pdf`
- **Artifacts Saved (`results_step1/`):**
  - `acs_test1_race.csv`, `acs_test2_race.csv`
  - `acs_test1_race_sex.csv`, `acs_test2_race_sex.csv`
  - `acs_step1_summary.json`
- **Key Verified Findings:**
  1. **`race` partition (`drop=['RAC1P']`, $d=9, m=16$, `White_RAC1`, `Asian_RAC6`, `Black_RAC2`):**
     - **0 violations** across all groups and $\gamma \in \{0.5, 2.0, 5.0\}$.
     - Confirms **"rarity $\neq$ lower floor"**: `Black_RAC2` (rarer) has highest $\text{RMSE}_{\text{pr}}=3.020$ and highest floor; `Asian_RAC6` has lowest floor (`0.987`, `-8.5%` @ $\gamma=2.0$; `0.178`, `-40.5%` @ $\gamma=5.0$) and lowest attack error at every $\gamma$.
     - **Test 2 (`White_RAC1` vs. `Asian_RAC6`, 5 seeds, $\varepsilon \in \{4, 8, 16\}$):** `q_mult=0.75` equalises and exceeds majority floor at all $\varepsilon$ (at $\varepsilon=16.0$, `Min Abs` jumps 2.4× from `0.345 -> 0.829` vs. Maj `0.408`), with `Acc_Min` shifting by only $\pm 0.05\text{pp}$.
  2. **`race_sex` intersectional partition (`drop=['RAC1P', 'SEX']`, $d=8, m=8$, 0% padding, 6 groups, $B_{\text{MoM}}=33$):**
     - **0 violations** across all 18 $(\gamma, g)$ pairs.
     - Female subgroups have consistently lower $\text{RMSE}_{\text{pr}}$ across all 3 races (`White_F 2.520`, `Asian_F 2.608`, `Black_F 2.620`); `Asian_M` has sharpest prior geometry ($\rho^*_{\text{LB}}=0.309$ @ $\gamma=2.0$) and lowest `Abs_LB = 0.860` (`-13.7%` vs. `Black_M = 0.996`).
     - **Test 2 (`White_M` vs. `Asian_M`, 5 seeds) — Zero-Floor Rescue at $\varepsilon=16.0$:** Under uniform sampling (`q_mult=1.0`), `White_M` keeps a positive floor (`0.139`, $\rho^*=0.050$) while `Asian_M` collapses to `0.000`. Lowering `q_mult=0.75` rescues `Asian_M` to `0.716` ($\rho^*=0.257$) while `Acc_Min` rises slightly (`81.75% -> 81.85%`).

---

### Milestone D — Step 2 CIFAR-10 1-Seed GPU Pilot (EC2 NVIDIA L4 24 GB)
- **Package:** `m10_step2_cifar10_pilot.zip` (`m10_core.py`, `step2a_cifar10_audit.py`, `step2b_cifar10_dpsgd_pilot.py`)
- **Report:** `M10_Step2_CIFAR10_Interim_Report.pdf`
- **Setup:** Strict Req 6 disjoint splits ($D_\perp=400$, $D_{\text{est}}=1700$ [small tax $400$], $D_{\text{targ}}=100$, $D_{\text{train}}=2800$/class; official $D_{\text{test}}=1000$/class). WRN-16-4 GroupNorm + Opacus + `augmult=4` + `BF16/TF32` + Warmup EMA, 60 epochs ($T=1395$).
- **Step 2A (100% Complete, 32 min):**
  - Artifacts: `results_step2/splits_cifar10_seed2027.npz`, `cifar10_audit_cache.json`, `cifar10_test1_pixel.csv`, `cifar10_test1_lpips.csv`.
  - Audited all 10 classes on **Pixel** ($m=3072 = H_{12}\otimes H_{64}\otimes H_4$, 0% padding) and **LPIPS** ($m=32768$, AlexNet exactness verified to $1.49\times 10^{-8}$). **0 violations across all 80 tests (40 Pixel + 40 LPIPS).**
  - Lowest Pixel floors: `4_deer` (`-18.3%` @ $\gamma=2.0$, `-19.4%` @ $\gamma=5.0, 8.0$) and `6_frog` (`-14.6%`). Highest Pixel floors: `1_automobile` and `9_truck`.
  - **Representation-Dependent Vulnerability:** `1_automobile` is the safest class in Pixel space (`2218.0` @ $\gamma=2.0$, `+8.4%` above POP), but falls to the most vulnerable tier in perceptual LPIPS space (lowest $\rho^*=0.447$ at $\gamma=5.0$, `Abs=0.2128` just above `6_frog`).
  - **Auditing Tax Wipeout:** Reducing $n_{\text{est}}: 1700 \to 400$ completely zeroes out certified floors for all 10 classes at $\gamma=8.0$ on both Pixel and LPIPS.
- **Step 2B (100% Complete — 16/16 branches, 17.78h GPU):**
  - Artifacts: `results_step2/cifar10_step2b_pareto.csv`, `cifar10_step2b_summary.json`, `step2_pilot.log`.
  - Minority setup: 4:1 imbalance on 2 lowest-floor classes (`4_deer`, `6_frog`: 700/class vs. 2800/class).
  - Reference majority (`9_truck`): $\varepsilon=8.0 \Rightarrow$ `Pix_rho*=0.650`, `LPIPS_rho*=0.709`; $\varepsilon=16.0 \Rightarrow$ `Pix_rho*=0.447`, `LPIPS_rho*=0.532`.
  - **Collapse of `plain`:** Lowering `q_mult` (`1.0 -> 0.50 -> 0.30`) collapses raw `Acc_Min` toward 0% (`8.25% -> 0.45% -> 0.20%` @ $\varepsilon=8.0$; `12.55% -> 0.05% -> 0.30%` @ $\varepsilon=16.0$).
  - **Strict Pareto Dominance of `reweight` (Logit-Adjusted DP-SGD, Menon et al. ICLR 2021, 0 extra DP cost) at BOTH $\varepsilon=8.0$ & $\varepsilon=16.0$:**
    - At $\varepsilon=8.0$: `reweight (q=0.75)` beats `plain (q=1.0)` on all 4 metrics simultaneously (`Pix_rho* 0.644 > 0.585`, `LPIPS_rho* 0.770 > 0.708`, `Acc_Min 19.15% > 8.25%` / `+LA 27.55% > 20.10%`, `Acc_All 49.75% > 49.07%`). `reweight (q=0.50)` surpasses majority floors on both Pixel (`0.699 > 0.650`) and LPIPS (`0.823 > 0.709`) while keeping `Acc_Min` (`11.55%` / `+LA 23.15%`) above `plain (q=1.0)`.
    - At $\varepsilon=16.0$: `reweight (q=0.75)` again beats `plain (q=1.0)` on all 4 metrics simultaneously (`Pix_rho* 0.518 > 0.447` Maj, `LPIPS_rho* 0.653 > 0.532` Maj, `Acc_All 55.19% > 54.32%`, `Acc_Min 20.65% > 12.55%` / `+LA 29.80% > 24.50%`); `reweight (q=0.30)` keeps `Acc_Min 6.45%` (`+LA 19.40%`) vs. `plain 0.30%` (`+LA 9.65%`).
  - **Locked Method for Step 3:** **Group-Aware Subsampling + Logit-Adjusted DP-SGD (`reweight`)**.

---

### Milestone E — Step 3A CIFAR-10 Full 3-Seed + Ablations (100% Complete, Gate 2 PASS)
- **Scripts (merged & fixed into repo):** `m10_core.py` (unified CPU + GPU engine, `weights_only=False` LPIPS compat, adaptive `M_rep` GPU MoM, vectorized `apply_augmult_gpu`, Theorem 1(3) bisection, multi-step attack), `step3a_cifar10_full.py` (audit-only LPIPS extraction, pre-`GradSampleModule` EMA deepcopy, CSV auto-resume, `microbatch=128`).
- **Artifacts Saved (`results_step3a_cifar10/`, 33.39h DP-SGD + 0.28h ablations):**
  - `cifar10_step3a_auditing_tax_curve.csv` (90 rows: `n_est in {200, 400, 800, 1200, 1700}`, Pixel & LPIPS, **100% monotonic / `non_monotonic = 0`**).
  - `cifar10_step3a_multistep_attacks.csv` (60 checks: 10 classes × 3 $\gamma$ × Pixel/LPIPS, **0 violations** on both `(q=1, T=1)` and `(q=0.02, T=100)`).
  - `cifar10_step3a_3seed_raw.csv` (30 runs) & `cifar10_step3a_3seed_summary.csv` (10 configs × `n_seeds = 3`).
- **Key Verified 3-Seed Findings:**
  - Theorem 1(3) exact Pixel relative equalisation bisection: $q^\star/q_0 = 0.728$ ($\varepsilon=8.0$), $q^\star/q_0 = 0.888$ ($\varepsilon=16.0$).
  - **Strict Pareto Dominance confirmed across 3 seeds at BOTH $\varepsilon=8.0$ and $\varepsilon=16.0$:**
    - $\varepsilon=8.0$: `plain (q=1.0)` `49.89 ± 0.33%` (`Min 10.30 ± 2.08%`) vs. `reweight (q=1.0)` `52.75 ± 0.32%` (`Min 23.53 ± 1.44%`), **`reweight (q=0.75)` `50.52 ± 1.00%` (`Min 20.22 ± 2.46%`, `+9.92pp` vs `plain`, `-3.31pp` vs `rew(1.0)`)**, `reweight (q=0.50)` `49.24 ± 0.76%` (`Min 11.20 ± 1.39%`, exceeds Maj on both Pixel & LPIPS).
    - $\varepsilon=16.0$: `plain (q=1.0)` `54.82 ± 0.38%` (`Min 15.80 ± 1.00%`) vs. `reweight (q=1.0)` `56.40 ± 0.21%` (`Min 25.77 ± 1.85%`), **`reweight (q=0.75)` `55.10 ± 0.47%` (`Min 20.80 ± 0.74%`, `+5.00pp` vs `plain`, `-4.97pp` vs `rew(1.0)`, beats Maj on both Pixel `0.5185 > 0.4474` and LPIPS `0.6534 > 0.5317`)**.

---

### Milestone F — Step 3B CelebA 64×64 Identity-Disjoint Audit (100% Complete, Gate 3B PASS)
- **Script:** `step3b_celeba_audit.py` (fixed over zip: loads full official `train + valid + test = 202,599` images from HuggingFace `flwrlabs/celeba` including `celeb_id` & `Smiling`; enforces **100% celebrity identity-disjoint splitting** with hard assertions across all 5 roles `{perp, est, targ, train, test}`; adds smooth Auditing Tax curve).
- **Artifacts Saved (`results_step3b_celeba/`, 0.68h GPU):**
  - `celeba_audit_cache.json`, `splits_celeba_attr_minority_seed2027.npz`, `splits_celeba_male_young_seed2027.npz`
  - `celeba_test1_attr_minority_pixel.csv`, `celeba_test1_attr_minority_lpips.csv`, `celeba_step3b_auditing_tax_attr_minority.csv`
  - `celeba_test1_male_young_pixel.csv`, `celeba_test1_male_young_lpips.csv`, `celeba_step3b_auditing_tax_male_young.csv`
- **Key Verified Findings (`n_perp=500, n_est=1600, n_targ=100`, 0 identity overlap across all 10,176 `celeb_id`s, 0 violations across all single/multi-step attacks):**
  - **`attr_minority` (`No_Accessory`, `Eyeglasses`, `Wearing_Hat`, `Bald`):** **`Bald`** has the lowest floor on Pixel (`Abs_LB = 4200.1`, `rho* = 0.5358` < `POP 0.5603` @ $\gamma=2.0$) and lowest relative floor on LPIPS (`rho* = 0.6518`), despite having higher `RMSE_pr` (`7838.8`) than `No_Accessory` (`7760.7`) $\Rightarrow$ pure **prior-geometry** disparity. **Pixel vs. LPIPS reversal:** `No_Accessory` has the lowest absolute LPIPS floor (`0.2538 < Bald 0.2658`).
  - **`male_young` (2×2 intersectional):** **`Female_Old`** has the lowest absolute floor on both Pixel (`4076.2`, `-6.5%` vs. `POP 4361.5`) and LPIPS (`0.2443`, `-4.4%` vs. `POP 0.2556`) driven by tighter prior scale (`RMSE_pr = 7136.8`), while its relative floor `rho*` (`0.5712` / `0.6662`) is the highest $\Rightarrow$ pure **prior-scale** disparity.
  - Both partitions have `prior_ceiling_pix = False` across $\varepsilon \in \{4, 8, 16\}$.

---

### Milestone G — Step 3C CelebA 64×64 3-Seed ResNet-18-GN-W32 (144/144 Complete — Full `plain` vs. `reweight` Pareto, Gate 3C PASS)
- **Critical Scientific Fixes Applied Over Raw Zip:**
  1. Switched binary classification label to **`Smiling`** (balanced across all subgroups; guards against predicting `Male` on `male_young`).
  2. Discovered & proved mathematically/empirically that for binary ($K=2$) DP-SGD, per-example gradients lie on a 1D ray so both scalar loss weights and logit shifts are canceled when $\|g_i\|_2 \ge C$; tested **Asymmetric Group Clipping** ($C_{\min} = C$, $C_{\text{maj}} = \beta C \le C$, 0 extra DP cost) side-by-side against **Pure Group-Aware Subsampling (`plain`, $C_{\text{maj}} = C$)**.
  3. Used `ResNet-18-GN-W32` (stride-2 stem, `2.80M` params, 0 BatchNorm, 0 inplace ReLU, 15-step linear LR warmup, `20 epochs, T=469, batch=1024, augmult=2, n=24,000`) for 4× lower DP noise variance and ~7–10 min/run speed.
- **Artifacts Saved (`results_step3c_celeba/`, 144 total runs):**
  - `celeba_step3c_attr_minority_smiling_raw.csv` & `_summary.csv` (72/72 runs, 24 configs × 3 seeds)
  - `celeba_step3c_male_young_smiling_raw.csv` & `_summary.csv` (72/72 runs, 24 configs × 3 seeds)
- **Key Verified Findings (Complete 144-Run `plain` vs. `reweight` Ablation — Symmetric Methodology Result):**
  - **`plain (C_maj=1.0)` strictly dominates `reweight (C_maj<1.0)` at every `q_mult < 1` on `Smiling`:** Because majority and minority share the same facial smile features, shrinking $C_{\text{maj}} \to 0.56$ degrades shared representation SNR at low $\varepsilon$, whereas pure Group-Aware Subsampling (`plain`) leverages shared-feature transfer from the majority to equalise floors at near-zero utility cost!
  - `attr_minority` (`Bald`): at $\varepsilon=16.0, q=0.75$, `plain` reaches **`Acc_All = 88.07 ± 0.30%`** (> `q=1.0` `88.04%`) and **`Acc_Min = 83.37 ± 1.16%`** (**+0.86pp** > `q=1.0` `82.51%`) while beating majority on BOTH Pixel (`0.544 > 0.456`) and LPIPS (`0.659 > 0.573`). At $\varepsilon=8.0, q=0.75$, `Acc_Min` drops only `-0.08pp` (`80.22% -> 80.14%`). At $\varepsilon=4.0, q=0.30$, `plain` achieves `Acc_Min = 75.10%` (**+15.92pp** over `reweight 59.18%`).
  - `male_young` (`Female_Old`): at $\varepsilon=16.0, q=0.75$, `plain` keeps `Acc_All = 87.77%` (`-0.35pp`) and `Acc_Min = 88.24%` (`-0.38pp`) while lifting `Female_Old` absolute floor `+24.6%` (`3315.7 -> 4131.6 > Maj 3515.2`); at $\varepsilon=8.0, q=0.75$, `Min_Bal` rises `+1.08pp` (`84.11% -> 85.19%`); at $\varepsilon=4.0, q=0.50$, `plain` beats `reweight` by **+13.30pp** (`82.89%` vs. `69.59%`).

---

### Milestone H — Stage 4 Verification & Reports (100% Finalized)
- **SHA-256 Audit:** `results_sha256sums.txt` — all **17/17** GPU CSVs matched bit-for-bit EC2 $\leftrightarrow$ Local (`0 NaNs`, `0 violations`).
- **Generated Reports:**
  - `M10_Step3_Full_Report.pdf` & `M10_Step3_Full_Report.md` (6-page Stage 0–4 complete GPU report with full 144-run CelebA `plain` vs. `reweight`).
  - `M10_All_Experimental_Data_Report.pdf` (11-page master compendium compiling EVERY table across Steps 1, 2, and 3 directly from 20 core CSVs).

---

## 3. Execution Status & Remaining Work

### EC2 Execution Checklist
- [x] **Stage 0:** Step 2B completed 16/16 (`cifar10_step2b_pareto.csv`), pulled & SHA-256 verified.
- [x] **Stage 1:** Fixed Step 3 suite deployed to `m10_step3/` (all 6 raw-zip bugs patched), `cifar_smoke` & `celeba_smoke` PASS (`LPIPS max_err=1.49e-8`).
- [x] **Stage 2 (Step 3A — 33.67h on L4):** Full 30/30 3-seed CIFAR-10 + monotonic Tax Curve + 0-violation Multi-step Attacks — **Gate 2 PASS**.
- [x] **Stage 3 (Step 3B & 3C):** Identity-disjoint 202,599-image CelebA Audit (**Gate 3B PASS**) + full **144/144** 3-seed ResNet-18-GN-W32 `Smiling` (`plain` vs. `reweight`, **Gate 3C PASS**).
- [x] **Stage 4:** 17/17 CSV `sha256sum` bit-for-bit verified; `M10_Step3_Full_Report.pdf/.md` and `M10_All_Experimental_Data_Report.pdf` compiled cleanly with zero warnings.
- [x] **Rank-A* Polish (`m10_step3c_plain`):** All 54 additional `plain (C_maj=1.0)` CelebA runs complete, pulled, SHA-256 matched, and merged into both final PDFs — **EC2 READY FOR SHUTDOWN**.

### Remaining Work After EC2 Shutdown (Step 4 — CPU Only)
- [ ] Generate all publication figures directly from CSVs (Figure 1: Population breach vs. Subgroup floor; Auditing Tax curves; Pixel vs. LPIPS rank-reversal; Pareto trade-off curves across ACS, CIFAR-10, CelebA `plain` vs. `reweight`).
- [ ] Draft 8-page NeurIPS 2027 manuscript + full Appendix proofs & reproducibility bundle (commit final Step 3 code & results to GitHub).

---

## 4. Guardrails & Known Minor Fixes to Enforce
1. **Strict Evidence Integrity:** Read all reported tables directly from CSV/JSON outputs; never manually retype or fabricate numbers.
2. **Dual Baseline Reporting:** Always compare `reweight (q<1)` against BOTH `plain (q=1.0)` (Strict Pareto Dominance) and `reweight (q=1.0)` (true marginal accuracy cost of floor equalisation).
3. **Zero-DP-Cost Prior Accounting:** In Logit-Adjusted DP-SGD, class priors $\pi_y$ must come strictly from public ratios or held-out $D_\perp$ (never raw $D_{\text{train}}$ counts) and avoid double-counting base imbalance in post-hoc logit adjustment.
4. **Minor Typos Noted in Earlier Interim PDFs (fix when generating final LaTeX):**
   - `Step1_Section4_Theory.pdf`: Add index $i$ in Lemma 1 ($I(X_i; \theta_{0:T} \mid X_{-i}, G_i = g)$).
   - `M10_Step1_ACS2024_Report.pdf`: Page 2 wrote `186` pairs (actual: `18` pairs); Page 3 wrote `\$2.05%` (actual: `82.05%` in CSV).
   - `M10_Step2_CIFAR10_Interim_Report.pdf`: Section 1.2 wrote `8.25% -> 0.45% -> 0.45%` (actual in Table 1.1: `8.25% -> 0.45% -> 0.20%`).
   - Note that slight $>1.0$ values in LPIPS `Atk_rho` at $\gamma=8.0$ (e.g., `1.007`) are normal finite-sample variance over 100 targets when posterior mean approaches prior mean; include `SE` footnote.
