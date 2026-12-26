# Subpopulation Reconstruction Floors under DP

Unified research codebase for **Subpopulation Reconstruction Floors under DP: When a Population Guarantee Hides a Predictable Group** (Anchor #33028 + M10 Section 4 Theory).

## Unified Architecture (Single Source of Truth)

All privacy accounting, scale-invariant MC variance bounds, Median-of-Means (MoM) finite-sample LCBs, and floor evaluations share one core module:

- **`m10_core.py`** — Unified CPU & GPU library:
  - **Shared / CPU (`numpy`, `scipy`, no PyTorch required):** Exact PRV CMI leakage (`prv_kl_bits`, `gamma_bits`), Poisson-Gaussian RDP accountant (`compute_eps_rdp`, `calibrate_sigma_for_eps`), scale-optimal `scale_optimal_c_mc` ($c_{\mathrm{MC}}^\star$), exact Binomial `select_mom_blocks`, `eval_floor_from_grid`, CPU Hadamard + MoM LCB (`precompute_entropy_grid_mom_cpu`), and CPU posterior-mean attack.
  - **GPU Vision (`torch`, lazy import):** Exact Kronecker Hadamard rotations (`H_3072 = H_12 x H_64 x H_4`, `H_12288 = H_12 x H_64 x H_16`, `H_32768 = H_64 x H_64 x H_8`), verified `ExactLPIPSFeatureExtractor` ($\|\Psi_{\mathrm{LPIPS}}(x)-\Psi_{\mathrm{LPIPS}}(y)\|^2 = \mathrm{LPIPS}(x,y)$), GPU-batched MoM LCB, and GPU posterior-mean attack.
- **`run_m10.py`** — Unified CLI launcher (`step1`, `step1-acs`, `step2`).

---

## Step 1 (Completed — CPU Tabular Benchmarks & Section 4 Theory)

- **`step1_tabular_benchmark.py`**: Strict Req 1–11 & Req 6 disjoint splits across Synthetic ($d=16$), ACSIncome-CA 2024 `race` ($d=9$, dropping `RAC1P`), and `race_sex` ($d=8, m=8$, dropping `RAC1P` & `SEX`), sweeping $\varepsilon \in \{4, 8, 16\}$ over 5 seeds. Outputs in `results/step1_tabular/`.
- **`m10_step1_acs_standardized.py`**: Standardized ACSIncome-CA 2024 runner (`race` + `race_sex`), importing core primitives from `m10_core.py`. Outputs in `results_step1/`.
- **`paper/sections/section4_theory_step1.tex`**: Complete proofs for Lemma 1 (group leakage under a shared DP accountant), Theorem 1 (Prior-Ceiling impossibility & zero-DP-cost relative equalisation), and Proposition 1 (scale-invariant $c_{\mathrm{MC}}^\star$ + MoM LCB).
- **Latest Step 1 Report:** `M10_Step1_ACS2024_Report.pdf`.

```bash
pip install numpy scipy scikit-learn pandas folktables
# Place psam_p06.csv at data/2018/1-Year/psam_p06.csv (excluded from Git via .gitignore)
python run_m10.py step1 --dataset all
python run_m10.py step1-acs --csv psam_p06.csv
```

---

## Step 2 (Ready for EC2 GPU A10G / L4 24GB — CIFAR-10 1-Seed Pilot)

- **`step2a_cifar10_audit.py`**: Req 6 disjoint splits (`D_perp=400`, `D_est=1700/400`, `D_targ=100`, `D_train=2800`/class, `D_test=1000`/class), auditing all 10 CIFAR-10 classes in Pixel + LPIPS spaces, measuring Auditing Tax, verifying 0 attack violations, and selecting the 2 lowest-floor classes.
- **`step2b_cifar10_dpsgd_pilot.py`**: WideResNet-16-4 GroupNorm (`opacus.GradSampleModule` + `augmult=4` + `EMA=0.999`) with 4:1 minority imbalance, sweeping `q_mult in {1.0, 0.75, 0.50, 0.30}` at $\varepsilon \in \{8, 16\}$ comparing two zero-extra-DP-cost equalisation branches (`plain` vs. `reweight` pre-clip loss reweighting + post-processing logit adjustment).
- **EC2 Scripts:** `setup_ec2.sh`, `run_step2_pilot.sh`, `requirements_ec2.txt`.

```bash
chmod +x setup_ec2.sh run_step2_pilot.sh
./setup_ec2.sh

# 1. Fast 2-minute smoke test (verifies CUDA / Opacus / LPIPS exactness)
./run_step2_pilot.sh smoke
# (or: python3 run_m10.py step2 --mode smoke)

# 2. Full 1-seed pilot in tmux (~1.5-2h on A10G/L4)
tmux new -s m10_pilot
./run_step2_pilot.sh full 2>&1 | tee step2_pilot.log
```
