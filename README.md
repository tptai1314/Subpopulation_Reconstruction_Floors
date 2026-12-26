# Subpopulation Reconstruction Floors under DP

Research workspace for **Subpopulation Reconstruction Floors under DP: When a Population Guarantee Hides a Predictable Group**.

## Current Milestone: Step 1 Completed (Tabular Benchmarks + Section 4 Theory)

### Key Files
- **Tabular Benchmark Suite (Strict Req 1–11 & Req 6 disjoint splits, 5 seeds, $\varepsilon \in \{4, 8, 16\}$):**
  - `step1_tabular_benchmark.py` — Unified runner for Synthetic ($d=16$), ACSIncome-CA 2024 `race` ($d=9$, dropping `RAC1P`), and `race_sex` ($d=8, m=8$, dropping `RAC1P` & `SEX`), exporting clean CSV/JSON artifacts to `results/step1_tabular/`.
  - `m10_step1_acs_standardized.py` — Standardized ACSIncome-CA 2024 script (`race` + `race_sex`), exporting CSV/JSON artifacts to `results_step1/`.
  - `test-M10.py` — Initial Go/No-Go probe with scale-invariant Median-of-Means (MoM) entropy LCB.
- **Section 4 Theory Draft:**
  - `paper/sections/section4_theory_step1.tex` — Complete proofs for Lemma 1 (group leakage under a shared DP accountant), Theorem 1 (Prior-Ceiling impossibility & necessary/sufficient condition for zero-DP-cost relative equalisation), and Proposition 1 (scale-invariant $c_{\mathrm{MC}}^\star$ + Median-of-Means finite-sample LCB).
- **Latest Step 1 Report:**
  - `M10_Step1_ACS2024_Report.pdf`
- **Clean Experimental Artifacts:**
  - `results/step1_tabular/` (`test1_all.csv`, `test2_all.csv`, `test2_seeds_all.csv`, `step1_summary.json`)
  - `results_step1/` (`acs_test1_race.csv`, `acs_test2_race.csv`, `acs_test1_race_sex.csv`, `acs_test2_race_sex.csv`, `acs_step1_summary.json`)

## Reproducing Step 1 Locally
Raw ACS PUMS files are excluded from Git (see `.gitignore`). Place `psam_p06.csv` (ACS California 1-Year Person PUMS) at `data/2018/1-Year/psam_p06.csv` (and/or project root), then run:

```bash
pip install numpy scipy scikit-learn pandas folktables
python step1_tabular_benchmark.py --dataset all
python m10_step1_acs_standardized.py --csv psam_p06.csv
```
