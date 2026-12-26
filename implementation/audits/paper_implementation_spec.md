# Paper implementation spec

Source of truth: `paper/main.pdf` and the LaTeX in `paper/` (sections, appendix, figures, `code/results/*` inputs). Secondary: `paper/audit/`, the idea plan, the drafting scaffold `paper/code/`.

## Title
Subpopulation Reconstruction Floors under DP: When a Population Guarantee Hides a Predictable Group

## Central task
Certify, for each group g of a public partition, a lower bound F_g on the expected per-coordinate MSE of any reconstruction of one target record by an informed adversary who knows all other records and the target's group prior. Show where a pooled (population) floor overstates a group's attainable protection, check the floors against informed decoders on small DP-SGD models, and choose group-aware Poisson sampling rates that raise the minimum certified floor at fixed accounted privacy.

## Method name
Conditional (subpopulation) reconstruction floors; Algorithm 1 "Group-aware floor equalisation".

## Algorithms
* Algorithm 1 (Section 4): finite rate menu with fixed expected work, recalibrate sigma for each candidate under one accountant, compute F_g, keep designs whose minimum floor is at least the uniform minimum, return the smallest spread (ties: larger minimum, then a fixed order). Code: `methods/equalisation.py`.

## Equations to implement
| Draft label | Object | Code |
|---|---|---|
| (rd) | D_P(k) = inf over kernels with I(X;A) <= k of E l(X,A) | `methods/rate_distortion.py` (exact for Bernoulli; moment lower bound otherwise) |
| (variance) | V_pool = sum pi_g V_g + sum pi_g ||mu_g - mu||^2 / d | `pooled_prior_risk` |
| (moment) | a_alpha(q,sigma) = log E exp{J(J-1)/(2 sigma^2)} / (alpha-1), J ~ Bin(alpha,q) | `methods/accounting.step_rdp` |
| (k) | k_g = T min{a_2(q_g,sigma), q_g/(2 sigma^2)} | `leakage_cap` |
| (eps) | e(q) = min_alpha {T a_alpha + log(1/delta)/(alpha-1)}, alpha in {2..32} | `epsilon`, `calibrate` |
| (floor) | L_g(A) >= D_{P_g}(k_g); pooled baseline D_P(max_g k_g) | `methods/floors.py` |
| (momentfloor) | F_g = [V_lower - k_g/2]_+ ; binary D = u(1-u), h(u) = [h(p)-k]_+ | `moment_floor`, `binary_floor` |
| (pair) | V_lower = [U_g - sqrt(log(H/eta)/(8m))]_+ | `methods/prior_estimation.py` |
| App. B | all-pairs lower endpoint with sqrt(log(H/eta)/(2n)) | `Moments.allpairs` |
| (witness) | F_pool - L*_g >= F_pool - Vbar_g | `witness_lower_bound` |

## Data structures
Prepared dataset directory: `train.csv`, `reference.csv`, `validation.csv` (`group,y,x0..x{d-1}`), `schema.json` (`data/schemas.Manifest`). Score rows (`ScoreRow`). Run records (`utils/provenance.RunRecord`). Ledgers (`methods/dpsgd.Ledger`).

## Inputs and outputs
Inputs: publisher files for CelebA, CIFAR-10 (binary), 2018 CA ACS person PUMS; configs. Outputs: the exact CSVs read by the draft (see `data/schemas.PAPER_CSV_SCHEMAS`, `docs/paper_figure_mapping.md`), run records, previews.

## Metrics
Per-coordinate MSE; signed slack L_hat_g - F_g; spread and minimum of floors; pairwise group gaps; ranking reversal; witness sign; per-group held-out accuracy; seed mean and sample SD (three seeds 17, 29, 43).

## Baselines
Population (pooled-source) floor (anchor #33028 applied to the pooled prior); empirical attack error of the group-prior-mean decoder (side-information-matched) and of the informed / adaptive decoders.

## Datasets / simulation settings
* Known-prior binary control: minority weight 0.1, p = 0.01 vs 0.5; 100,000 targets per group per seed.
* One-step control: q = 0.2, sigma = 1.2, T = 1.
* Synthetic RQ3: qbar = 0.02, T = 100, eps* = 2, delta = 1e-5, nine ratios {0.1,...,3}.
* Estimator ablation: n in {32, 256, 4096, 16384}, 100 trials, H = 6.
* CelebA (Smiling / Eyeglasses, identity hash 80/10/10), CIFAR-10 (cat thinned by 0.5 / ten classes, test split 50/50 reference/validation), ACS race and sex (employment, household hash 80/10/10); 8x8 grayscale (d = 64) or three scaled ACS coordinates (d = 3).
* DP-SGD softmax: C = 1, B = 64, lr = 0.1, q = 0.02, T = 100, delta = 1e-5, eps = 2.

## Experimental protocol per research question
* RQ1 (Sec. 6.2): exact binary floors vs cap; constant-release decoder; prior-estimator ablation; benchmark floors and witness.
* RQ2 (Sec. 6.3): one-step DP-SGD control; benchmark informed / adaptive decoders on target-containing releases; aggregate seed means and SDs; signed slack.
* RQ3 (Sec. 6.4): Algorithm 1 on the synthetic source and on each benchmark; held-out utility over three fits for the uniform and selected designs; neighbouring ratios 0.75 and 1.25 (App. D).

## Threat model
Informed adversary (Balle et al. 2022): knows B, G = g, P_g, training rule, public hyperparameters; does not see sampling indicators, privacy seeds or minibatch counts; reconstructs X; success = MSE vs F_g. Add/remove adjacency, record-level unit, central model. Code: `threat_model.py`.

## Assumptions
Assumption 3.1 (independence of (G,Z) from B; decoder coins independent; P_g known), Assumption 5.1 (Poisson inclusion with predetermined q_g, clipping C, Gaussian noise sigma^2 C^2 I on the sum, public normalisation, public schedule).

## Limitations stated in the draft
Moment bound gives each coordinate the full cap (can vanish in high dimension); overlapping/inaccurate labels; separate ACS race and sex releases (no composition); the theorem assumes the group is known; target-law choice (catalog vs population); ideal-arithmetic accountant.

## Components that are conceptual only
Figures 2, 5, 7, 8 (TikZ diagrams); Table 1 (static design table).

## Components that need real external data
CelebA, CIFAR-10 and ACS floors, schedules, informed-adversary trials, utility and sensitivity (Tables 3, 5, 6, 7; Figures 6/8; CIFAR text numbers).

## Components that are placeholders in the draft
Table 3 measured columns, Figure 6 panels, `rq2_ready.tex` flags, all CelebA and ACS numbers, matched-count thinning study, real-domain prior ablation and sampling studies.
