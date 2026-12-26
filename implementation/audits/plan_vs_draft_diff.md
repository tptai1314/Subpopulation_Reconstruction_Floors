# Plan vs draft differences

Plan: `M10_Subpopulation_Reconstruction_Floors_plan.pdf`. Draft: `paper/main.pdf` and LaTeX. The code implements the draft.

| # | Plan statement | Draft statement | Location in draft | Consequence for the code | Question for the authors |
|---|---|---|---|---|---|
| 1 | Title "Subpopulation Reconstruction Floors under DP" | Adds subtitle "When a Population Guarantee Hides a Predictable Group" | Title | README and package docstrings use the draft title | None |
| 2 | Target venue ICML 2028 (about Jan 2028), nearest NeurIPS 2027 | Project folder and template are ICML 2027 | `main.tex` (icml2027), `audit/TODO_before_submission.md` item 8 | Artifact docs written for ICML 2027 | Confirm the actual venue and cycle |
| 3 | Research questions RQ1-RQ3 listed as "RQn." | Evaluation subsections titled "RQ1. ...", "RQ2. ...", "RQ3. ..." (not detected as RQn. lines) | Sec. 6.2-6.4 | One config per subsection (`configs/rq1.yaml` ... `rq3.yaml`) | None |
| 4 | Premise: a minority has a sharper conditional prior, so the average floor overstates its protection | Draft states rarity has no directional implication; CIFAR thinned class has the *higher* floor | Abstract, Sec. 6.2 | No code assumes minority implies concentration; focus group chosen by lowest floor | None (intended narrowing) |
| 5 | Metrics: attack MSE **or SSIM** | MSE only, on one absolute scale per dataset (normalising would invalidate Prop. 5.5) | Sec. 5.3 last paragraph | SSIM not implemented; listed `intentionally_out_of_scope` | Confirm SSIM is dropped |
| 6 | Run Balle et al. (2022) informed-adversary attacks | Informed-adversary *setting* of Balle et al.; an informed decoder and an adaptively selected decoder; no decoder algorithm specified | Sec. 4 step 3, Sec. 6.3 | Shadow-model posterior decoder implemented (`attacks/decoders.py`); RecoNN wrapper left as external TODO | Name the intended informed decoder, or approve the shadow-posterior decoder |
| 7 | Baselines: population floor, empirical attack error | Same, plus a side-information-matched prior-mean baseline (Prop. 5.5) | Sec. 5.3, Sec. 6.3 | `baselines/population_floor.py`, `baselines/prior_mean.py` | None |
| 8 | Experiment families: main (3 datasets); ablation (prior estimator); equalisation trade-off | Same, plus known-prior controls (constant release, one-step DP-SGD), matched-count thinning (described), neighbouring-ratio utility | Sec. 6, App. B, App. D | Controls, ablations and sensitivity configs added | Confirm matched-count thinning is still planned (no output file in the draft) |
| 9 | Method step 1: condition anchor #33028's floor on group membership | Adds group-specific information cap for group-aware Poisson sampling (Lemma 5.2), finite-sample moment certificate (Cor. 5.4, Eq. pair), witness (Prop. 5.5) and equalisation guarantee (Prop. 5.6) | Sec. 5 | Each formal statement has a numerical check | None |
| 10 | Figure 1(b): "Attack results matching the per-group floors" | Figure 1(b) shows the known-prior control only; real-data matching deferred to Figure 6 | Fig. 1, Fig. 6 | Figure 1 data from `controls.constant_release_control` | None |
| 11 | Setup: 1 x 32 GB GPU | Small softmax models on CPU; no GPU needed | App. C "Resources" | CPU-only implementation (NumPy); GPU extras optional | None |
| 12 | Draft marks empirical results as placeholders (9 phrases) | Table 3, Figure 6 and `rq2_ready.tex` await measurements | Sec. 6.3, App. B | Code produces these; no placeholder value is copied | None |
