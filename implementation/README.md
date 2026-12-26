# Subpopulation Reconstruction Floors under DP: When a Population Guarantee Hides a Predictable Group

> No paper-level experimental results are claimed by this repository unless real benchmark outputs are generated and their provenance is recorded.

> This repository does not automatically download datasets or run paper-level experiments. Real experiments are intended to be executed on EC2 after the required datasets, benchmarks, models and credentials are manually provisioned.

Reference implementation of the ICML 2027 draft. It certifies, for each group of a public partition, a lower bound on the expected per-coordinate MSE of any informed reconstruction of one training record under one shared DP-SGD release; detects when a pooled (population) floor overstates a group's attainable protection; runs informed-adversary decoders on small DP-SGD softmax models; and searches group-aware Poisson sampling rates at fixed accounted privacy (Algorithm 1).

**Warning (author confirmation needed).** The draft does not name the benchmark informed decoder. This repository implements a shadow-model posterior decoder and an adaptively selected variant (`attacks/decoders.py`). Groups without public reference rows are reported as unevaluable rather than aborting the run (the scaffold aborted). See `audits/math_to_code_audit.md`.

## Paper-to-code summary
| Draft object | Code |
|---|---|
| Assumption 3.1, threat model (Fig. 7) | `threat_model.py` |
| Def. 3.2, Eq. (rd), Eq. (variance) | `methods/rate_distortion.py` |
| Assumption 5.1 (mechanism) | `methods/dpsgd.py` |
| Lemma 5.2, Eqs. (moment), (k), (eps) | `methods/accounting.py` |
| Theorem 5.3, Cor. 5.4 | `methods/floors.py`, `methods/rate_distortion.py` |
| Eq. (pair), all-pairs estimator | `methods/prior_estimation.py` |
| Prop. 5.5 (witness) | `methods/floors.witness_lower_bound` |
| Algorithm 1, Prop. 5.6 | `methods/equalisation.py` |
| RQ1 / RQ2 / RQ3, ablation, sensitivity | `experiments/run_rq1.py`, `run_rq2.py`, `run_rq3.py`, `run_ablation.py`, `run_sensitivity.py` |
| Tables 2-7, Figures 1, 3, 4, 6 | `docs/paper_figure_mapping.md` |
| Numerical checks of every formal result | `experiments/verify_theory.py`, `tests/test_theory_checks.py` |

## Installation
```
pip install -e .[dev]          # numpy, scipy, pandas, PyYAML, Pillow, matplotlib + pytest, ruff, mypy, dp-accounting
# or pinned: pip install -r requirements.txt && pip install -e .
```
Python 3.11+. No GPU, network or API key is needed.

## Quick start (synthetic smoke test)
```
python -m subpopulation_reconstruction_f.cli --help
python scripts/run_synthetic_demo.py --config configs/synthetic_demo.yaml
python scripts/make_plots.py --input outputs/synthetic_demo/rq2 --output outputs/synthetic_demo/rq2/plots
python -m subpopulation_reconstruction_f.cli theory-check
python -m subpopulation_reconstruction_f.cli verify-claims
pytest -q
```
The demo runs every RQ, the ablation and the sensitivity study on tiny synthetic stand-ins with the benchmark schemas in a few seconds. All of its files are labelled "synthetic smoke-test output, not a paper result" and cannot be exported.

## Real-data usage on EC2
1. Provision CelebA, CIFAR-10 (binary) and the 2018 California ACS person PUMS under `/data` (`docs/data_format.md`).
2. `python scripts/run_experiment.py --config configs/rq1.yaml --stage prepare --run-id rq1_benchmarks`
3. `bash scripts/run_all_ec2.sh` (resumable) or the per-config commands in `docs/ec2_experiment_guide.md`.
4. `python scripts/export_for_paper.py --input outputs/<run_id> ... --paper-dir ../paper --dry-run`, then without `--dry-run`.

## Folder structure
```
configs/        default.yaml, rq1-3.yaml, controls/, ablations/, sensitivity/, ec2/, smoke/, synthetic_demo.yaml, draft_claims.yaml
src/subpopulation_reconstruction_f/
  threat_model.py  cli.py
  data/          schemas, splits, adapters (CelebA, CIFAR-10, ACS, synthetic), synthetic priors
  methods/       accounting, rate_distortion, prior_estimation, floors, equalisation, dpsgd
  attacks/       informed-adversary trials and decoders
  baselines/     population floor, prior mean, external wrappers, dummies
  metrics/       metrics, seed statistics
  theory/        bounds used by the theory checks
  experiments/   runners, aggregate, export, previews, verify_theory, verify_draft_claims
  utils/         logging, seeding, io, provenance, validation
scripts/        run_synthetic_demo.py, run_experiment.py, make_plots.py, export_for_paper.py, aggregate_rq2.py,
                run_all_ec2.sh, make_anonymous_archive.py
tests/          unit, theory, CLI, reproducibility and integrity tests
docs/  audits/  examples/  outputs/
```

## Implemented components
* **Algorithms:** Algorithm 1; accountant (Eqs. moment, eps, calibrate); information caps; conditional and pooled moment certificates; exact binary distortion-rate floor; catalog, disjoint-pair and all-pairs variance estimators with simultaneous endpoints; witness.
* **Attacks:** informed-adversary trials with a shadow-posterior informed decoder, an adaptive decoder selected on calibration trials, and the prior-mean baseline.
* **Metrics:** per-coordinate MSE, signed slack, spread, minimum, pairwise gaps, ranking reversal, group accuracy, seed mean/SD, t and bootstrap intervals.
* **Baselines:** population floor and prior-mean decoder (direct); Balle et al. reconstructor network and Hayes et al. bound (wrappers, not connected); dummies for tests.

## Configuration guide
Configs are merged over `configs/default.yaml` (and an optional `base:` file). Key fields: `paper_run` (only `true` runs on real inputs can produce `real_experiment`), `seeds`, `privacy` (epsilon, delta, steps, rate), `dpsgd` (clip, denominator, lr), `threat_model` (knowledge, budget, release surface, prior interpretation), `rq2` (decoder menu), `rq3` (ratio menu, utility replicas), `controls`, `ablation`, `datasets` (name, root, prepared, prior, cat_keep, keep, synthetic_like).

## Reproducibility
Seeds 17, 29, 43; every run writes `run_record.json` (code hash, config, seeds, versions, hardware, data checksums, privacy ledgers, result type). Same config and seed give byte-identical synthetic outputs (tested). Details: `docs/reproducibility.md`, `docs/reproducibility_checklist.md`.

## Limitations
* The moment certificate gives every coordinate the full cap and can be zero in high dimension (draft Sec. 7).
* Ledgers refer to ideal-arithmetic Gaussian mechanisms; the NumPy trainer is a research implementation.
* Catalog interpretation by default; the population (iid) interpretation needs a documented sampling design.
* ACS analyses are unweighted.
* Transcript-release decoders are not implemented (the draft's protocol releases the final model).

## Known gaps
See `audits/implementation_gaps.md` and `TODO_IMPLEMENTATION.md`.

## Tests and checks
```
pytest -q
ruff check .
mypy src
python -m subpopulation_reconstruction_f.cli theory-check
```

## Regenerating the demo outputs
```
python scripts/run_synthetic_demo.py --config configs/synthetic_demo.yaml
for p in rq1 rq2 rq3 ablation sensitivity; do python scripts/make_plots.py --input outputs/synthetic_demo/$p; done
python -m subpopulation_reconstruction_f.cli theory-check
python -m subpopulation_reconstruction_f.cli verify-claims
```
