# Reproducing the reconstruction-floor study

Run these commands in this directory with Python 3.10 or later. The accounting, synthetic controls, estimators and aggregate scorer use the standard library. Public dataset adapters and the small trainer additionally need NumPy and Pillow. On the verification host these were NumPy 2.3.5 and Pillow 13.0.0.

## Regenerate the reported synthetic results

```shell
python controls.py
python binary_release.py
python ablation.py
```

| Research question | Inputs and computation | Paper-facing output |
|---|---|---|
| RQ1 | The configured two Bernoulli priors, analytic distortion–rate curve, simulated conditional means and estimator comparison | `results/binary.csv`, `overview.csv`, `control_seeds.csv`, `ablation.csv` |
| RQ2 | Independent synthetic one-step DP-SGD trials using the two conditional priors | `results/binary_release.csv`, `binary_release_seeds.csv` |
| RQ3 | Nine rate ratios, public work weights, fixed ε and δ, recalibrated Gaussian noise, and the minimum-floor guard | `results/allocation.csv` |

The synthetic trials contain no personal records. The constant-model decoder knows its group prior. The one-step control computes the conditional mean under a fully specified scalar Gaussian mixture. Its MSE comes from sampled trials. The distortion–rate and schedule curves are deterministic calculations. The code prints the selected allocation and the uniform comparator. Use a planning allowance of one minute per synthetic script on a desktop CPU, including startup. Dataset pilot measurements and resource bounds are in [DATA.md](DATA.md).

## Benchmark floors, fixed-budget designs and utility

Get local inputs using the source links and representations in [DATA.md](DATA.md). A finite-catalog floor applies to a target drawn from that catalog. A population claim requires a justified independent sampling design. Keep training and reference origins distinct. After preparing a dataset, run, for example,

```shell
python floors.py runs/cifar/reference.csv --dataset cifar --prior catalog
python summarize_benchmarks.py
python train.py runs/cifar runs/cifar_uniform
python utility.py runs/cifar runs/cifar_uniform runs/cifar_uniform_utility.csv
```

For the chosen allocation, read the JSON `rates` field of the row marked `selected=1` in `results/cifar_schedules.csv`, save that dictionary as a JSON file, and pass it as `train.py --rates FILE`. Use a new model directory and score the same validation split. Repeat with `celeba`, `acs_race` and `acs_sex` using their own prepared inputs. The group comparison retains separate race and sex partitions. Expected work is defined by public weights. By default the benchmark uses its reference mix. Supply a fixed `--weights` JSON map for another design. Releasing independently trained models changes the cumulative privacy ledger.

`*_floors.csv` records each source estimator, variance, uncertainty margin, leakage cap, floor and ledger. `*_overstatement.csv` compares the pooled floor with each group's prior-risk upper endpoint. `*_schedules.csv` gives the spread, minimum, rates and selected design. A positive overstatement lower bound is a witness for a specific release/observer comparison. A nonpositive value is inconclusive.

## Import measured reconstruction errors

Use independent public evaluation trials under the declared informed-adversary experiment. Aggregate locally. One row of the input CSV describes one dataset, group, decoder view, independent seed and trial count. Use this header.

```csv
dataset,group,view,seed,n_targets,mse,epsilon,delta,steps,rate,sigma
```

The valid groups, views (`informed` and `adaptive`) and seeds are in `configs/rq2.json`. The same target trials must be used for both views, with parameters matching the uniform ledger in the floor files. Supply a cumulative snapshot containing all previously imported partitions. The importer checks paired counts, configured seeds, group coverage and accounting fields. It consumes aggregate measurements from an independent benchmark evaluation. There is no model inversion implementation for the three real datasets in this package.

```shell
python evaluate.py public_aggregate_scores.csv
```

Run `python summarize_benchmarks.py` after updating floor or score files to refresh the partial benchmark table. The importer writes the table, dataset-panel coordinates, group index and detailed results under `results/`. The main table is promoted when all four partitions are present. The appendix plot can show partial imports. The initial files are header-only where measurements are missing. Use a separate output directory for fixtures. Recompile the paper from its project root with `latexmk -pdf -halt-on-error main.tex`. Plots and empirical tables read the generated files directly. Scientific interpretations and any status sentences require review after real results arrive.

## Verification

The synthetic scripts were executed, as were the CIFAR-10 finite-catalog computation and nine fits for held-out classification utility. The CIFAR source checksum, group counts, schedule budgets and measured CPU times are recorded in the provenance and utility audits. The public-data adapters were also tested on generated fixtures, including both partial and complete score imports. The code in `utility_sweep.py` reproduces the CIFAR utility comparison from the prepared split. Main and adaptive real-data reconstruction time depends on the independent decoder evaluation and number of trials. For planning, measure one public pilot and multiply training-plus-decoding time by the planned number of independent trials. Real reconstruction runtime remains unmeasured.
