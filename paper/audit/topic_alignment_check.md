# Final comparison to the M10 plan

| Target | Where it appears | Assessment |
|---|---|---|
| Title and key objects | Title begins with the literal working title; abstract and introduction specify the informed single-record problem, group prior and DP-SGD. | Pass. The subtitle identifies the failure being tested. |
| Three anchoring concepts | Introduction and Related Work separate a pretraining reconstruction bound, dataset-property leakage, and decision-sufficiency results. | Pass. The latter two serve as context rather than assumptions of a DP theorem. |
| Theorem direction | The fixed-record reference channel bounds information, the conditional source bounds expected MSE from below, and the prior mean offers an upper bound on the group's attainable risk. | Pass. A positive witness proves a pooled floor overstates a group's attainable risk. |
| Method order and algorithm | Condition, compute by dataset, compare to informed error, design sampling rates. A finite grid and one accountant implement the last step. | Pass. Fixed privacy and expected work are explicit. |
| Experiments | RQ1 source and estimator, RQ2 informed and adaptively selected decoder, RQ3 equalisation versus utility. Groups fixed to CelebA, CIFAR and ACS. | Scope passes. The outstanding real-data measurements are named in the release checklist. |
| Baselines | Pooled-only adversary, risk aggregated with known groups, empirical group-informed error. | Pass. Distinct observation models and absolute MSE scale. |
| Figure set | Two-panel page-2 overview, pipeline, threat diagram, result curves for each RQ, dependency and setup diagrams. | Pass for coverage. Figure 1 uses the known-prior control with measured error; the real-data comparison has its own status-marked figure. |
| Prior estimation fallback | Oracle Bernoulli prior, two finite-sample estimators, constant and noisy scalar releases. | Pass. Real-domain conclusions are restricted to the actual data and calculations. |
| Topic boundaries | No new attack class or benchmark domain. Accuracy is a utility outcome of varying rates. | Pass. No claim that DP is universally all-or-nothing or that prevalence alone fixes risk. |
| Venue vs cycle | Project uses the 2027 conference kit, while the plan names a later target cycle. | Recorded in the venue and fidelity reports. |

The attack branch is scientifically pending where empirical data are absent. This is a partial validation status, not a change to the research question.
