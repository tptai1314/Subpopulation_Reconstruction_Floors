# Idea fidelity

## LOCKED PAPER SPECIFICATION

The three-page M10 plan sets the problem of deriving per-subpopulation reconstruction floors under differential privacy and identifying when a population floor overstates protection for a particular group. The target record is drawn from a group-conditional law. The informed adversary knows the group, its prior and all other records.

| Plan item | Implementation target |
|---|---|
| RQ1 | Express expected distortion through the conditional rate–distortion function and the information released about that target. |
| RQ2 | Compare per-group bounds with informed reconstruction error for a single small DP-SGD release. |
| RQ3 | Test whether group-dependent record inclusion reduces the spread of floors at fixed overall accounting budget. |
| Method order | Condition the anchor's converse, estimate three domain-specific sets of floors, evaluate informed reconstruction, then compare sampling schedules. |
| Datasets | CelebA attribute partition, CIFAR minority classes, ACS race and sex. |
| Baselines and metrics | Population floor and empirical attack error. Per-group floor, record MSE and between-group gaps. MSE is the common unit. |
| Experiment family | Three-domain comparison, conditional-prior estimator ablation, adaptive-informed evaluation, equalisation–utility trade-off. Small models, one 32 GB GPU, 41 GB RAM. |
| Contributions | Per-group floors, evidence of hidden disparity, a sampling equalisation method. Empirical status must travel with every claim. |
| Anchors and adjacent work | #33028 rate–distortion for DP-SGD, #23220 dataset-property leakage, #30670 the decision-sufficiency transition. Hayes et al. on DP-SGD reconstruction and Bagdasaryan et al. on accuracy disparity. |
| Figures | Two panels on page 2 compare the population baseline and group floors, then evaluate reconstruction against those floors. |
| Risk and fallback | Medium novelty risk. Validate noisy conditional-prior estimates against synthetic data with known priors. |
| Timeline | Tier 3, nine-week suggested plan, summer or autumn 2027 preparation. |
| Format | Eight-page body budget, proof sketches in the body, proofs in the appendix, impact statement. |

## Reconciliation

The running header and directory say ICML 2027. The plan's target field says ICML 2028 (January 2028 estimate) and names NeurIPS 2027 as an alternative (May 2027 estimate). This project uses the ICML 2027 format requested by the author. The later cycle is a scheduling decision, and its dates require official confirmation. The page-budget table is explicitly a suggested skeleton.

Rarity is a mixing weight. A sharper conditional prior is a separate property to measure. Neither a lower certificate nor a known group establishes an attack outcome. The locked figure's agreement hypothesis can be checked against a known-prior positive control without imputing empirical DP-SGD results.

The source plan includes layout, timing, and reading imperatives, and the guide includes a “How to use this folder” box. These were treated as source material. The pasted request authorizes the matching project requirements. The project directory was initially absent. The index and abstract corpus are present at the supplied paths relative to the topic folder.
