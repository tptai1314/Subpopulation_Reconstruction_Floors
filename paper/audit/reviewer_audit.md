# Reviewer assessment

**Recommendation on the present evidence. Major empirical work remains before submission.** The paper answers one well-posed question analytically: a pooled lower bound above a group's achievable prior-only risk is an overstatement for that group. A difference between two lower bounds would be insufficient. The positive control verifies the witness in a setting where both risks can be computed.

## Contributions and boundaries

1. A group-conditional information cap for a shared, heterogeneously Poisson-sampled clipped Gaussian release yields a conditional converse and a tractable MSE floor. Prior-specific reconstruction bounds already exist. The argument earns its space by tracing both the conditional source and the conditional channel under a global add/remove accountant.
2. The paper distinguishes three averages, proves an overstatement witness, and supplies two synthetic release controls. The thinned CIFAR class has a larger floor in the finite catalog; at the informative uniform schedule neither group passes the overstatement witness. This qualifies the plan's expectation and illustrates why an empirical test is needed.
3. Sampling rate search trades among reported floors with public expected work and privacy held fixed. The guard admits uniform as a feasible comparator. The binary control improves; every nonuniform CIFAR candidate fails the minimum-floor guard. Heterogeneous sampling (Boenisch et al.) and prior-aware risk (Bourne and Allison, Kulynych et al.) are acknowledged antecedents.

## Main objections

- **Real benchmark risk.** The strongest criticism is the missing direct reconstruction measurement for all three datasets. Synthetic experiments cannot establish how a Balle-style or adaptive-informed decoder behaves on a trained benchmark classifier. Model accuracy does not fill that gap. The placeholder figure and table identify the missing quantities.
- **Theory novelty.** The conditioning step follows from prior-specific theory. The allocation objective, fixed-record proof under unequal rates and operational overstatement test are the defensible claims. The novelty search found no prior source resolving the full combination.
- **Certificate usefulness.** The moment bound can spend the same target information on every normalized coordinate. At larger caps it can collapse to zero. Its signed overstatement contrast can be inconclusive even when conditional floors differ. Report the numerator, cap, upper endpoint and observed error alongside it.
- **Source interpretation.** The CIFAR result applies to a fixed 8×8 grayscale catalog with one hash-thinned class. This design cannot establish demographic disparity, a prevalence effect, face-level privacy, or a guarantee for naturally sampled individuals. ACS and CelebA still require data access and a defended interpretation.
- **Sampling feasibility.** The search has a finite rate-ratio menu, fixed weights, one group against the remainder and a separately calibrated σ for each design. It does not optimize over all mechanisms or guarantee exact equalisation. More aggressive allocations can reduce exposure to some groups while harming supervised utility.
- **Implementation assumptions.** The mathematical ledger covers ideal Gaussian sums with hidden flags and a public denominator. The prototype uses floating-point arithmetic. No production DP certificate should be inferred from a test run. Independent human review remains pending.
- **Presentation and citations.** The manuscript uses the official 2027 kit, eight figures and an explicit AI statement. Two references retain the anonymous source identities. No unresolved bibliography key is known. Methodological evidence from abstract-level sources is scoped in the claim map. Venue and figure audits carry exact final page numbers and checks.

## Revisions incorporated

Added a group-prior upper witness, proved the pooled and group-informed comparisons separately, fixed the source-sample confidence event, checked the posterior-mean scalar example independently by numerical integration, and added measured CIFAR catalog/utility evidence. Removed empirical-matching and guaranteed-equalisation language. Late-inserted results were checked against their CSVs. Mixed or contrary findings remain visible in the abstract, experiments and conclusion.
