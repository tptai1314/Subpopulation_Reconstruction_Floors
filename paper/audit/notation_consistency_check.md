# Notation checks

| Quantity | Fixed convention | Checked distinction |
|---|---|---|
| Z, X=x(Z) | Full target row, scored feature vector of dimension d in [0,1]^d | Known group and classifier label excluded from scored features in benchmarks. Toy Bernoulli is scalar. |
| G, P_g, π_g | Disclosed prespecified group, conditional source law, target mixing probability | Work weights w_g describe the design population, not necessarily π_g. |
| B, Y, A | Other records, shared release, decoder's estimate | Transcript or final post-processing. Hidden sampling flags and privacy coins never enter A directly. |
| V, F, L | Prior MSE, lower certificate, actual expected MSE | Pooled prior vs group-known average vs conditional estimand explicit. |
| q_g, σ, C, T | Probability per row per step, dimensionless multiplier, clip norm, steps | σC is Gaussian SD of the clipped sum. Fixed public denominator. |
| k_g, α, ε, δ, η | Information in nats, integer Rényi order, global DP bound, DP slack, source-estimation failure probability | ε is an accountant upper bound; k_g is a different quantity even for one release. |
| D_P(k) | Inverse rate–distortion function | Distortion decreases with a larger feasible information allowance. |
| SD | Sample standard deviation across independent seed means | Separate from confidence deductions in variance estimates. |
| δ vs utility/error | Privacy failure slack in approximate DP | No attack success statement follows directly from δ. |

The figures and manuscript use k_g; CSVs use kappa for the same numerical cap. The zero-release control uses probabilities 0.01 and 0.50 and group weights 0.10 and 0.90 throughout. Scores within datasets share an encoding; raw ACS and image MSE magnitudes are never pooled.
