# TODO before the real experiments

## Data (manual provisioning; nothing is downloaded automatically)
- [ ] CelebA: accept the agreement, place files under `/data/celeba`, record checksums.
- [ ] CIFAR-10 binary: download, verify MD5 `c32a1d4ab5d03f1284b67883e8d87530`, place under `/data/cifar-10-batches-bin`.
- [ ] ACS 2018 1-year California person PUMS (`csv_pca.zip` -> `psam_p06.csv`) under `/data/acs/`.
- [ ] Confirm data-use terms, ethics review or documented exemption for protected attributes (race, sex) and identity/household linkage.

## Author decisions
- [ ] Confirm or replace the benchmark informed decoder (shadow-model posterior) and the adaptive menu (`configs/default.yaml: rq2`).
- [ ] Confirm whether the informed adversary knows the target label (`threat_model.knowledge.target_label`).
- [ ] Confirm RQ2 budgets (256 shadow candidates x 2 runs, 50 calibration and 200 evaluation trials per seed and group).
- [ ] Decide whether the matched-count thinning study gets a table (`<ds>_matched_count.csv`).
- [ ] Decide whether SSIM (plan) stays out of scope.
- [ ] Provide an `iid_design` if the population interpretation is wanted (`configs/sensitivity/iid_prior.yaml`).
- [ ] Confirm the venue (plan says ICML 2028 / NeurIPS 2027; folder says ICML 2027) and check the current call for papers and artifact requirements.

## Verification
- [ ] Rerun `configs/rq1.yaml` on CIFAR-10 and compare with the draft's unverified CIFAR numbers (`configs/draft_claims.yaml`, category b, `requires_external_data`).
- [ ] Human review of proofs, accountant and confidence events (draft audit item 6).
- [ ] Vetted DP implementation before any deployment on confidential data (finite precision).
- [ ] Optional: connect the Balle et al. (2022) reconstructor network (`baselines/external_wrappers.py`), confirm its code and licence.
- [ ] Confirm the torch version on the EC2 image if extensions need it.

## After the runs
- [ ] Export with `scripts/export_for_paper.py --dry-run`, then for real; rebuild the paper; replace placeholder text; recheck every caption and number.
