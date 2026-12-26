# Implementation gaps

| Gap | Type | Effect | What resolves it |
|---|---|---|---|
| CelebA files (`identity_CelebA.txt`, `list_attr_celeba.txt`, `img_align_celeba/`) | Unavailable dataset; data agreement (non-commercial research, no redistribution) | RQ1-RQ3 CelebA rows empty | Obtain under the CelebA terms; place under `/data/celeba` |
| CIFAR-10 binary distribution (5 training batches + `test_batch.bin`) | Unavailable dataset (openly downloadable, but nothing is downloaded automatically) | CIFAR text numbers, Tables 3, 5, 6, 7 unverified | Download from the publisher, verify MD5 `c32a1d4ab5d03f1284b67883e8d87530` (from `paper/audit/cifar_provenance.md`), place under `/data/cifar-10-batches-bin` |
| 2018 1-year California ACS person PUMS (`psam_p06.csv`) | Unavailable dataset; Census terms (no re-identification) | ACS race and sex rows empty | Download `csv_pca.zip` from the Census Bureau; the drafting session reported access challenges from its network |
| Benchmark informed decoder | Ambiguous instruction | RQ2 slack depends on the decoder | Author confirmation of the shadow-posterior decoder or a named alternative |
| Balle et al. (2022) reconstructor network | External baseline not connected | Not required by the draft | Connect authors' code in `baselines/external_wrappers.py` if wanted |
| Hayes et al. (2023) ReRo bound | External, contextual only | None for tables | Optional wrapper |
| Transcript release surface | Not implemented | Draft benchmark protocol uses the final model only | `ThreatModel` raises `NotImplementedError` for `transcript` |
| IID (population) interpretation for benchmarks | Needs a documented sampling design | `configs/sensitivity/iid_prior.yaml` refuses to run with an empty `iid_design` | Author supplies a justified independent sampling design |
| Survey weights for ACS | Out of scope of the draft (unweighted catalog) | Population interpretation not supported | Separate survey-design analysis |
| Finite-precision / side-channel validation of the mechanism | Verification task | Ledger refers to ideal arithmetic | Vetted DP library before any deployment on confidential data |
| Matched-count thinning output | Described in the draft, no output file named | New CSV `<ds>_matched_count.csv` has no LaTeX consumer | Authors decide whether to add a table |
| Pinned torch version | Unverified | Only for optional extensions | Confirm on the EC2 image |
| ICML 2027 artifact call | Unverified | Checklist written from general ICML expectations | Check the current call for papers |
| `dp_accounting` | Optional dependency | If missing, the accountant cross-check is skipped (reported) | `pip install -e .[dev]` |
