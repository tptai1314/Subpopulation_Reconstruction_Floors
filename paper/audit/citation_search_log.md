# Citation search, 24 November 2026

The bibliography contains 46 distinct cited records. Twenty were checked at the specific full-text location or primary dataset documentation identified in the claim map. Twenty-six support abstract-level statements only. Six additional candidate records were examined and excluded, including an earlier version of one included work. The 52 records describe the set retained for individual assessment, rather than a count of search-engine results.

## Provenance and anchor resolution

The local index and source metadata supplied the anchor titles and identifiers. The paper titles and anonymous status were checked on their supplied title pages. Exact-title arXiv API queries returned one entry for the reconstruction anchor and zero for each of the other two. Title-focused searches restricted to arXiv, DBLP and OpenReview, and searches on the unqualified titles, identified no second named anchor. Live OpenReview pages returned browser challenges or access errors. Direct DBLP API responses returned a browser challenge. These access limits prevent an exhaustive negative claim about named versions.

| ID | Resolution | Form cited |
|---|---|---|
| 33028, SRoOGSmAlw | Title and Section 3–5 results correspond to the October 2026 public preprint by Henry Bourne and Robert F. Allison. The anonymous local revision has different pagination. | [Named public preprint](https://arxiv.org/abs/2610.13768) |
| 23220, nLcAlGlnsN | Supplied anonymous full text and index support the dataset-property claim. | [ICLR 2027 submission under review](https://openreview.net/forum?id=nLcAlGlnsN) |
| 30670, 3VEhBxZzTO | Supplied anonymous full text, Theorem 1, gives the decision-sufficiency statement subject to its hypotheses. | [ICLR 2027 submission under review](https://openreview.net/forum?id=3VEhBxZzTO) |

## Search design

| Search cluster | Example queries | Primary checks |
|---|---|---|
| Target prior and attack loss | “differential privacy individual training data reconstruction subgroup conditional prior”; “reconstruction robustness arbitrary prior informed adversary”; “subpopulation DP-SGD rate distortion” | arXiv, official NeurIPS proceedings, IEEE S&P, PMLR. Checked tolerance-based success, expected distortion and the bounded-score lemma separately. |
| Conditional risk and novelty | “model inversion privacy disparity reconstruction error subgroups”; “differential privacy reconstruction error disparate impact subgroups”; exact titles from competing 2025–26 papers | Abstracts and original results in the claim map. Checked whether the release, side information, target, metric and optimization objective coincide. |
| Mechanism and heterogeneous rates | “DP-SGD group-specific sampling rates individual privacy”; “Rényi differential privacy sampled Gaussian mechanism”; “subsampled Rényi analytical moments accountant”; “How Private are DP-SGD Implementations?” | Proceedings primary pages, sampled Gaussian Theorems 4–5 and Corollary 7, IDP-SGD Section 3.3. |
| Estimation and distortion | “Elements of Information Theory Chapter 10 information rate distortion function”; “Hoeffding probability inequalities sums bounded random variables theorem 2”; “Goldfeld convergence smoothed empirical measures entropy”; “Paninski estimation of entropy” | Wiley, original textbook chapter and paper text, IEEE, MIT Press. The booked second edition gives the variational definition on printed p. 307. |
| Datasets and disparity | “Deep Learning Face Attributes in the Wild”; “CIFAR-10” with the creator's page; “2018 ACS PUMS documentation”; “Retiring Adult”; “Differential Privacy Has Disparate Impact on Model Accuracy” | Primary dataset descriptions, original authors, Census documentation and official proceedings. The claims concern the inspected data versions and outcome types. |

The informed-adversary seed resolves to Balle, Cherubin and Hayes (IEEE S&P 2022). The DP-SGD reconstruction seed resolves to Hayes, Mahloujifar and Balle (NeurIPS 2023). Its PDF title page and proceedings BibTeX disagree on author order. The bibliography follows the paper's title page. The accuracy-disparity seed resolves to Bagdasaryan, Poursaeed and Shmatikov (NeurIPS 2019), with the three-author proceedings version taking precedence over two-author preprint metadata. [Balle et al.](https://doi.org/10.1109/SP46214.2022.9833677) [Hayes et al., published PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/f8928b073ccbec15d35f2a9d39430bfd-Paper-Conference.pdf) [Bagdasaryan et al.](https://proceedings.neurips.cc/paper_files/paper/2019/hash/fc0de4e0396fff257ea362983c2dda5a-Abstract.html)

For DOI records, title, author order and pagination were checked against Crossref. For PMLR and NeurIPS papers, official proceedings metadata was used, subject to the title-page correction above. Direct arXiv records supplied version-specific titles and authors. Swanberg and colleagues' revised title appears in the official NeurIPS 2026 list. The bibliography uses the revised title and the versioned manuscript link while proceedings pagination is pending. [Revised manuscript](https://arxiv.org/abs/2507.08158v2) [NeurIPS 2026 program](https://neurips.cc/Downloads/2026)

Inclusion required a specific claim in the body or in the appendix comparison of privacy and reconstruction guarantees. Sources with only abstract-level verification support only methods or conclusions stated in those abstracts. Ratings and review summaries supplied no scientific or bibliographic evidence. Each of the 46 records has a traceable claim, location, verification level and manuscript file in the claim map.
