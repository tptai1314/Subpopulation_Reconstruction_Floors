# ICML 2027 compliance check

Format checked against the official [call for papers](https://icml.cc/Conferences/2027/CallForPapers), [author instructions](https://icml.cc/Conferences/2027/AuthorInstructions), [example and kit](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip) and [AI-use policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors). The source audit records the file hashes.

| Requirement | Outcome | Verification |
|---|---|---|
| Official dated style | Pass | Original 2027 sty, bst, algorithm, algorithmic and fancyhdr files. No fallback or template edit. |
| Anonymous default | Pass | Article class, default icml2027 style and required affiliation/notice call. PDF author field reads “Anonymous Authors.” No identifying author details, acknowledgments or personal repository URL appear in the paper. |
| Page dimensions and typography | Pass | All 18 pages are US letter (612×792 pt). Official two-column template and 10 pt Times body with default margins and spacing. Single-column appendices follow references. |
| Body limit | Pass | Conclusion and body-end label on page 8. Total length 18 pages including both end statements, bibliography and appendices. The brief's 20–30-page total was an estimate; there is no minimum under the checked CFP. |
| Running title and keywords | Pass | Anonymous running title present; keywords and full title appear in PDF metadata. |
| Abstract | Pass | Single paragraph in six sentences, following the official sample's shorter abstract guidance. |
| Ordering | Pass | Introduction and related work precede setup, method, theory and experiments. Discussion and conclusion end the main body. |
| Impact Statement | Pass | Unnumbered, after body and before bibliography. |
| AI Disclosure Statement | Pass for draft | Required in the 2027 call and included before the bibliography. It reports substantive assistance. Independent human validation is outstanding. |
| Citations and bibliography | Pass | Natbib author–year, official 2027 bst, zero undefined references or citations. Long publisher identifiers break at characters through URL handling, with no change to fonts, margins or the bst. |
| Appendices and proofs | Pass | In the same PDF after the bibliography, with full proofs and separate implementation/evaluation material. |
| Figures | Pass for template placement | Full-width page-2 overview, column-width body curves and full-width appendix material. Imported source references stay out of the manuscript. See the visual audit for measured/pending status. |
| Build and page geometry | Pass | latexmk -pdf completed. No overfull boxes, duplicated labels, unresolved citations/references, or LaTeX package warnings. Underfull line/page diagnostics remain in the unmodified layout. Installed MiKTeX also prints an update-check advisory. |
| Size | Pass | PDF is below 1 MB and therefore meets both size limits identified in the official materials. |
| Scientific submission readiness | Pending | Real benchmark reconstruction, missing dataset studies and human verification are named in the submission checklist. |

## Section starts in the final PDF

| Section | Page |
|---|---:|
| Abstract and Introduction | 1 |
| Related Work | 2 |
| Preliminaries and Problem Setup | 2 |
| Method | 3 |
| Theoretical Analysis | 3 |
| Experiments | 5 |
| Discussion | 7 |
| Conclusion; end of main body | 8 |
| Impact Statement | 8 |
| AI Disclosure Statement | 8 |
| References | 8 |
| Appendix A, Proofs | 11 |
| Appendix B, Additional experiments and controls | 13 |
| Appendix C, Implementation and benchmark protocol | 16 |
| Appendix D, Literature comparison | 17 |

## Final artifact checks

The frozen PDF is 411,451 bytes. Its SHA-256 is `43ad8e35802009d1f15bb7c35d2eafaf18447f7652e190fdd5f462008aea459f`. All 19 fonts are embedded Type 1 subsets. The dominant body span uses Nimbus Roman at 9.96 PDF points, the expected physical size for 10 TeX points. Links use the kit's dark-blue settings and zero-width borders. The final log contains 37 underfull horizontal and 8 underfull vertical diagnostics.

## Calendar

The official ICML 2027 abstract and full-paper deadlines are January 14 and January 22, 2027, both at 11:59 p.m. Anywhere on Earth. The M10 plan separately schedules work for a later cycle, naming ICML 2028 and NeurIPS 2027. Its estimated alternative deadlines remain unconfirmed. Choose the actual cycle and refresh its kit and policies before submitting. The formatting check is local; no upload or submission was performed. [Official dates](https://icml.cc/Conferences/2027/Dates)
