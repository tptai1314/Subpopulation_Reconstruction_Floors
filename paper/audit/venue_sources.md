# ICML format and calendar

Checked on November 24, 2026. M10's heading specifies the ICML 2027 format. Its schedule table separately names ICML 2028 and mentions NeurIPS 2027. The explicit author request selects the 2027 format for this project.

| Item | Evidence and decision |
| --- | --- |
| Deadline | ICML 2027 opens on January 8. Abstracts close January 14 and full submissions January 22, both at 11:59 p.m. Anywhere on Earth. [Official dates](https://icml.cc/Conferences/2027/Dates) |
| Later cycles | No submission deadline for either alternative was located on either society's official pages. January 2028 and May 2027 in the plan are estimates. [ICML future meetings](https://icml.cc/Conferences/FutureMeetings) · [NeurIPS future meetings](https://neurips.cc/Conferences/FutureMeetings) |
| Submission | Double-blind, single PDF. Eight pages maximum for the main paper. Impact Statement, references and appendices are outside this cap. Acknowledgements belong to the camera-ready version. [Call for papers](https://icml.cc/Conferences/2027/CallForPapers) |
| Required disclosure | The CFP and AI policy call the required disclosure an “AI Disclosure Statement.” The example labels it “AI Use Statement.” The policy permits placement before or after the references and excludes the disclosure from the page limit. The template gives a one-page maximum. Authors should describe the substantive reasoning, literature, code and drafting assistance actually used, and claim independent verification only after carrying it out. [AI policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors) · [Example paper](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf) |
| Template layout | US letter, two columns, 0.25-inch gutter, 6.75-inch text width, 3.25-inch columns, 10-point Times body. Figure captions below and table titles above. The example recommends a single-paragraph abstract of 4–6 sentences. It calls for the running title and the affiliations-and-notice macro in anonymous mode. [Example paper](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf) |
| Size discrepancy | The web instructions permit 50 MB for initial submissions, while the supplied example specifies 10 MB. A PDF below 10 MB meets both. Confirm the applicable limit if the compiled file exceeds it. [Author instructions](https://icml.cc/Conferences/2027/AuthorInstructions) · [Example paper](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf) |
| Submission form | Authors must select a contribution type, designate a reciprocal reviewer or claim an eligible exception, confirm author limits, and handle conflicts in the submission system. These steps remain with the authors. [Call for papers](https://icml.cc/Conferences/2027/CallForPapers) |

## Verified distribution

The “Style Files” link in the call points to the [ICML 2027 author kit](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip). The downloaded archive has SHA-256 `52384a2a4f32e562755e44ced55a58f857f8706425f2f04904190f613531801e`. The project root contains the following unmodified files.

| File | SHA-256 |
| --- | --- |
| icml2027.sty | 3a61b88dc041e0f1db75cd8ff0a8e5396979cfb88cbde684333eb1a0ae585e30 |
| icml2027.bst | 0ec3d5eb9b02efb7e0b44a32f3775882f42a743d0bdc618f34e6936309b98764 |
| algorithm.sty | 93fd0eb31c112eb405833db8f1d7f5d238c7e691b1c05680d7276e68f36d564a |
| algorithmic.sty | 48d18794a5d97c0479a588cc2eac0917992feb9da83acc4631b8f55757d80f9b |
| fancyhdr.sty | 9130c52f91087abc6d223164ffa587e207e3257fcbcd069ef09ecb5391043f14 |

The empty anonymous template compiled with latexmk 4.88, MiKTeX pdfTeX 1.40.28 and PGFPlots compatibility 1.18. The test produced a one-page US-letter PDF with three embedded Type 1 fonts and a clean final LaTeX log. On this Windows host the Git installation's `usr/bin` directory supplies Perl. The template test concerns the build environment. Final manuscript checks are reported separately.
