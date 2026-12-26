# CIFAR-10 prediction utility

The outcome is held-out 10-class accuracy on the prepared grayscale image representation. This audit contains model-level aggregate measurements. The protected target in the theoretical reconstruction question has a different outcome and sampling design.

## Public inputs

The publisher's binary archive contains 50,000 training images and 10,000 test images. Its verified SHA-256 is `c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd`. The archive MD5 matches the maintainer's published value `c32a1d4ab5d03f1284b67883e8d87530`. [Dataset and binary format](https://www.cs.toronto.edu/~kriz/cifar.html)

The adapter retained all non-cats and a public hash-selected fraction of 0.5 for cats, leaving 47,483 training images. The held-out test batch supplied 4,725 reference images for selecting the rates and 4,767 distinct validation images for prediction utility. The validation set comprises 245 cats and 4,522 other-class examples. Every model used these same files and the same ten-class softmax architecture, with 64 grayscale inputs, a bias, and 650 parameters.

| Prepared file | SHA-256 |
| --- | --- |
| schema.json | 824871ac54b789eed03750e895c06adacd13380ff40fa5ceeabab0d23eda558f |
| train.csv | cb84af77f83da10f347f220961a6d452b418278aa55cc2a1bf5f2b462ac26222 |
| reference.csv | 442d5cea1d51916a1e47441938f32f43d590e83bd9b164e8818e2c79cd13b146 |
| validation.csv | 696ed8a495dfe96c88f4f832c2fa866ec8355648aea52c025c293392e2cb426e |

## Design and cost

The nine-point fixed-privacy search selected ratio 1.0. The public rate vector was identical to the uniform design, so three independently randomized fits supply both labels. The two adjacent menu entries, 0.75 and 1.25, provide sensitivity comparisons. The ratio is defined for the focus group (non-cats) relative to cats. Counts from the public reference determine the work weights; sampling work is fixed in expectation for that design distribution.

Each fit used 100 updates, clipping norm 1, fixed public denominator 64, learning rate 0.1 and its schedule-specific noise multiplier. Fresh OS randomness controlled each run's independent Poisson sampling and Gaussian noise. The per-run accountant is the order-2-through-32 add/remove RDP calculation at δ=0.00001. The reported ε of 2 is for each individual model. Disclosure of multiple models on confidential training data would require composition.

The Windows host used an Intel Core Ultra 7 255U CPU, NumPy 2.3.5 and Pillow 13.0.0 with the OpenBLAS and OpenMP thread counts set to one. Elapsed fit time includes Python startup, training CSV parsing, calibration, updates and writing the temporary model. Evaluation time includes a separate startup, loading the model, reading validation records and producing aggregate metrics. Training and evaluation ran serially within each schedule. Other processes shared the host. Timings characterize this run on this machine.

Mean accuracy and sample SD use three independent model fits on a fixed validation set. The SD reflects model randomness and leaves validation-sampling uncertainty unquantified. For the selected uniform design, cat accuracy was 0 in all three fits, non-cat accuracy was 0.26574 (SD 0.00495), and pooled accuracy was 0.25208 (SD 0.00469). Mean fit time was 13.18 s (SD 5.30) and mean evaluation time was 3.63 s (SD 1.54). A comparison of selected and uniform accuracy on this catalog is an identity by design. Equality of the rates supplies no evidence for gains from changing the schedule.

Aggregate results are stored in `code/results/cifar_utility.csv` and `code/results/cifar_sensitivity.csv`. The temporary model weights and per-run utility tables were discarded after aggregation. The prediction evaluation saved neither per-image predictions nor reconstruction outputs in the project. The `code/utility_sweep.py` entry point recreates both aggregate tables with fresh model randomness. Instructions and encodings are in `code/DATA.md`.

| Focus-to-cat rate ratio | Noise multiplier | Cat accuracy | Non-cat accuracy, mean ± SD | Pooled accuracy, mean ± SD | Fit seconds, mean ± SD | Evaluation seconds, mean ± SD |
| --- | --- | --- | --- | --- | --- | --- |
| 0.75 | 1.16569 | 0.00000 | 0.27156 ± 0.02165 | 0.25760 ± 0.02054 | 13.03 ± 0.53 | 4.05 ± 0.56 |
| 1.00, selected | 1.06830 | 0.00000 | 0.26574 ± 0.00495 | 0.25208 ± 0.00469 | 13.18 ± 5.30 | 3.63 ± 1.54 |
| 1.25 | 1.07209 | 0.00000 | 0.27436 ± 0.00694 | 0.26026 ± 0.00658 | 13.13 ± 2.21 | 4.40 ± 1.45 |

All nine models failed to classify any held-out cat correctly. The 10-way classification task and the cat-versus-rest auditing partition are distinct. Selecting the uniform schedule by its floor spread gave a pooled validation accuracy within the range observed across models in this limited comparison. Differences in mean accuracy across three fits per design do not establish a direction for a general accuracy trade-off.
