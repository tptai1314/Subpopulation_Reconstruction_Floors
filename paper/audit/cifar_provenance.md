# CIFAR-10 finite-catalog results

**Run date.** 24 November 2026. The public reference split defines a finite prior, uniform over its retained rows within each group. The outputs below report source moments, schedule-based certificates and a finite search. They contain aggregate values only.

## Input

The publisher lists 50,000 training images and 10,000 test images, each with a class byte followed by 3,072 bytes of planar color data. The binary archive arrived directly from the university server. A full-length checksum was verified before parsing. No third-party copy was used. [Dataset description, binary layout, authors and published MD5](https://www.cs.toronto.edu/~kriz/cifar.html), [official binary archive](https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz).

| Item | Verified value |
|---|---|
| Byte count | 170,052,171 |
| Published and computed MD5 | `c32a1d4ab5d03f1284b67883e8d87530` |
| Computed archive SHA-256 | `c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd` |
| Reference CSV SHA-256 on Windows | `442d5cea1d51916a1e47441938f32f43d590e83bd9b164e8818e2c79cd13b146` |
| Archive members used | Five named training batches and `test_batch.bin`, each a regular file of 30,730,000 bytes |

## Preparation and computation

The run used Python 3.12.14, NumPy 2.3.5 and Pillow 13.0.0. Preparation retained all non-cat rows and applied the fixed 0.5 hash threshold to cats. It encoded a grayscale 8 × 8 BOX-resized image as 64 values divided by 255. The original training batches supplied the training split. A separate hash on the retained official test rows determined reference versus validation membership. The catalog prior uses the reference rows only. Code and configuration digests are SHA-256.

| Input file | Digest |
|---|---|
| `code/prepare.py` at execution | `5ff73bddddb3c8972c80de56546f3ceeed89d2c5f31ee34fbe54672b3cba8bf5` |
| `code/floors.py` at execution | `582f4cc833302a04df2de269a5c508d96d041e62003f16afe5fc232d89dd4561` |
| `code/accounting.py` at execution | `3dd8e5af001e7995f360e7cec51d53d0cb8cf0596c89446d7587165805714d8b` |
| `code/configs/rq3.json` at execution | `97e22ea00a6f95e1d3d32847a2f5f6d3d0113f32377d71ee962620cce6e184c3` |

| Split | Cat | Other | Total |
|---|---:|---:|---:|
| Training | 2,483 | 45,000 | 47,483 |
| Reference | 247 | 4,478 | 4,725 |
| Validation | 245 | 4,522 | 4,767 |

With the six binary members in `CIFAR_BIN` and a fresh local path `PREPARED`, run the following from the paper root.

```text
python code/prepare.py cifar PREPARED --input CIFAR_BIN --cat-keep 0.5
python code/floors.py PREPARED/reference.csv --dataset cifar --prior catalog
```

## Results and checks

At the uniform rate 0.02, 100 steps, delta 0.00001 and accounted epsilon 2, the per-group moment floors are 0.0236430 for cat and 0.0164515 for other. The pooled floor is 0.0169313. The group-informed average floor is 0.0168274. Group variances are 0.0516711 and 0.0444796 respectively. The pooled-floor-minus-variance witness is negative for both groups. This experiment therefore observes a certificate disparity and does not establish that a group decoder attains error below the pooled floor.

The allocation grid chooses “other” as the focus because it has the lower uniform floor. All eight alternatives have a lower minimum than uniform. The minimum-floor guard retains uniform sampling, with minimum 0.0164515 and spread 0.00719152. The minority designation was built by thinning cats and did not predict the ordering of these floors. The catalog makes no assumption that its selected rows form an independent sample from a new population.

| Aggregate file in `code/results/` | Data rows | SHA-256 |
|---|---:|---|
| `cifar_floors.csv` | 27 | `202be238b057f5a97adb86a7c3fd7d7c32644914ad861cb10dbc7b1bde238e39` |
| `cifar_schedules.csv` | 9 | `b5f8412d55498cf35eda43cfd609e73730c11025326bbf666c9ed279faf4a94e` |
| `cifar_overstatement.csv` | 18 | `eaaf43111c284f129cc546f2b0b222cd169f0818241fe15e748b49701fe62102` |

An independent NumPy pass over all 4,725 encoded reference rows recomputed the average coordinate population variance for every source. For all 27 rows, the variance and the floor computed from the recorded leakage cap agreed within absolute tolerance 1e-12. All nine schedules preserved catalog-weighted mean inclusion probability within 1e-12 of 0.02 and reported privacy epsilon within 1e-10 of 2. These checks use no measured decoder errors. The real-data RQ2 comparison remains pending.
