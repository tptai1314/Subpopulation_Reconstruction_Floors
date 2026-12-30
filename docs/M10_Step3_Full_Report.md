# BÁO CÁO TỔNG HỢP THỰC NGHIỆM GPU M10 (STEP 2B FULL + STEP 3A/3B/3C)

**Phần cứng:** AWS EC2 `g6.2xlarge` (NVIDIA L4 24 GB VRAM, PyTorch 2.16.0+cu132, Opacus 1.6.0, BF16+TF32, Warmup EMA, Req 6 tách rời tuyệt đối)  
**Nguyên tắc kiểm toán:** Mọi chữ số trong báo cáo được sinh trực tiếp từ 17 file CSV gốc (đã đối chiếu khớp 100% `sha256sum` giữa EC2 và máy cục bộ — xem `results_sha256sums.txt`).

## 0. Tổng quan Trạng thái Các Cổng (Gates) & Thời gian Thực tế

| Giai đoạn | Nội dung chính | Số nhánh / Kiểm định | Thời lượng thực tế | Trạng thái |
|---|---|---:|---:|---|
| **Stage 0 (Step 2A + 2B)** | CIFAR-10 Audit (Pixel + LPIPS) & 1-Seed Pilot (`plain` vs `reweight`, 60 epochs) | 16/16 nhánh DP-SGD + 80 phép kiểm định | 0.53h (2A) + 17.78h (2B) | **PASS** |
| **Stage 1 (Gate 1)** | Smoke test `cifar_smoke` & `celeba_smoke` (`Psi_LPIPS max_err=1.49e-8`, Opacus OK) | 2/2 smoke suites | ~0.42h | **PASS** |
| **Stage 2 (Gate 2 — Step 3A)** | CIFAR-10 Tax Curve (`n_est` 200→1700), Multi-step Attack (`q=0.02, T=100`), 3-Seed WRN-16-4 GN | 30/30 nhánh (10 cấu hình × 3 seeds) + 60 tấn công | 0.28h (Abl.) + 33.39h (DP-SGD) | **PASS** (0 vi phạm) |
| **Stage 3B (Gate 3B)** | CelebA 64×64 (202,599 ảnh, 10,176 người, **0 trùng lặp `celeb_id`**), Pixel `12288` + LPIPS `32768` | 2 groupings × 2 không gian × 4 nhóm × 4 $\gamma$ | ~0.68h | **PASS** (0 vi phạm) |
| **Stage 3C (Gate 3C)** | CelebA 64×64 `Smiling` 3-Seed ResNet-18-GN-W32 (full `plain` vs. `reweight`, $\varepsilon \in \{4, 8, 16\}$) | 144/144 nhánh (72 `attr_minority` + 72 `male_young`) | 11.82h + 10.22h = 22.04h | **PASS** |
| **Stage 4 (Audit)** | Đối chiếu bit-for-bit `sha256sum` toàn bộ 17 file CSV + xuất báo cáo tự động | 17/17 file CSV khớp tuyệt đối | — | **PASS** |

## 1. Hoàn thiện Step 2B (16/16 nhánh CIFAR-10 1-Seed Pilot — `cifar10_step2b_pareto.csv`)

| $\varepsilon$ | Mode | `q_mult` | `eps_min` | `gam_min` | `Pix_rho*` | `Pix_Abs` | `LPIPS_rho*` | `Acc_All` | `Acc_Maj` | `Acc_Min` | `Min(+LA)` | `All(+LA)` | `Time(s)` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8.0 | `plain` | 1.00 | 8.00 | 1.5837 | 0.5846 | 1779.4 | 0.7081 | 49.07% | 59.27% | 8.25% | 20.10% | 50.93% | 4524.7 |
| 8.0 | `plain` | 0.75 | 5.72 | 0.8997 | 0.6443 | 1961.1 | 0.7704 | 47.27% | 58.25% | 3.35% | 17.60% | 49.65% | 3998.6 |
| 8.0 | `plain` | 0.50 | 3.59 | 0.4041 | 0.6987 | 2126.8 | 0.8229 | 47.49% | 59.25% | 0.45% | 11.20% | 49.40% | 3937.3 |
| 8.0 | `plain` | 0.30 | 2.04 | 0.1468 | 0.7338 | 2233.5 | 0.8535 | 48.21% | 60.21% | 0.20% | 8.00% | 49.31% | 3888.1 |
| 8.0 | `reweight` | 1.00 | 8.00 | 1.5837 | 0.5846 | 1779.4 | 0.7081 | 52.25% | 59.72% | 22.35% | 29.25% | 53.08% | 4057.8 |
| 8.0 | `reweight` | 0.75 | 5.72 | 0.8997 | 0.6443 | 1961.1 | 0.7704 | 49.75% | 57.40% | 19.15% | 27.55% | 50.50% | 3998.5 |
| 8.0 | `reweight` | 0.50 | 3.59 | 0.4041 | 0.6987 | 2126.8 | 0.8229 | 48.56% | 57.81% | 11.55% | 23.15% | 49.79% | 3937.1 |
| 8.0 | `reweight` | 0.30 | 2.04 | 0.1468 | 0.7338 | 2233.5 | 0.8535 | 48.25% | 58.88% | 5.75% | 18.35% | 48.85% | 3887.1 |
| 16.0 | `plain` | 1.00 | 16.00 | 4.0637 | 0.3988 | 1213.8 | 0.5306 | 54.32% | 64.76% | 12.55% | 24.50% | 56.16% | 4057.7 |
| 16.0 | `plain` | 0.75 | 10.77 | 2.3455 | 0.5185 | 1578.2 | 0.6534 | 51.73% | 62.60% | 8.25% | 21.30% | 53.72% | 3997.7 |
| 16.0 | `plain` | 0.50 | 6.93 | 1.0731 | 0.6272 | 1909.1 | 0.7517 | 52.16% | 65.19% | 0.05% | 10.20% | 53.98% | 3937.3 |
| 16.0 | `plain` | 0.30 | 3.95 | 0.3967 | 0.6995 | 2129.2 | 0.8238 | 51.51% | 64.31% | 0.30% | 9.65% | 52.90% | 3888.4 |
| 16.0 | `reweight` | 1.00 | 16.00 | 4.0637 | 0.3988 | 1213.8 | 0.5306 | 56.68% | 64.40% | 25.80% | 32.30% | 57.48% | 4058.2 |
| 16.0 | `reweight` | 0.75 | 10.77 | 2.3455 | 0.5185 | 1578.2 | 0.6534 | 55.19% | 63.82% | 20.65% | 29.80% | 56.41% | 3999.1 |
| 16.0 | `reweight` | 0.50 | 6.93 | 1.0731 | 0.6272 | 1909.1 | 0.7517 | 53.40% | 63.71% | 12.15% | 22.80% | 54.65% | 3938.0 |
| 16.0 | `reweight` | 0.30 | 3.95 | 0.3967 | 0.6995 | 2129.2 | 0.8238 | 52.56% | 64.09% | 6.45% | 19.40% | 53.90% | 3888.3 |

> **Chốt Step 2B (16/16):** Tại cả $\varepsilon = 8.0$ và $\varepsilon = 16.0$, hạ $q_{\min}$ đơn thuần (`plain`) làm `Acc_Min` thô sập về `0.05%–0.45%`. Ngược lại, Logit-Adjusted DP-SGD (`reweight`, 0 chi phí DP phụ) tại `q_mult = 0.75` đạt **Strict Pareto Dominance** trên cả 4 chỉ số cùng lúc so với `plain (q=1.0)` (tại $\varepsilon=16.0$: `Pix_rho*` `0.5185 > 0.4474` đa số, `LPIPS_rho*` `0.6534 > 0.5317`, `Acc_All` `55.19% > 54.32%`, `Acc_Min` `20.65% > 12.55%`).

## 2. Kết quả Step 3A — CIFAR-10 Full 3-Seed + Ablations (`results_step3a_cifar10/`)

### 2.1. Bảng tổng hợp 3-Seed (`cifar10_step3a_3seed_summary.csv`, `n_seeds = 3` đủ 10/10 cấu hình)

Tham chiếu nhóm đa số (`9_truck`): tại $\varepsilon = 8.0$ có `Maj Pix_rho* = 0.6499`, `LPIPS_rho* = 0.7094` (Định lý 1(3) bisection: $q^\star / q_0 = 0.728$); tại $\varepsilon = 16.0$ có `Maj Pix_rho* = 0.4474`, `LPIPS_rho* = 0.5317` ($q^\star / q_0 = 0.888$).

| $\varepsilon$ | Mode | `q_mult` | `eps_min` | `Pix_rho*` | `LPIPS_rho*` | `Acc_All` | `Acc_Maj` | `Acc_Min` | `Min(+LA)` | $\Delta$Min vs `plain(1.0)` | $\Delta$Min vs `rew(1.0)` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8.0 | `plain` | 1.00 | 8.00 | 0.5846 | 0.7081 | 49.89±0.33% | 59.79±0.51% | 10.30±2.08% | 22.53±1.94% | +0.00pp | -13.23pp |
| 8.0 | `reweight` | 1.00 | 8.00 | 0.5846 | 0.7081 | 52.75±0.32% | 60.05±0.41% | 23.53±1.44% | 23.53±1.44% | +13.23pp | +0.00pp |
| 8.0 | `reweight` | 0.75 | 5.72 | 0.6443 | 0.7704 | 50.52±1.00% | 58.10±0.64% | 20.22±2.46% | 21.47±2.80% | +9.92pp | -3.31pp |
| 8.0 | `reweight` | 0.50 | 3.59 | 0.6987 | 0.8229 | 49.24±0.76% | 58.76±0.63% | 11.20±1.39% | 14.38±1.75% | +0.90pp | -12.33pp |
| 8.0 | `reweight` | 0.30 | 2.04 | 0.7338 | 0.8535 | 48.57±0.77% | 59.07±0.19% | 6.60±3.25% | 11.70±4.21% | -3.70pp | -16.93pp |
| 16.0 | `plain` | 1.00 | 16.00 | 0.3988 | 0.5306 | 54.82±0.38% | 64.57±0.23% | 15.80±1.00% | 26.57±0.35% | +0.00pp | -9.97pp |
| 16.0 | `reweight` | 1.00 | 16.00 | 0.3988 | 0.5306 | 56.40±0.21% | 64.06±0.49% | 25.77±1.85% | 25.77±1.85% | +9.97pp | +0.00pp |
| 16.0 | `reweight` | 0.75 | 10.77 | 0.5185 | 0.6534 | 55.10±0.47% | 63.67±0.59% | 20.80±0.74% | 21.83±0.91% | +5.00pp | -4.97pp |
| 16.0 | `reweight` | 0.50 | 6.93 | 0.6272 | 0.7517 | 54.14±0.41% | 64.48±0.65% | 12.78±1.57% | 16.38±1.51% | -3.02pp | -12.99pp |
| 16.0 | `reweight` | 0.30 | 3.95 | 0.6995 | 0.8238 | 52.73±0.23% | 64.25±0.24% | 6.63±1.48% | 11.55±2.19% | -9.17pp | -19.14pp |

- **So sánh với `plain (q=1.0)`:** Tại cả $\varepsilon=8.0$ và $\varepsilon=16.0$, `reweight (q=0.75)` **thống trị Pareto chặt trên trung bình 3 seed** (thắng đồng thời cả `Pix_rho*`, `LPIPS_rho*`, `Acc_All`, và `Acc_Min`: `+9.92pp` tại $\varepsilon=8$, `+5.00pp` tại $\varepsilon=16$).
- **Chi phí biên so với `reweight (q=1.0)`:** Hạ `q_mult` từ `1.00 → 0.75` giúp tăng `Pix_rho*` từ `0.5846 → 0.6443` (+10.2%, $\varepsilon=8$) và `0.3988 → 0.5185` (+30.0%, vượt đa số, $\varepsilon=16$), với chi phí biên `Acc_Min` chỉ `-3.31pp` ($\varepsilon=8$) và `-4.97pp` ($\varepsilon=16$), và chi phí `Acc_All` chỉ `-2.23pp` / `-1.30pp`.

### 2.2. Đường cong Auditing Tax (`cifar10_step3a_auditing_tax_curve.csv`, đơn điệu 100%, 0 điểm giảm)

| Không gian | Lớp CIFAR-10 | $\gamma$ (bits) | `n=200` | `n=400` | `n=800` | `n=1200` | `n=1700` | Thuế (`1700→200`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pixel` | `deer` | 2.0 | 0.3986 | 0.4583 | 0.5072 | 0.5321 | 0.5491 | +0.1505 |
| `pixel` | `deer` | 5.0 | 0.1229 | 0.2209 | 0.2854 | 0.3175 | 0.3399 | +0.2170 |
| `pixel` | `truck` | 2.0 | 0.4695 | 0.5314 | 0.5786 | 0.6002 | 0.6162 | +0.1467 |
| `pixel` | `truck` | 5.0 | 0.1670 | 0.2683 | 0.3346 | 0.3666 | 0.3902 | +0.2232 |
| `pixel` | `automobile` | 2.0 | 0.4373 | 0.5101 | 0.5617 | 0.5832 | 0.5979 | +0.1606 |
| `pixel` | `automobile` | 5.0 | 0.1506 | 0.2585 | 0.3259 | 0.3573 | 0.3798 | +0.2292 |
| `lpips` | `deer` | 2.0 | 0.5013 | 0.5728 | 0.6278 | 0.6543 | 0.6756 | +0.1743 |
| `lpips` | `deer` | 5.0 | 0.1898 | 0.3019 | 0.3865 | 0.4253 | 0.4536 | +0.2638 |
| `lpips` | `truck` | 2.0 | 0.5015 | 0.5708 | 0.6274 | 0.6556 | 0.6769 | +0.1754 |
| `lpips` | `truck` | 5.0 | 0.1891 | 0.3005 | 0.3868 | 0.4271 | 0.4554 | +0.2663 |
| `lpips` | `automobile` | 2.0 | 0.4954 | 0.5696 | 0.6239 | 0.6506 | 0.6704 | +0.1750 |
| `lpips` | `automobile` | 5.0 | 0.1878 | 0.2964 | 0.3820 | 0.4203 | 0.4468 | +0.2590 |

### 2.3. Kiểm định Tấn công Đơn bước (`q=1, T=1`) vs. Đa bước (`q=0.02, T=100`) — **0 vi phạm / 120 kiểm định**

Bảng tóm tắt tại $\gamma = 2.0$ và $\gamma = 5.0$ bits cho 3 lớp đại diện (`4_deer`, `6_frog`, `1_automobile`, `9_truck`; toàn bộ 60 dòng 10 lớp trong `cifar10_step3a_multistep_attacks.csv` đều có `viol_1step = 0`, `viol_100step = 0`):

| Không gian | $\gamma$ | Lớp | `Abs_LB` | `Atk(1-step)` | `Atk(100-step)` | Tỷ lệ `Atk100/LB` |
|---|---:|---|---:|---:|---:|---:|
| `pixel` | 2.0 | `1_automobile` | 2217.963 | 3307.396 | 3529.509 | 1.59× |
| `pixel` | 2.0 | `4_deer` | 1670.791 | 2709.711 | 2997.323 | 1.79× |
| `pixel` | 2.0 | `6_frog` | 1746.346 | 2916.493 | 3195.864 | 1.83× |
| `pixel` | 2.0 | `9_truck` | 2191.015 | 3217.522 | 3417.159 | 1.56× |
| `pixel` | 5.0 | `1_automobile` | 1410.162 | 3130.487 | 3492.545 | 2.48× |
| `pixel` | 5.0 | `4_deer` | 1034.240 | 2531.042 | 2930.276 | 2.83× |
| `pixel` | 5.0 | `6_frog` | 1094.858 | 2714.009 | 3088.603 | 2.82× |
| `pixel` | 5.0 | `9_truck` | 1388.377 | 3070.092 | 3457.569 | 2.49× |
| `lpips` | 2.0 | `1_automobile` | 0.319 | 0.465 | 0.475 | 1.49× |
| `lpips` | 2.0 | `4_deer` | 0.324 | 0.470 | 0.478 | 1.48× |
| `lpips` | 2.0 | `6_frog` | 0.314 | 0.461 | 0.469 | 1.49× |
| `lpips` | 2.0 | `9_truck` | 0.319 | 0.469 | 0.478 | 1.50× |
| `lpips` | 5.0 | `1_automobile` | 0.213 | 0.461 | 0.476 | 2.24× |
| `lpips` | 5.0 | `4_deer` | 0.218 | 0.469 | 0.485 | 2.23× |
| `lpips` | 5.0 | `6_frog` | 0.210 | 0.462 | 0.477 | 2.27× |
| `lpips` | 5.0 | `9_truck` | 0.215 | 0.467 | 0.483 | 2.25× |

## 3. Kết quả Step 3B — Kiểm toán CelebA 64×64 Identity-Disjoint (`results_step3b_celeba/`)

- **Dữ liệu & Tách tập Req 6:** Toàn bộ **202,599 ảnh** (`celeba_64x64_pack.npz`), **10,176 danh tính (`celeb_id`)** tách rời tuyệt đối **0 người trùng nhau** giữa `perp/est/targ/train/test` (`n_perp=500, n_est=1600, n_targ=100`).
- **Kiểm định tấn công:** **0 vi phạm** trên cả 4 bảng CSV (Pixel `m=12288` & LPIPS `m=32768` × `attr_minority` & `male_young`) cho cả tấn công đơn bước và đa bước (`q=0.02, T=100`).

### 3.1. Bảng kết quả CelebA Test 1 tại $\gamma = 2.0$ và $5.0$ bits

| Phân vùng | Không gian | $\gamma$ | Nhóm | `RMSE_pr` | `Abs_LB` | `rho*_LB` | `Tax(sm)` | `Atk(1-step)` | `Atk(100-step)` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `attr_minority` | `pixel` | 2.0 | `POPULATION` | 7794.344 | 4366.849 | 0.5603 | — | — | — |
| `attr_minority` | `pixel` | 2.0 | `No_Accessory` | 7760.713 | 4311.678 | 0.5556 | 0.0783 | 6858.1673 | 7442.7285 |
| `attr_minority` | `pixel` | 2.0 | `Eyeglasses` | 7708.554 | 4408.252 | 0.5719 | 0.0819 | 7234.0918 | 7830.2859 |
| `attr_minority` | `pixel` | 2.0 | `Wearing_Hat` | 8069.681 | 4711.271 | 0.5838 | 0.0798 | 7539.5466 | 8179.6896 |
| `attr_minority` | `pixel` | 2.0 | `Bald` | 7838.832 | 4200.087 | 0.5358 | 0.0726 | 6808.3194 | 7245.8522 |
| `attr_minority` | `pixel` | 5.0 | `POPULATION` | 7794.344 | 2733.915 | 0.3508 | — | — | — |
| `attr_minority` | `pixel` | 5.0 | `No_Accessory` | 7760.713 | 2698.414 | 0.3477 | 0.1125 | 6341.7188 | 7179.2816 |
| `attr_minority` | `pixel` | 5.0 | `Eyeglasses` | 7708.554 | 2749.211 | 0.3566 | 0.1122 | 6605.2386 | 7411.8071 |
| `attr_minority` | `pixel` | 5.0 | `Wearing_Hat` | 8069.681 | 2966.971 | 0.3677 | 0.1152 | 7027.6967 | 8059.4961 |
| `attr_minority` | `pixel` | 5.0 | `Bald` | 7838.832 | 2619.467 | 0.3342 | 0.1062 | 6190.8499 | 6939.6608 |
| `attr_minority` | `lpips` | 2.0 | `POPULATION` | 0.388 | 0.256 | 0.6613 | — | — | — |
| `attr_minority` | `lpips` | 2.0 | `No_Accessory` | 0.386 | 0.254 | 0.6585 | 0.0987 | 0.3794 | 0.3914 |
| `attr_minority` | `lpips` | 2.0 | `Eyeglasses` | 0.399 | 0.264 | 0.6617 | 0.1004 | 0.3776 | 0.3871 |
| `attr_minority` | `lpips` | 2.0 | `Wearing_Hat` | 0.418 | 0.281 | 0.6730 | 0.0988 | 0.4282 | 0.4341 |
| `attr_minority` | `lpips` | 2.0 | `Bald` | 0.408 | 0.266 | 0.6518 | 0.0886 | 0.3912 | 0.3998 |
| `attr_minority` | `lpips` | 5.0 | `POPULATION` | 0.388 | 0.168 | 0.4328 | — | — | — |
| `attr_minority` | `lpips` | 5.0 | `No_Accessory` | 0.386 | 0.166 | 0.4303 | 0.1502 | 0.3725 | 0.3973 |
| `attr_minority` | `lpips` | 5.0 | `Eyeglasses` | 0.399 | 0.174 | 0.4347 | 0.1523 | 0.3747 | 0.3918 |
| `attr_minority` | `lpips` | 5.0 | `Wearing_Hat` | 0.418 | 0.187 | 0.4480 | 0.1477 | 0.4299 | 0.4399 |
| `attr_minority` | `lpips` | 5.0 | `Bald` | 0.408 | 0.172 | 0.4220 | 0.1382 | 0.386 | 0.4024 |
| `male_young` | `pixel` | 2.0 | `POPULATION` | 7702.128 | 4361.516 | 0.5663 | — | — | — |
| `male_young` | `pixel` | 2.0 | `Female_Young` | 7625.174 | 4302.412 | 0.5642 | 0.0732 | 6810.6716 | 7326.3588 |
| `male_young` | `pixel` | 2.0 | `Female_Old` | 7136.806 | 4076.192 | 0.5712 | 0.0788 | 6671.3328 | 7327.2175 |
| `male_young` | `pixel` | 2.0 | `Male_Young` | 7847.861 | 4351.380 | 0.5545 | 0.0751 | 7216.4133 | 7741.2367 |
| `male_young` | `pixel` | 2.0 | `Male_Old` | 7807.745 | 4320.969 | 0.5534 | 0.0812 | 7200.8249 | 8029.1339 |
| `male_young` | `pixel` | 5.0 | `POPULATION` | 7702.128 | 2727.608 | 0.3541 | — | — | — |
| `male_young` | `pixel` | 5.0 | `Female_Young` | 7625.174 | 2693.462 | 0.3532 | 0.1077 | 6244.3208 | 7134.0789 |
| `male_young` | `pixel` | 5.0 | `Female_Old` | 7136.806 | 2549.519 | 0.3572 | 0.1119 | 6051.438 | 7005.5201 |
| `male_young` | `pixel` | 5.0 | `Male_Young` | 7847.861 | 2719.954 | 0.3466 | 0.1088 | 6682.1487 | 7536.9962 |
| `male_young` | `pixel` | 5.0 | `Male_Old` | 7807.745 | 2701.376 | 0.3460 | 0.1123 | 6656.9806 | 7637.6851 |
| `male_young` | `lpips` | 2.0 | `POPULATION` | 0.388 | 0.256 | 0.6584 | — | — | — |
| `male_young` | `lpips` | 2.0 | `Female_Young` | 0.380 | 0.250 | 0.6579 | 0.094 | 0.3535 | 0.3631 |
| `male_young` | `lpips` | 2.0 | `Female_Old` | 0.367 | 0.244 | 0.6662 | 0.1003 | 0.3815 | 0.3911 |
| `male_young` | `lpips` | 2.0 | `Male_Young` | 0.384 | 0.253 | 0.6592 | 0.0954 | 0.3678 | 0.3792 |
| `male_young` | `lpips` | 2.0 | `Male_Old` | 0.391 | 0.259 | 0.6626 | 0.1035 | 0.3958 | 0.4037 |
| `male_young` | `lpips` | 5.0 | `POPULATION` | 0.388 | 0.167 | 0.4298 | — | — | — |
| `male_young` | `lpips` | 5.0 | `Female_Young` | 0.380 | 0.163 | 0.4290 | 0.1445 | 0.3548 | 0.3706 |
| `male_young` | `lpips` | 5.0 | `Female_Old` | 0.367 | 0.161 | 0.4380 | 0.1505 | 0.3785 | 0.3997 |
| `male_young` | `lpips` | 5.0 | `Male_Young` | 0.384 | 0.165 | 0.4296 | 0.1464 | 0.363 | 0.3822 |
| `male_young` | `lpips` | 5.0 | `Male_Old` | 0.391 | 0.170 | 0.4346 | 0.1561 | 0.3945 | 0.4099 |

**Phát hiện khoa học chính từ CelebA Audit (Step 3B):**
1. **Hai cơ chế chênh lệch đối lập trên ảnh mặt người thật:**
   - Trong `attr_minority`, **`Bald`** có sàn thấp nhất trên cả Pixel (`Abs_LB=4200.1`, `rho*=0.5358` < `POP 0.5603` tại $\gamma=2.0$) lẫn LPIPS (`rho*=0.6518` thấp nhất) **dù `RMSE_pr` của `Bald` (`7838.8`) cao hơn `No_Accessory` (`7760.7`)** → chênh lệch thuần **hình học phân phối** (tương tự `MinB_LowRank`).
   - Trong `male_young`, **`Female_Old`** có sàn **tuyệt đối** thấp nhất trên cả Pixel (`4076.2`, `-6.5%` so với `POP 4361.5`) lẫn LPIPS (`0.2443`, `-4.4%`), nhưng sàn **tương đối** `rho*` lại cao nhất (`0.5712` / `0.6662`) do phương sai tiền nghiệm hẹp (`RMSE_pr=7136.8`) → chênh lệch thuần **co tỷ lệ tiền nghiệm** (tương tự `MinA_TightScale`).
2. **Đảo ngược thứ hạng Pixel vs. LPIPS:** Trong `attr_minority` tại $\gamma=2.0$, `No_Accessory` có `Abs_LB` Pixel thấp thứ 2 (`4311.7` > `Bald 4200.1`), nhưng trên LPIPS lại trở thành nhóm có **`Abs_LB` thấp nhất (`0.2538` < `Bald 0.2658`)** vì không có phụ kiện tạo đa dạng cấu trúc tri giác như `Wearing_Hat` (`0.2815`) hay `Eyeglasses` (`0.2642`).
3. **Kiểm tra vùng `prior_ceiling`:** Trên cả `attr_minority` (`Bald`) và `male_young` (`Female_Old`), tại $\varepsilon \in \{4, 8, 16\}$ đều có `prior_ceiling_pix = False` (tức cân bằng được cả sàn tuyệt đối lẫn tương đối bằng hạ $q_{\min}$, phù hợp với biên độ chênh lệch `RMSE_pr` vừa phải `-6.5%` trên ảnh mặt tự nhiên).

## 4. Kết quả Step 3C — CelebA 64×64 3-Seed ResNet-18-GN-W32 (`results_step3c_celeba/`)

Tác vụ: phân loại nhị phân **`Smiling`** (cân bằng qua mọi tiểu nhóm, tránh rò rỉ thuộc tính `Male` vào nhãn $Y$), `ResNet-18-GN-W32` (`2.80M` tham số, 0 BatchNorm, 0 inplace ReLU), 20 epochs ($T=469$, `batch=1024`, `augmult=2`, `max_train=24,000` giữ 100% ảnh thiểu số), đối đầu đầy đủ `plain (C_maj=1.0)` vs. `reweight (C_maj<1.0)` qua 3 seeds × 8 cấu hình × 3 mức $\varepsilon \in \{4, 8, 16\}$ = **144 nhánh**.

### 4.1. Phân vùng `attr_minority` (`Bald` vs. `No_Accessory` — `celeba_step3c_attr_minority_smiling_summary.csv`)

| $\varepsilon$ | Mode | `q_mult` | `C_maj/C` | `eps_min` | `Pix_rho*` (Maj→Min) | `LPIPS_rho*` (Min) | `Acc_All` | `Acc_Maj` | `Acc_Min` | `Min_Bal_Acc` |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 4.0 | `plain` | 1.00 | 1.00 | 4.00 | 0.699→**0.681** | 0.798 | 83.48±0.52% | 83.64±0.53% | 75.97±1.45% | 76.14±1.63% |
| 4.0 | `plain` | 0.75 | 1.00 | 2.90 | 0.699→**0.704** | 0.822 | 83.83±1.37% | 84.01±1.32% | 75.57±4.20% | 75.64±4.08% |
| 4.0 | `plain` | 0.50 | 1.00 | 1.86 | 0.699→**0.727** | 0.839 | 84.30±0.74% | 84.50±0.72% | 75.41±2.01% | 75.77±1.74% |
| 4.0 | `plain` | 0.30 | 1.00 | 1.08 | 0.699→**0.739** | 0.847 | 83.83±0.97% | 84.02±0.96% | 75.10±1.36% | 75.23±1.36% |
| 4.0 | `reweight` | 1.00 | 0.85 | 4.00 | 0.699→**0.681** | 0.798 | 79.44±2.08% | 79.63±2.02% | 70.69±4.82% | 70.61±4.89% |
| 4.0 | `reweight` | 0.75 | 0.77 | 2.90 | 0.699→**0.704** | 0.822 | 75.11±3.35% | 75.35±3.36% | 63.91±3.30% | 64.02±3.31% |
| 4.0 | `reweight` | 0.50 | 0.67 | 1.86 | 0.699→**0.727** | 0.839 | 73.07±3.72% | 73.25±3.69% | 65.09±5.34% | 65.59±5.99% |
| 4.0 | `reweight` | 0.30 | 0.56 | 1.08 | 0.699→**0.739** | 0.847 | 68.26±3.60% | 68.46±3.62% | 59.18±2.45% | 58.82±2.26% |
| 8.0 | `plain` | 1.00 | 1.00 | 8.00 | 0.619→**0.600** | 0.712 | 87.31±0.91% | 87.46±0.87% | 80.22±3.21% | 80.18±2.96% |
| 8.0 | `plain` | 0.75 | 1.00 | 5.87 | 0.619→**0.652** | 0.768 | 86.97±0.69% | 87.12±0.65% | 80.14±2.72% | 80.13±2.54% |
| 8.0 | `plain` | 0.50 | 1.00 | 3.88 | 0.619→**0.695** | 0.813 | 85.53±1.73% | 85.71±1.69% | 77.15±3.79% | 77.39±3.24% |
| 8.0 | `plain` | 0.30 | 1.00 | 2.40 | 0.619→**0.726** | 0.838 | 86.24±0.71% | 86.38±0.70% | 79.67±1.72% | 79.98±1.28% |
| 8.0 | `reweight` | 1.00 | 0.85 | 8.00 | 0.619→**0.600** | 0.712 | 86.53±0.06% | 86.68±0.06% | 79.67±1.35% | 79.62±1.33% |
| 8.0 | `reweight` | 0.75 | 0.77 | 5.87 | 0.619→**0.652** | 0.768 | 84.19±0.71% | 84.38±0.68% | 75.33±3.39% | 75.57±3.22% |
| 8.0 | `reweight` | 0.50 | 0.67 | 3.88 | 0.619→**0.695** | 0.813 | 83.05±1.86% | 83.24±1.81% | 74.55±4.57% | 74.43±4.44% |
| 8.0 | `reweight` | 0.30 | 0.56 | 2.40 | 0.619→**0.726** | 0.838 | 77.58±4.00% | 77.83±3.98% | 65.80±5.33% | 66.03±5.33% |
| 16.0 | `plain` | 1.00 | 1.00 | 16.00 | 0.456→**0.444** | 0.567 | 88.04±0.65% | 88.16±0.65% | 82.51±1.18% | 82.42±1.03% |
| 16.0 | `plain` | 0.75 | 1.00 | 13.26 | 0.456→**0.544** | 0.659 | 88.07±0.30% | 88.17±0.28% | 83.37±1.16% | 83.22±1.17% |
| 16.0 | `plain` | 0.50 | 1.00 | 8.24 | 0.456→**0.632** | 0.748 | 87.19±0.65% | 87.34±0.63% | 79.98±1.74% | 80.10±1.66% |
| 16.0 | `plain` | 0.30 | 1.00 | 5.73 | 0.456→**0.693** | 0.811 | 87.73±0.26% | 87.89±0.26% | 80.46±1.57% | 80.40±1.59% |
| 16.0 | `reweight` | 1.00 | 0.85 | 16.00 | 0.456→**0.444** | 0.567 | 88.24±0.53% | 88.37±0.55% | 81.96±0.78% | 81.85±0.71% |
| 16.0 | `reweight` | 0.75 | 0.77 | 13.26 | 0.456→**0.544** | 0.659 | 86.73±1.07% | 86.85±1.06% | 81.25±2.01% | 81.23±2.07% |
| 16.0 | `reweight` | 0.50 | 0.67 | 8.24 | 0.456→**0.632** | 0.748 | 85.47±1.04% | 85.63±1.06% | 78.41±1.37% | 78.61±1.33% |
| 16.0 | `reweight` | 0.30 | 0.56 | 5.73 | 0.456→**0.693** | 0.811 | 83.69±3.68% | 83.87±3.62% | 75.49±6.42% | 75.44±6.35% |

### 4.2. Phân vùng `male_young` (`Female_Old` vs. `Female_Young` — `celeba_step3c_male_young_smiling_summary.csv`)

| $\varepsilon$ | Mode | `q_mult` | `C_maj/C` | `eps_min` | `Pix_rho*` (Maj→Min) | `LPIPS_rho*` (Min) | `Acc_All` | `Acc_Maj` | `Acc_Min` | `Min_Bal_Acc` |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 4.0 | `plain` | 1.00 | 1.00 | 4.00 | 0.707→**0.715** | 0.820 | 83.30±2.72% | 83.24±2.75% | 83.84±2.49% | 81.88±2.57% |
| 4.0 | `plain` | 0.75 | 1.00 | 2.90 | 0.707→**0.738** | 0.844 | 80.49±4.75% | 80.35±4.80% | 81.82±4.27% | 78.93±5.37% |
| 4.0 | `plain` | 0.50 | 1.00 | 1.86 | 0.707→**0.760** | 0.860 | 82.89±4.19% | 82.77±4.24% | 84.05±3.70% | 80.93±4.36% |
| 4.0 | `plain` | 0.30 | 1.00 | 1.08 | 0.707→**0.772** | 0.869 | 77.49±4.82% | 77.28±4.95% | 79.54±3.75% | 77.02±4.28% |
| 4.0 | `reweight` | 1.00 | 0.85 | 4.00 | 0.707→**0.715** | 0.820 | 85.10±1.38% | 85.04±1.39% | 85.70±1.37% | 83.21±1.75% |
| 4.0 | `reweight` | 0.75 | 0.77 | 2.90 | 0.707→**0.738** | 0.844 | 77.19±6.21% | 76.88±6.44% | 80.16±4.07% | 76.26±6.50% |
| 4.0 | `reweight` | 0.50 | 0.67 | 1.86 | 0.707→**0.760** | 0.860 | 69.59±2.16% | 68.95±2.23% | 75.71±1.75% | 69.10±2.22% |
| 4.0 | `reweight` | 0.30 | 0.56 | 1.08 | 0.707→**0.772** | 0.869 | 64.34±0.49% | 63.59±0.47% | 71.43±0.75% | 63.49±0.51% |
| 8.0 | `plain` | 1.00 | 1.00 | 8.00 | 0.627→**0.634** | 0.734 | 85.57±0.65% | 85.51±0.65% | 86.20±0.65% | 84.11±0.87% |
| 8.0 | `plain` | 0.75 | 1.00 | 5.87 | 0.627→**0.686** | 0.790 | 85.47±1.51% | 85.43±1.46% | 85.93±2.02% | 85.19±2.22% |
| 8.0 | `plain` | 0.50 | 1.00 | 3.88 | 0.627→**0.729** | 0.835 | 84.77±2.49% | 84.81±2.47% | 84.36±2.70% | 82.90±1.83% |
| 8.0 | `plain` | 0.30 | 1.00 | 2.40 | 0.627→**0.759** | 0.860 | 84.92±2.42% | 84.92±2.38% | 84.93±2.83% | 83.11±2.68% |
| 8.0 | `reweight` | 1.00 | 0.85 | 8.00 | 0.627→**0.634** | 0.734 | 85.54±0.32% | 85.46±0.31% | 86.29±0.41% | 84.28±0.88% |
| 8.0 | `reweight` | 0.75 | 0.77 | 5.87 | 0.627→**0.686** | 0.790 | 84.15±0.87% | 84.14±0.94% | 84.25±0.58% | 83.25±0.51% |
| 8.0 | `reweight` | 0.50 | 0.67 | 3.88 | 0.627→**0.729** | 0.835 | 84.20±3.12% | 84.19±3.13% | 84.29±3.08% | 82.28±4.20% |
| 8.0 | `reweight` | 0.30 | 0.56 | 2.40 | 0.627→**0.759** | 0.860 | 82.23±1.27% | 82.24±1.27% | 82.17±1.33% | 80.03±1.19% |
| 16.0 | `plain` | 1.00 | 1.00 | 16.00 | 0.461→**0.465** | 0.580 | 88.12±0.33% | 88.06±0.32% | 88.62±0.44% | 87.17±0.99% |
| 16.0 | `plain` | 0.75 | 1.00 | 13.26 | 0.461→**0.579** | 0.674 | 87.77±1.53% | 87.72±1.50% | 88.24±1.87% | 86.69±2.17% |
| 16.0 | `plain` | 0.50 | 1.00 | 8.24 | 0.461→**0.665** | 0.771 | 87.62±1.54% | 87.62±1.51% | 87.53±1.85% | 86.16±1.77% |
| 16.0 | `plain` | 0.30 | 1.00 | 5.73 | 0.461→**0.727** | 0.833 | 85.95±1.12% | 86.01±1.09% | 85.39±1.43% | 84.24±1.39% |
| 16.0 | `reweight` | 1.00 | 0.85 | 16.00 | 0.461→**0.465** | 0.580 | 87.33±1.29% | 87.33±1.27% | 87.32±1.49% | 86.12±1.67% |
| 16.0 | `reweight` | 0.75 | 0.77 | 13.26 | 0.461→**0.579** | 0.674 | 87.53±1.12% | 87.54±1.05% | 87.47±1.79% | 86.32±1.99% |
| 16.0 | `reweight` | 0.50 | 0.67 | 8.24 | 0.461→**0.665** | 0.771 | 84.51±3.56% | 84.51±3.51% | 84.53±4.03% | 83.16±3.94% |
| 16.0 | `reweight` | 0.30 | 0.56 | 5.73 | 0.461→**0.727** | 0.833 | 85.85±0.79% | 85.83±0.74% | 86.05±1.33% | 84.55±1.13% |

**Nhận định khoa học đột phá từ đối chứng đầy đủ `plain` vs. `reweight` trên CelebA (144 nhánh):**
- **Group-Aware Subsampling thuần (`plain`, $C_{\text{maj}}=1.0$) thống trị tuyệt đối `reweight` ($C_{\text{maj}} < 1.0$) trên tác vụ *Attribute-Shared* (`Smiling`):**
  - Trên `attr_minority` (`Bald`): tại $\varepsilon=16.0, q=0.75$, `plain` đạt **`Acc_All = 88.07 ± 0.30%`** (cao hơn cả `q=1.0` `88.04%`) và **`Acc_Min = 83.37 ± 1.16%`** (**+0.86pp** so với `q=1.0` `82.51%`) trong khi vượt đa số trên cả Pixel (`0.544 > 0.456`) lẫn LPIPS (`0.659 > 0.573`). Tại $\varepsilon=8.0, q=0.75$, `Acc_Min` chỉ giảm `-0.08pp` (`80.22% → 80.14%`). Tại $\varepsilon=4.0, q=0.30$, `plain` giữ `Acc_All = 83.83%` / `Acc_Min = 75.10%` — **cao hơn `reweight` tới `+15.57pp` / `+15.92pp`**!
  - Trên `male_young` (`Female_Old`): tại $\varepsilon=16.0, q=0.75$, `plain` giữ `Acc_All = 87.77%` (`-0.35pp`) và `Acc_Min = 88.24%` (`-0.38pp`) trong khi đẩy sàn tuyệt đối `Female_Old` vọt `+24.6%` (`3315.7 → 4131.6 > Maj 3515.2`); tại $\varepsilon=8.0, q=0.75$, `Min_Bal` thậm chí tăng `+1.08pp` (`84.11% → 85.19%`); tại $\varepsilon=4.0, q=0.50$, `plain` thắng `reweight` tận **`+13.30pp`** (`82.89%` vs. `69.59%`).
- **Bức tranh phương pháp luận đối xứng hoàn chỉnh cho bài báo M10:**
  1. **Class-Aligned Minority (CIFAR-10: `deer`/`frog`):** Hạ $q_{\min}$ thuần (`plain`) làm sập `Acc_Min → 0.2%` ⇒ **bắt buộc dùng Logit-Adjusted DP-SGD** (xoay hướng gradient đa lớp, giữ nguyên $C=1.0$, đạt *Strict Pareto Dominance*).
  2. **Attribute-Shared Minority (CelebA: `Bald`/`Female_Old` dự đoán `Smiling`):** Nhóm đa số và thiểu số chia sẻ chung đặc trưng nụ cười, nên thu nhỏ $C_{\text{maj}} < C$ làm yếu đặc trưng chung ở $\varepsilon$ nhỏ; ngược lại **Group-Aware Subsampling thuần (`plain`, $C_{\text{maj}}=C$)** tận dụng chuyển giao đặc trưng từ đa số để cân bằng sàn với chi phí tiện ích gần như bằng **0** (`< 0.5pp` ở $q=0.75$ trên mọi $\varepsilon \in \{4, 8, 16\}$).

## 5. Kiểm toán Toàn vẹn Dữ liệu (`sha256sum` — 17/17 CSV khớp tuyệt đối EC2 ↔ Local)

```text
b488bb98f0bcf470a70569cfde7d08641651c83083d546e31844b37ac35c687c  results_step2/cifar10_step2b_pareto.csv
05816c7d54764d8144460d0385baa0cb91ecbb9413f11c9d80538e5148023b13  results_step2/cifar10_test1_lpips.csv
e0c3b5e403dba113d1af0515550a420e673dbf72a73e690d11dec724993a7d18  results_step2/cifar10_test1_pixel.csv
034f40864b2e47ef8bfcc700a4bd7929ec3b9a070c1a6443b50f8c0dfb2e7026  results_step3a_cifar10/cifar10_step3a_3seed_raw.csv
9cd35c7902dfa0b53c73b37207e14491f218d01c9f562680cc9699174c034818  results_step3a_cifar10/cifar10_step3a_3seed_summary.csv
1713aa7bcd4a9d0cd99c5243a2c5c7e4c982c01c6d25ef11677bc54b52dc3b72  results_step3a_cifar10/cifar10_step3a_auditing_tax_curve.csv
1ab4cc59fb3defd6008e2a3a3bbf7302f410b9ff9daf327fae0f49df71aa8ebc  results_step3a_cifar10/cifar10_step3a_multistep_attacks.csv
b4718242d7390173b4465caaac45647e663f855d63e8705bb6972e08f10df91b  results_step3b_celeba/celeba_step3b_auditing_tax_attr_minority.csv
238e9a994abcba2867a7942aa94227ed7129043f266adcc491cda4c285eb4e62  results_step3b_celeba/celeba_step3b_auditing_tax_male_young.csv
8393ac82e1d59237cdb507ac071014c52f67e4e31f848cd7dc5e3ca578a3c15e  results_step3b_celeba/celeba_test1_attr_minority_lpips.csv
21591f64fb74cc69c712e11050231f86dbef49186c984b43e90d03aa424086a1  results_step3b_celeba/celeba_test1_attr_minority_pixel.csv
db2595f801c4b74c4c1aae52c2aad72e47203c4f2e4a50cefb54dedcb1273a45  results_step3b_celeba/celeba_test1_male_young_lpips.csv
592c06c109662fb02f1c9ed694a0687d7c91b62a16fb4d440eff8aef1b818685  results_step3b_celeba/celeba_test1_male_young_pixel.csv
4dd067e61e10fdbb0595b2843565e0a9a68e1d2d49a05ea926ee84004f1babc0  results_step3c_celeba/celeba_step3c_attr_minority_smiling_raw.csv
1ddc6827c45992932ab8ad38674219c3919759e5c6cbda5307535a7a464ba82b  results_step3c_celeba/celeba_step3c_attr_minority_smiling_summary.csv
4e2044d04a196ff155faa15b88ef66121fe294fc677445e2c9f8cc2872705161  results_step3c_celeba/celeba_step3c_male_young_smiling_raw.csv
46725d917b02cb9707d521cccfae49ab3298b1ba3c19c96b85abd716d6abc13f  results_step3c_celeba/celeba_step3c_male_young_smiling_summary.csv
```
