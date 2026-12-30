#!/usr/bin/env python3
"""
Comprehensive Artifact Verification Script for SRFDP v05 (PATCH_SRFDP_v05_check.md)
Verifies F11 -> F05 -> F06 + F15 + F16 strictly against saved local files in results/ and src/.
Read-only: never modifies any result file.
"""

import csv
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from m10_core import (
    binary_entropy_bits,
    calibrate_sigma_for_eps,
    compute_eps_rdp,
    deserialize_grid,
    eval_floor_from_grid,
    gamma_bits,
    select_mom_blocks,
    solve_q_for_relative_equalisation,
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(rel_path: str) -> list:
    with open(os.path.join(ROOT, rel_path), "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(rel_path: str) -> dict:
    with open(os.path.join(ROOT, rel_path), "r", encoding="utf-8") as f:
        return json.load(f)


def verify_f11():
    print("=" * 88)
    print("SECTION 1: F11 — ARTIFACT PROVENANCE, SHA-256, RUN COUNTS, SD, SEEDS, & DP PARAMS")
    print("=" * 88)

    # 1.1 Verify all 17 GPU CSVs in results/sha256sums.txt
    sha_path = os.path.join(ROOT, "results", "sha256sums.txt")
    gpu_checks = []
    with open(sha_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            expected, rel = line.split(None, 1)
            full = os.path.join(ROOT, rel)
            actual = sha256_file(full) if os.path.exists(full) else "MISSING"
            gpu_checks.append((rel, expected == actual, actual))
    n_ok = sum(1 for _, ok, _ in gpu_checks if ok)
    print(f"[F11.1] SHA-256 GPU manifest: {n_ok}/{len(gpu_checks)} MATCH")
    for rel, ok, actual in gpu_checks:
        if not ok:
            print(f"  MISMATCH: {rel} -> {actual}")

    # 1.2 Record CPU CSVs & JSON caches hashes
    cpu_and_json = [
        "results/step1_tabular/test1_all.csv",
        "results/step1_tabular/test2_all.csv",
        "results/step1_tabular/test2_seeds_all.csv",
        "results/step1_tabular/step1_summary.json",
        "results/step1_tabular/summary_synthetic.json",
        "results/step1_tabular/summary_acs_race.json",
        "results/step1_tabular/summary_acs_race_sex.json",
        "results/step2_cifar10_pilot/cifar10_audit_cache.json",
        "results/step2_cifar10_pilot/cifar10_step2b_summary.json",
        "results/step3b_celeba/celeba_audit_cache.json",
    ]
    print("[F11.2] CPU CSVs & JSON caches (SHA-256 first 12 chars + size):")
    for rel in cpu_and_json:
        p = os.path.join(ROOT, rel)
        print(f"  {rel:<62} | {os.path.getsize(p):>9,} B | {sha256_file(p)[:12]}")

    # 1.3 Step 1 Tabular: 54 configs x 5 seeds = 270 runs, verify ddof=1 SD and exact test counts
    t2_all = read_csv("results/step1_tabular/test2_all.csv")
    t2_seeds = read_csv("results/step1_tabular/test2_seeds_all.csv")
    print(f"\n[F11.3] Tabular Test 2: {len(t2_all)} summary configs, {len(t2_seeds)} per-seed rows")
    s1_grp = defaultdict(list)
    for r in t2_seeds:
        key = (r["dataset"], float(r["target_eps"]), float(r["mult"]))
        s1_grp[key].append(r)

    max_mean_diff = 0.0
    max_sd_ddof1_diff = 0.0
    max_sd_ddof0_diff = 0.0
    for r in t2_all:
        key = (r["dataset"], float(r["target_eps"]), float(r["mult"]))
        g = s1_grp[key]
        assert len(g) == 5, f"Expected 5 seeds for {key}, got {len(g)}"
        for col in ("acc_all", "acc_maj", "acc_min"):
            vals = np.array([float(x[col]) for x in g], dtype=np.float64)
            max_mean_diff = max(max_mean_diff, abs(float(r[f"{col}_mean"]) - float(np.mean(vals))))
            max_sd_ddof1_diff = max(max_sd_ddof1_diff, abs(float(r[f"{col}_std"]) - float(np.std(vals, ddof=1))))
            max_sd_ddof0_diff = max(max_sd_ddof0_diff, abs(float(r[f"{col}_std"]) - float(np.std(vals, ddof=0))))
    print(f"  Tabular mean max_diff={max_mean_diff:.2e} | SD(ddof=1) max_diff={max_sd_ddof1_diff:.2e} | SD(ddof=0) max_diff={max_sd_ddof0_diff:.2e}")

    # Check exact step size of per-seed test accuracies (400 samples -> 0.0025 step)
    step_errs_maj = [abs(round(float(x["acc_maj"]) * 400) - float(x["acc_maj"]) * 400) for x in t2_seeds]
    step_errs_min = [abs(round(float(x["acc_min"]) * 400) - float(x["acc_min"]) * 400) for x in t2_seeds]
    step_errs_all = [abs(round(float(x["acc_all"]) * 800) - float(x["acc_all"]) * 800) for x in t2_seeds]
    print(f"  Tabular integer-count check (n_maj=400, n_min=400, n_all=800): max_err = {max(step_errs_maj):.2e}, {max(step_errs_min):.2e}, {max(step_errs_all):.2e}")

    # 1.4 Step 2B Pilot vs Step 3A CIFAR-10 3-seed
    s2b = read_csv("results/step2_cifar10_pilot/cifar10_step2b_pareto.csv")
    s3a_raw = read_csv("results/step3a_cifar10/cifar10_step3a_3seed_raw.csv")
    s3a_sum = read_csv("results/step3a_cifar10/cifar10_step3a_3seed_summary.csv")
    tot_s2b_sec = sum(float(r["train_sec"]) for r in s2b)
    tot_s3a_sec = sum(float(r["train_sec"]) for r in s3a_raw)
    print(f"\n[F11.4] CIFAR-10 Step 2B pilot: {len(s2b)} rows, sum(train_sec)={tot_s2b_sec:.1f}s ({tot_s2b_sec/3600:.2f}h)")
    print(f"[F11.4] CIFAR-10 Step 3A 3-seed: {len(s3a_raw)} raw rows, {len(s3a_sum)} summary configs, sum(train_sec)={tot_s3a_sec:.1f}s ({tot_s3a_sec/3600:.2f}h)")

    # Check exact CIFAR-10 SD convention (ddof=0 on rounded per-seed %) and specifically eps=8, reweight, r=0.50
    c_grp = defaultdict(list)
    for r in s3a_raw:
        c_grp[(float(r["eps_overall"]), r["mode"], float(r["q_mult"]))].append(r)
    max_c_ddof0 = 0.0
    max_c_ddof1 = 0.0
    for r in s3a_sum:
        key = (float(r["eps_overall"]), r["mode"], float(r["q_mult"]))
        g = c_grp[key]
        assert len(g) == 3
        for col in ("acc_all", "acc_maj", "acc_min"):
            vals = np.array([float(x[col]) for x in g])
            max_c_ddof0 = max(max_c_ddof0, abs(float(r[f"{col}_std"]) - round(float(np.std(vals, ddof=0)), 2)))
            max_c_ddof1 = max(max_c_ddof1, abs(float(r[f"{col}_std"]) - round(float(np.std(vals, ddof=1)), 2)))
    print(f"  CIFAR-10 3-seed SD check: ddof=0 max_diff={max_c_ddof0:.4f} | ddof=1 max_diff={max_c_ddof1:.4f}")
    g8_05 = c_grp[(8.0, "reweight", 0.5)]
    print("  CIFAR-10 eps=8, reweight, r=0.50 per-seed raw rows:")
    for x in g8_05:
        aa, amj, amn = float(x["acc_all"]), float(x["acc_maj"]), float(x["acc_min"])
        # Check exact integer counts out of 8000 majority and 2000 minority
        c_maj = round(amj / 100.0 * 8000)
        c_min = round(amn / 100.0 * 2000)
        c_all = round(aa / 100.0 * 10000)
        print(f"    seed={x['seed']}: acc_all={aa:.2f}% ({c_all}/10000), acc_maj={amj:.2f}% ({c_maj}/8000 -> {c_maj/80:.4f}%), "
              f"acc_min={amn:.2f}% ({c_min}/2000 -> {c_min/20:.4f}%), sum={c_maj+c_min}")

    # Check CIFAR-10 splits disjointness
    c_splits = np.load(os.path.join(ROOT, "results/step2_cifar10_pilot/splits_cifar10_seed2027.npz"))
    role_sets = {role: set() for role in ("perp", "est", "targ", "train")}
    for c in range(10):
        for role in role_sets:
            arr = c_splits[f"c{c}_{role}"]
            role_sets[role].update(arr.tolist())
    c_overlaps = {}
    roles = list(role_sets.keys())
    for i in range(len(roles)):
        for j in range(i + 1, len(roles)):
            c_overlaps[f"{roles[i]}&{roles[j]}"] = len(role_sets[roles[i]] & role_sets[roles[j]])
    print(f"  CIFAR-10 splits sizes: { {r: len(s) for r, s in role_sets.items()} } | overlaps={c_overlaps}")

    # 1.5 Step 3C CelebA 3-seed (both partitions)
    for part in ("attr_minority", "male_young"):
        raw = read_csv(f"results/step3c_celeba/celeba_step3c_{part}_smiling_raw.csv")
        summ = read_csv(f"results/step3c_celeba/celeba_step3c_{part}_smiling_summary.csv")
        t_sec = sum(float(r["train_sec"]) for r in raw)
        grp = defaultdict(list)
        for r in raw:
            grp[(float(r["eps_overall"]), r["mode"], float(r["q_mult"]))].append(r)
        max_d0 = max_d1 = 0.0
        for r in summ:
            g = grp[(float(r["eps_overall"]), r["mode"], float(r["q_mult"]))]
            assert len(g) == 3
            for col in ("acc_all", "acc_maj", "acc_min", "min_bal_acc"):
                vals = np.array([float(x[col]) for x in g])
                max_d0 = max(max_d0, abs(float(r[f"{col}_std"]) - round(float(np.std(vals, ddof=0)), 2)))
                max_d1 = max(max_d1, abs(float(r[f"{col}_std"]) - round(float(np.std(vals, ddof=1)), 2)))
        print(f"\n[F11.5] CelebA {part}: {len(raw)} raw rows, {len(summ)} summary configs, sum(train_sec)={t_sec:.1f}s ({t_sec/3600:.2f}h)")
        print(f"  SD check: ddof=0 max_diff={max_d0:.4f} | ddof=1 max_diff={max_d1:.4f}")

        # Check splits image-level disjointness from splits_celeba_*.npz
        sp = np.load(os.path.join(ROOT, f"results/step3b_celeba/splits_celeba_{part}_seed2027.npz"))
        gnames = sorted({k.rsplit("_", 1)[0] for k in sp.files if not k.startswith("POP_")})
        r_sets = {role: set() for role in ("perp", "est", "targ", "train", "test")}
        for gn in gnames:
            for role in r_sets:
                r_sets[role].update(sp[f"{gn}_{role}"].tolist())
        ov = {}
        rl = list(r_sets.keys())
        for i in range(len(rl)):
            for j in range(i + 1, len(rl)):
                ov[f"{rl[i]}&{rl[j]}"] = len(r_sets[rl[i]] & r_sets[rl[j]])
        print(f"  Image-index sizes ({part}): { {r: len(s) for r, s in r_sets.items()} } | overlaps={ov}")
        print(f"  POP_perp={len(sp['POP_perp'])}, POP_est={len(sp['POP_est'])}, "
              f"POP_perp subset of perp={set(sp['POP_perp'].tolist()).issubset(r_sets['perp'])}, "
              f"POP_est subset of est={set(sp['POP_est'].tolist()).issubset(r_sets['est'])}")

    # Check CelebA cache unique_id_counts
    ccache = read_json("results/step3b_celeba/celeba_audit_cache.json")
    for part in ("attr_minority", "male_young"):
        u = ccache["groupings"][part]["unique_id_counts"]
        print(f"  Cache unique_id_counts ({part}): {u} | sum={sum(u.values())} | identity_disjoint={ccache['groupings'][part]['identity_disjoint']}")

    # 1.6 Full-precision sigma, delta, RDP check
    print("\n[F11.6] Full-precision DP calibration parameters (exact code formulas):")
    specs = [
        ("Tabular (n=3600)", 0.08, 300, 3600 ** (-1.1), [4.0, 8.0, 16.0]),
        ("CIFAR-10 (n=23800)", 1024.0 / 23800.0, int(round(60.0 / (1024.0 / 23800.0))), 23800 ** (-1.1), [8.0, 16.0]),
        ("CelebA (n=24000)", 1024.0 / 24000.0, int(round(20.0 / (1024.0 / 24000.0))), 24000 ** (-1.1), [4.0, 8.0, 16.0]),
    ]
    for label, q0, T, delta, eps_list in specs:
        print(f"  {label}: q0={q0:.10f}, T={T}, delta={delta:.8e}")
        for eps in eps_list:
            sig = calibrate_sigma_for_eps(q0, T, eps, delta)
            eps_chk = compute_eps_rdp(q0, sig, T, delta)
            gam = gamma_bits(q0, sig, T)
            print(f"    eps_target={eps:4.1f} -> sigma={sig:.10f}, eps_rdp={eps_chk:.8f}, gamma(q0)={gam:.8f} bits")


def verify_f05():
    print("\n" + "=" * 88)
    print("SECTION 2: F05 — MONTE CARLO MARGINS, t_MD, REPRODUCING FLOORS & 5 UNROUNDED PIXEL ROOTS")
    print("=" * 88)

    # 2.1 Check exact t_MD formula against every cell in CIFAR-10 and CelebA audit caches
    cc_c10 = read_json("results/step2_cifar10_pilot/cifar10_audit_cache.json")
    cc_cel = read_json("results/step3b_celeba/celeba_audit_cache.json")

    def inspect_cache(name, entries, n_est, G_size):
        expected_B = select_mom_blocks(G_size, 0.025, 0.25)
        expected_t_md = binary_entropy_bits(1.0 / n_est) * math.sqrt(0.5 * n_est * math.log(G_size / 0.025))
        tmc_per_dim = []
        mreps = []
        max_hlb_err = 0.0
        max_tmd_err = 0.0
        bad_B = 0
        n_cells = 0
        over_002 = 0
        for grp_label, grid_dict in entries:
            for key_str, st in grid_dict.items():
                k = int(key_str.split("_")[0])
                n_cells += 1
                if st["B_mom"] != expected_B:
                    bad_B += 1
                max_tmd_err = max(max_tmd_err, abs(st["t_md"] - expected_t_md))
                max_hlb_err = max(max_hlb_err, abs(st["h_lb"] - (st["h_mc"] - st["t_mc"] - st["t_md"])))
                ratio = st["t_mc"] / k
                tmc_per_dim.append(ratio)
                mreps.append(st["M_rep"])
                if ratio > 0.0200001:
                    over_002 += 1
        print(f"[F05.1] {name}: cells={n_cells}, B_mom={expected_B} (bad={bad_B}), "
              f"expected_t_md={expected_t_md:.6f} (max_err={max_tmd_err:.2e}), "
              f"h_lb=h_mc-t_mc-t_md max_err={max_hlb_err:.2e}")
        print(f"        M_rep in [{min(mreps)}, {max(mreps)}] (cap={2*n_est}), "
              f"t_mc/k in [{min(tmc_per_dim):.5f}, {max(tmc_per_dim):.5f}], >0.02 count={over_002}")

    # CIFAR-10 main (528 cells = 2 modalities * 11 groups * 24 cells)
    c10_entries = []
    for mod in ("pixel", "lpips"):
        c10_entries.append((f"{mod}:POP", cc_c10[mod]["pop"]["grid"]))
        for c in range(10):
            c10_entries.append((f"{mod}:c{c}", cc_c10[mod]["classes"][str(c)]["grid"]))
    inspect_cache("CIFAR-10 main (n_est=1700, |G|=24)", c10_entries, n_est=1700, G_size=24)

    # CelebA main (480 cells = 2 partitions * 2 modalities * 5 groups * 24 cells)
    cel_entries = []
    for part in ("attr_minority", "male_young"):
        for mod in ("pixel", "lpips"):
            cel_entries.append((f"{part}:{mod}:POP", cc_cel["groupings"][part][mod]["pop"]["grid"]))
            for gn, obj in cc_cel["groupings"][part][mod]["groups"].items():
                cel_entries.append((f"{part}:{mod}:{gn}", obj["grid"]))
    inspect_cache("CelebA main (n_est=1600, |G|=24)", cel_entries, n_est=1600, G_size=24)

    # 2.2 Check Tabular winning-cell t_mc/k and t_md in test1_all.csv
    t1 = read_csv("results/step1_tabular/test1_all.csv")
    print("\n[F05.2] Tabular Test 1 winning-cell t_mc/k & t_md (from test1_all.csv):")
    for ds in ("synthetic", "acs_race", "acs_race_sex"):
        sub = [r for r in t1 if r["dataset"] == ds]
        active = [r for r in sub if r["best_k"] not in ("", "None")]
        zero_rows = [r for r in sub if r["best_k"] in ("", "None")]
        ratios = [float(r["t_mc"]) / int(r["best_k"]) for r in active]
        tmds = sorted({round(float(r["t_md"]), 6) for r in active})
        n_ests = sorted({int(r["n_est_matched"]) for r in sub})
        G_sz = 30 if ds != "acs_race_sex" else 24
        exp_tmds = [round(binary_entropy_bits(1.0 / n) * math.sqrt(0.5 * n * math.log(G_sz / 0.025)), 6) for n in sorted(set(n_ests + [1500]))]
        print(f"  {ds:<14}: rows={len(sub)} (active={len(active)}, zero={len(zero_rows)}), n_est_logged={n_ests}, |G|={G_sz}, "
              f"t_md={tmds} (exp={exp_tmds}), winning t_mc/k in [{min(ratios):.4f}, {max(ratios):.4f}]")

    # 2.3 Check Auditing Tax CSVs (90 CIFAR-10 points + 160 CelebA points): monotonicity & margin_bits decomposition
    print("\n[F05.3] Auditing Tax curves (small n_est) — monotonicity & margin_bits vs t_MD:")
    for label, rel, key_cols in [
        ("CIFAR-10 tax", "results/step3a_cifar10/cifar10_step3a_auditing_tax_curve.csv", ("modality", "class_name", "gamma_bits")),
        ("CelebA attr_min tax", "results/step3b_celeba/celeba_step3b_auditing_tax_attr_minority.csv", ("modality", "group", "gamma_bits")),
        ("CelebA male_young tax", "results/step3b_celeba/celeba_step3b_auditing_tax_male_young.csv", ("modality", "group", "gamma_bits")),
    ]:
        rows = read_csv(rel)
        curves = defaultdict(list)
        for r in rows:
            curves[tuple(r[c] for c in key_cols)].append(r)
        inc = eq0 = dec = 0
        min_tmc_implied = float("inf")
        max_tmc_implied = float("-inf")
        by_nest = defaultdict(list)
        for ck, pts in curves.items():
            pts.sort(key=lambda x: int(x["n_est"]))
            for i in range(len(pts) - 1):
                r0, r1 = float(pts[i]["rho_lb"]), float(pts[i + 1]["rho_lb"])
                if r1 > r0:
                    inc += 1
                elif r1 == r0 == 0.0:
                    eq0 += 1
                else:
                    dec += 1
            for p in pts:
                n = int(p["n_est"])
                mb = float(p["margin_bits"])
                tmd = binary_entropy_bits(1.0 / n) * math.sqrt(0.5 * n * math.log(24.0 / 0.025))
                if mb > 0.0:  # non-zero floor (when rho_lb == 0, eval_floor_from_grid returns margin_bits=0)
                    tmc_imp = mb - tmd
                    min_tmc_implied = min(min_tmc_implied, tmc_imp)
                    max_tmc_implied = max(max_tmc_implied, tmc_imp)
                    by_nest[n].append((mb, tmd, tmc_imp))
        print(f"  {label:<22}: {len(rows)} pts, {len(curves)} curves | steps: inc={inc}, eq@0={eq0}, dec={dec} | "
              f"implied winning t_MC (bits/block, rho>0) in [{min_tmc_implied:.4f}, {max_tmc_implied:.4f}]")
        for n in sorted(by_nest):
            tmds = by_nest[n][0][1]
            tmcs = [x[2] for x in by_nest[n]]
            print(f"      n_est={n:4d}: active_pts={len(tmcs):2d}, t_MD={tmds:.5f} bits/blk, implied winning t_MC in [{min(tmcs):.4f}, {max(tmcs):.4f}] bits/blk")

    # 2.4 Recompute all 5 unrounded Pixel bisection roots & check residuals + Table 12 Bald eps=4 r=0.30 (F16!)
    print("\n[F05.4] Exact unrounded Pixel bisection roots & residuals (from audit caches):")
    # CIFAR-10: worst_min vs highest_floor_classes[0] (9_truck)
    q0_c = 1024.0 / 23800.0
    T_c = int(round(60.0 / q0_c))
    d_c = 23800 ** (-1.1)
    worst_c = str(cc_c10["pixel"]["lowest_floor_classes"][0])
    ref_c = str(cc_c10["pixel"]["highest_floor_classes"][0])
    print(f"  CIFAR-10 cache keys: worst_min={worst_c} ({cc_c10['pixel']['classes'][worst_c]['name']}), "
          f"ref_maj={ref_c} ({cc_c10['pixel']['classes'][ref_c]['name']})")
    g_c_min = deserialize_grid(cc_c10["pixel"]["classes"][worst_c]["grid"])
    tr_c_min = cc_c10["pixel"]["classes"][worst_c]["tr_sigma"]
    g_c_maj = deserialize_grid(cc_c10["pixel"]["classes"][ref_c]["grid"])
    tr_c_maj = cc_c10["pixel"]["classes"][ref_c]["tr_sigma"]
    g_cl_min = deserialize_grid(cc_c10["lpips"]["classes"][worst_c]["grid"])
    tr_cl_min = cc_c10["lpips"]["classes"][worst_c]["tr_sigma"]
    g_cl_maj = deserialize_grid(cc_c10["lpips"]["classes"][ref_c]["grid"])
    tr_cl_maj = cc_c10["lpips"]["classes"][ref_c]["tr_sigma"]

    for eps in (8.0, 16.0):
        sig = calibrate_sigma_for_eps(q0_c, T_c, eps, d_c)
        gam_maj = gamma_bits(q0_c, sig, T_c)
        fl_maj = eval_floor_from_grid(g_c_maj, tr_c_maj, gam_maj)
        fl_maj_lp = eval_floor_from_grid(g_cl_maj, tr_cl_maj, gam_maj)
        feas, q_star, rho0 = solve_q_for_relative_equalisation(g_c_min, tr_c_min, fl_maj["rho_lb"], q0_c, sig, T_c)
        r_star = q_star / q0_c
        fl_star = eval_floor_from_grid(g_c_min, tr_c_min, gamma_bits(q_star, sig, T_c))
        resid = fl_star["rho_lb"] - fl_maj["rho_lb"]
        fl_075 = eval_floor_from_grid(g_c_min, tr_c_min, gamma_bits(0.75 * q0_c, sig, T_c))
        fl_075_lp = eval_floor_from_grid(g_cl_min, tr_cl_min, gamma_bits(0.75 * q0_c, sig, T_c))
        print(f"  CIFAR-10 deer eps={eps:4.1f}: r*={r_star:.10f} (4dp={r_star:.4f}), resid={resid:+.3e}, "
              f"d_pix(0.75)={fl_075['rho_lb']-fl_maj['rho_lb']:+.6f}, d_lp(0.75)={fl_075_lp['rho_lb']-fl_maj_lp['rho_lb']:+.6f}")

    # CelebA: Bald vs No_Accessory & Female_Old vs Female_Young
    q0_b = 1024.0 / 24000.0
    T_b = int(round(20.0 / q0_b))
    d_b = 24000 ** (-1.1)
    for part, maj_n, min_n in [("attr_minority", "No_Accessory", "Bald"), ("male_young", "Female_Young", "Female_Old")]:
        gc = cc_cel["groupings"][part]
        g_min = deserialize_grid(gc["pixel"]["groups"][min_n]["grid"])
        tr_min = gc["pixel"]["groups"][min_n]["tr_sigma"]
        g_maj = deserialize_grid(gc["pixel"]["groups"][maj_n]["grid"])
        tr_maj = gc["pixel"]["groups"][maj_n]["tr_sigma"]
        gl_min = deserialize_grid(gc["lpips"]["groups"][min_n]["grid"])
        trl_min = gc["lpips"]["groups"][min_n]["tr_sigma"]
        gl_maj = deserialize_grid(gc["lpips"]["groups"][maj_n]["grid"])
        trl_maj = gc["lpips"]["groups"][maj_n]["tr_sigma"]

        for eps in (4.0, 8.0, 16.0):
            sig = calibrate_sigma_for_eps(q0_b, T_b, eps, d_b)
            gam_maj = gamma_bits(q0_b, sig, T_b)
            fl_maj = eval_floor_from_grid(g_maj, tr_maj, gam_maj)
            fl_maj_lp = eval_floor_from_grid(gl_maj, trl_maj, gam_maj)
            feas, q_star, rho0 = solve_q_for_relative_equalisation(g_min, tr_min, fl_maj["rho_lb"], q0_b, sig, T_b)
            r_star = q_star / q0_b
            fl_star = eval_floor_from_grid(g_min, tr_min, gamma_bits(q_star, sig, T_b))
            resid = fl_star["rho_lb"] - fl_maj["rho_lb"]
            fl_075 = eval_floor_from_grid(g_min, tr_min, gamma_bits(0.75 * q0_b, sig, T_b))
            fl_075_lp = eval_floor_from_grid(gl_min, trl_min, gamma_bits(0.75 * q0_b, sig, T_b))
            print(f"  CelebA {min_n:<10} eps={eps:4.1f}: r*={r_star:.10f} (4dp={r_star:.4f}), resid={resid:+.3e}, "
                  f"d_pix(0.75)={fl_075['rho_lb']-fl_maj['rho_lb']:+.6f}, d_lp(0.75)={fl_075_lp['rho_lb']-fl_maj_lp['rho_lb']:+.6f}")
            if min_n == "Bald" and eps == 4.0:
                fl_030 = eval_floor_from_grid(g_min, tr_min, gamma_bits(0.30 * q0_b, sig, T_b))
                print(f"    [F16 CHECK] Bald eps=4 r=0.30 EXACT unrounded: "
                      f"rho_lb={fl_030['rho_lb']:.10f} (3dp={fl_030['rho_lb']:.3f}, 4dp={fl_030['rho_lb']:.4f}), "
                      f"abs_lb={fl_030['abs_rmse_lb']:.6f}, rmse_prior={fl_030['rmse_prior']:.6f}")


def verify_f06():
    print("\n" + "=" * 88)
    print("SECTION 3: F06 — DECODER MARGINS ACROSS ALL BATCHES & ACS POOLED WEIGHT DENOMINATORS")
    print("=" * 88)

    # 3.1 Tabular Test 1: 45 rows (9 pooled + 36 subgroup with decoder)
    t1 = read_csv("results/step1_tabular/test1_all.csv")
    pop_rows = [r for r in t1 if r["group"] == "POPULATION"]
    sub_rows = [r for r in t1 if r["group"] != "POPULATION"]
    margins_t1 = [(float(r["atk_abs"]) - float(r["abs_lb"]), r) for r in sub_rows]
    min_m_t1, min_r_t1 = min(margins_t1, key=lambda x: x[0])
    min_m_g2, min_r_g2 = min([(m, r) for m, r in margins_t1 if float(r["gamma_bits"]) == 2.0], key=lambda x: x[0])
    print(f"[F06.1] Tabular test1_all.csv: total={len(t1)}, pooled={len(pop_rows)}, subgroup_decoder={len(sub_rows)}")
    print(f"  All 36 subgroup rows above floor: {all(m > 0 for m, _ in margins_t1)}")
    print(f"  Global min(RMSE - L_g) across all 36: {min_m_t1:+.6f} at {min_r_t1['dataset']} / {min_r_t1['group']} / gamma={min_r_t1['gamma_bits']} "
          f"(atk={float(min_r_t1['atk_abs']):.6f}, L_g={float(min_r_t1['abs_lb']):.6f})")
    print(f"  Min(RMSE - L_g) at gamma=2.0 (12 rows in Table 2): {min_m_g2:+.6f} at {min_r_g2['dataset']} / {min_r_g2['group']}")

    # 3.2 CIFAR-10 Step 2A (Table 8 source): 44 rows/modality (4 pooled + 40 class)
    for mod in ("pixel", "lpips"):
        rows = read_csv(f"results/step2_cifar10_pilot/cifar10_test1_{mod}.csv")
        pop_r = [r for r in rows if r["group"] == "POPULATION"]
        cls_r = [r for r in rows if r["group"] != "POPULATION"]
        ms = [(float(r["atk_abs"]) - float(r["abs_lb"]), r) for r in cls_r]
        mm, mr = min(ms, key=lambda x: x[0])
        print(f"[F06.2] CIFAR-10 Step 2A {mod:<5}: total={len(rows)}, pooled={len(pop_r)}, class_decoder={len(cls_r)}, "
              f"all>0={all(m > 0 for m, _ in ms)}, min(RMSE-L_g)={mm:+.6f} at {mr['group']} gamma={mr['gamma_bits']} "
              f"(atk={mr['atk_abs']}, L_g={mr['abs_lb']})")

    # 3.3 CIFAR-10 Step 3A multistep (Table 10): 60 rows x 2 channels = 120 checks
    m3a = read_csv("results/step3a_cifar10/cifar10_step3a_multistep_attacks.csv")
    for mod in ("pixel", "lpips"):
        sub = [r for r in m3a if r["modality"] == mod]
        m1 = [(float(r["atk1_abs"]) - float(r["abs_lb"]), r) for r in sub]
        m100 = [(float(r["atk100_abs"]) - float(r["abs_lb"]), r) for r in sub]
        both = m1 + m100
        mm, mr = min(both, key=lambda x: x[0])
        higher = sum(1 for r in sub if float(r["atk100_abs"]) > float(r["atk1_abs"]))
        print(f"[F06.3] CIFAR-10 Step 3A {mod:<5}: {len(sub)} cells x 2 = {len(both)} checks, "
              f"all>0={all(m > 0 for m, _ in both)}, min={mm:+.6f} at {mr['class_name']} gamma={mr['gamma_bits']}, "
              f"Atk100>Atk1={higher}/{len(sub)}")

    # 3.4 CelebA Step 3B (Tables 4 & 11): 80 rows total (16 pooled + 64 subgroup x 2 channels = 128 checks)
    for mod in ("pixel", "lpips"):
        all_sub = []
        tot_rows = 0
        for part in ("attr_minority", "male_young"):
            rows = read_csv(f"results/step3b_celeba/celeba_test1_{part}_{mod}.csv")
            tot_rows += len(rows)
            all_sub.extend([r for r in rows if r["group"] != "POPULATION"])
        m1 = [(float(r["atk1_abs"]) - float(r["abs_lb"]), r) for r in all_sub]
        m100 = [(float(r["atk100_abs"]) - float(r["abs_lb"]), r) for r in all_sub]
        both = m1 + m100
        mm, mr = min(both, key=lambda x: x[0])
        higher = sum(1 for r in all_sub if float(r["atk100_abs"]) > float(r["atk1_abs"]))
        print(f"[F06.4] CelebA Step 3B   {mod:<5}: total_rows={tot_rows}, {len(all_sub)} subgroup cells x 2 = {len(both)} checks, "
              f"all>0={all(m > 0 for m, _ in both)}, min={mm:+.6f} at {mr['grouping']}/{mr['group']} gamma={mr['gamma_bits']}, "
              f"Atk100>Atk1={higher}/{len(all_sub)}")

    # 3.5 ACS pooled weight exact counts, denominators, and realized pop_perp / pop_est sizes
    print("\n[F06.5] ACS Pooled Population Weights & Realized Sample Sizes (from summary_acs_*.json):")
    for part in ("acs_race", "acs_race_sex"):
        s = read_json(f"results/step1_tabular/summary_{part}.json")
        rc = s["raw_group_counts"]
        nw = s["natural_weights"]
        denom = sum(rc.values())
        print(f"  {part}: sum(included_strata in post-5000-pub-std pool)={denom:,}, sum(weights)={sum(nw.values()):.10f}")
        kp_sum = 0
        ke_sum = 0
        for g, cnt in rc.items():
            w = nw[g]
            kp = max(20, int(round(w * 600)))
            ke = max(50, int(round(w * 1500)))
            kp_sum += kp
            ke_sum += ke
            print(f"    {g:<12}: N_g={cnt:6,d}, p_g={w:.6f}, k_perp={kp:3d}, k_est={ke:4d}")
        print(f"    Sum raw slices: sum(k_perp)={kp_sum} -> trimmed [:600]={min(600, kp_sum)} (logged {s['split_sizes']['n_perp']}), "
              f"sum(k_est)={ke_sum} -> trimmed [:1500]={min(1500, ke_sum)} (logged {s['split_sizes']['n_est_matched']})")


if __name__ == "__main__":
    verify_f11()
    verify_f05()
    verify_f06()
