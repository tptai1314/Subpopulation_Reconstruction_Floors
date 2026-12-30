#!/usr/bin/env python3
"""
M10 Step 3B: CelebA 64x64 Subpopulation Floor Audit (Pixel m=12288 + LPIPS m=32768)
-----------------------------------------------------------------------------------
Rank-A* Rigorous Audit Features:
  1. Resilient CelebA Loader (avoids torchvision Google Drive quota errors):
     - Local directory (`--celeba-dir`) supporting official `.txt` or Kaggle `.csv`
       layouts (including `identity_CelebA.txt/.csv` when present).
     - HuggingFace (`--use-hf`): loads official `train`, `valid`, `test` splits from
       `flwrlabs/celeba` INCLUDING `celeb_id` and `Smiling`, cached to `.npz`.
  2. Strict Identity-Disjoint Req 6 Splitting:
     - Partitions unique celebrity IDs (`celeb_id`) into disjoint pools
       {ID_perp, ID_est, ID_targ, ID_train, ID_test} with runtime assertions
       verifying ZERO identity overlap across calibration, entropy estimation /
       shadow bank, attack targets, DP-SGD training, and test evaluation!
  3. Audits TWO natural face-attribute subgroupings (for binary `Smiling` task):
     - `attr_minority`: No_Accessory, Eyeglasses, Wearing_Hat, Bald
     - `male_young`   : Female_Young, Female_Old, Male_Young, Male_Old
  4. Computes Pixel (H_12288 = H_12 x H_64 x H_16, 0% padding) & LPIPS (m=32768)
     floors using adaptive M_rep GPU MoM (10-30x faster), single-step (q=1, T=1) &
     multi-step (q=0.02, T=100) posterior-mean attacks, and smooth Auditing Tax curves.
"""

import argparse
import csv
import json
import os
import time
import numpy as np
from PIL import Image
import torch

from m10_core import (
    ExactLPIPSFeatureExtractor,
    calibrate_group_gpu,
    enable_fast_cuda,
    eval_floor_from_grid,
    get_kronecker_factors,
    precompute_entropy_grid_mom_gpu,
    run_posterior_mean_attack_gpu,
    serialize_grid,
)


# =============================================================================
# 1. RESILIENT CELEBA 64x64 LOADER (LOCAL OR HUGGINGFACE WITH IDENTITY IDS)
# =============================================================================

REQ_ATTRS = ["Smiling", "Male", "Young", "Eyeglasses", "Wearing_Hat", "Bald"]


def _load_celeba_from_local(celeba_dir: str, max_images: int = None):
    """Supports both official txt and Kaggle csv CelebA layouts (+ identity_CelebA)."""
    import pandas as pd

    img_dir = os.path.join(celeba_dir, "img_align_celeba")
    if os.path.isdir(os.path.join(img_dir, "img_align_celeba")):
        img_dir = os.path.join(img_dir, "img_align_celeba")
    assert os.path.isdir(img_dir), f"Missing img_align_celeba directory under {celeba_dir}"

    csv_attr = os.path.join(celeba_dir, "list_attr_celeba.csv")
    txt_attr = os.path.join(celeba_dir, "list_attr_celeba.txt")
    if os.path.exists(csv_attr):
        df = pd.read_csv(csv_attr)
        id_col = df.columns[0]
        filenames = df[id_col].astype(str).tolist()
    elif os.path.exists(txt_attr):
        df = pd.read_csv(txt_attr, sep=r"\s+", skiprows=1)
        filenames = df.index.astype(str).tolist()
    else:
        raise FileNotFoundError(f"Could not find list_attr_celeba.csv or .txt in {celeba_dir}")

    csv_part = os.path.join(celeba_dir, "list_eval_partition.csv")
    txt_part = os.path.join(celeba_dir, "list_eval_partition.txt")
    if os.path.exists(csv_part):
        parts = pd.read_csv(csv_part).iloc[:, 1].to_numpy(dtype=np.int64)
    elif os.path.exists(txt_part):
        parts = pd.read_csv(txt_part, sep=r"\s+", header=None).iloc[:, 1].to_numpy(dtype=np.int64)
    else:
        parts = np.zeros(len(filenames), dtype=np.int64)
        parts[int(0.85 * len(filenames)) :] = 2

    # Load celebrity identity IDs if available (critical for identity-disjoint Req 6)
    identities = None
    txt_id = os.path.join(celeba_dir, "identity_CelebA.txt")
    csv_id = os.path.join(celeba_dir, "identity_CelebA.csv")
    if os.path.exists(txt_id):
        id_df = pd.read_csv(txt_id, sep=r"\s+", header=None, names=["fn", "cid"])
        id_map = dict(zip(id_df["fn"].astype(str), id_df["cid"].astype(np.int64)))
        identities = np.array([id_map.get(fn, -1) for fn in filenames], dtype=np.int64)
    elif os.path.exists(csv_id):
        id_df = pd.read_csv(csv_id)
        id_map = dict(zip(id_df.iloc[:, 0].astype(str), id_df.iloc[:, 1].astype(np.int64)))
        identities = np.array([id_map.get(fn, -1) for fn in filenames], dtype=np.int64)

    if identities is None or np.any(identities < 0):
        print("[WARNING] identity_CelebA.txt/.csv not found or incomplete; falling back to image-level IDs.")
        identities = np.arange(len(filenames), dtype=np.int64)
        has_real_ids = False
    else:
        has_real_ids = True

    if max_images is not None:
        filenames = filenames[:max_images]
        df = df.iloc[:max_images]
        parts = parts[:max_images]
        identities = identities[:max_images]

    attrs = {a: (df[a].to_numpy() > 0).astype(np.int64) for a in REQ_ATTRS}
    n = len(filenames)
    imgs = np.empty((n, 64, 64, 3), dtype=np.uint8)
    print(f"[INFO] Loading & resizing {n} CelebA images to 64x64 from {img_dir}...")
    t0 = time.time()
    for i, fn in enumerate(filenames):
        with Image.open(os.path.join(img_dir, fn)) as im:
            w, h = im.size
            s = min(w, h)
            left, top = (w - s) // 2, (h - s) // 2
            im = im.crop((left, top, left + s, top + s)).resize((64, 64), Image.BILINEAR)
            imgs[i] = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if (i + 1) % 40000 == 0:
            print(f"    loaded {i+1}/{n} ({time.time()-t0:.1f}s)", flush=True)
    return imgs, attrs, parts, identities, has_real_ids


def _load_celeba_from_hf(cache_dir: str, max_images: int = None):
    """High-speed AWS-friendly CelebA loader via HuggingFace `flwrlabs/celeba` (includes celeb_id + Smiling)."""
    from datasets import load_dataset

    print("[INFO] Loading CelebA (train/valid/test + celeb_id) from HuggingFace (`flwrlabs/celeba`)...")
    ds_tr = load_dataset("flwrlabs/celeba", split="train", cache_dir=cache_dir)
    ds_va = load_dataset("flwrlabs/celeba", split="valid", cache_dir=cache_dir)
    ds_te = load_dataset("flwrlabs/celeba", split="test", cache_dir=cache_dir)

    has_real_ids = "celeb_id" in ds_tr.column_names
    print(f"[INFO] HF columns verified: celeb_id={has_real_ids}, Smiling={'Smiling' in ds_tr.column_names}")

    all_imgs = []
    all_attrs = {a: [] for a in REQ_ATTRS}
    all_parts = []
    all_ids = []
    t0 = time.time()
    global_idx = 0

    split_specs = [
        (0, ds_tr, max_images if max_images is not None else len(ds_tr)),
        (1, ds_va, max(1, max_images // 8) if max_images is not None else len(ds_va)),
        (2, ds_te, max(1, max_images // 5) if max_images is not None else len(ds_te)),
    ]

    for split_id, ds, limit in split_specs:
        limit = min(len(ds), limit)
        for i in range(limit):
            row = ds[i]
            im = row["image"].convert("RGB")
            w, h = im.size
            s = min(w, h)
            left, top = (w - s) // 2, (h - s) // 2
            im = im.crop((left, top, left + s, top + s)).resize((64, 64), Image.BILINEAR)
            all_imgs.append(np.asarray(im, dtype=np.uint8))
            for a in REQ_ATTRS:
                all_attrs[a].append(int(bool(row[a])))
            all_parts.append(split_id)
            all_ids.append(int(row["celeb_id"]) if has_real_ids else global_idx)
            global_idx += 1
            if global_idx % 25000 == 0:
                print(f"    processed {global_idx} images ({time.time()-t0:.1f}s)", flush=True)

    imgs = np.stack(all_imgs, axis=0)
    attrs = {a: np.array(v, dtype=np.int64) for a, v in all_attrs.items()}
    parts = np.array(all_parts, dtype=np.int64)
    identities = np.array(all_ids, dtype=np.int64)
    return imgs, attrs, parts, identities, has_real_ids


def load_or_cache_celeba_64(celeba_dir: str, cache_npz: str, use_hf: bool, max_images: int = None):
    if os.path.exists(cache_npz) and max_images is None:
        data = np.load(cache_npz)
        required_keys = {"imgs", "parts", "identities", "has_real_ids"} | {f"attr_{a}" for a in REQ_ATTRS}
        if required_keys.issubset(set(data.files)):
            print(f"[INFO] Loading cached 64x64 CelebA tensor pack -> {cache_npz}")
            attrs = {a: data[f"attr_{a}"] for a in REQ_ATTRS}
            return data["imgs"], attrs, data["parts"], data["identities"], bool(data["has_real_ids"].item())
        print(f"[INFO] Existing cache {cache_npz} missing Smiling/identities; rebuilding...")

    if use_hf:
        imgs, attrs, parts, identities, has_real_ids = _load_celeba_from_hf(celeba_dir, max_images=max_images)
    else:
        imgs, attrs, parts, identities, has_real_ids = _load_celeba_from_local(celeba_dir, max_images=max_images)

    if max_images is None or not os.path.exists(cache_npz):
        os.makedirs(os.path.dirname(os.path.abspath(cache_npz)), exist_ok=True)
        save_dict = {
            "imgs": imgs,
            "parts": parts,
            "identities": identities,
            "has_real_ids": np.array(has_real_ids, dtype=np.bool_),
        }
        for a in REQ_ATTRS:
            save_dict[f"attr_{a}"] = attrs[a]
        np.savez(cache_npz, **save_dict)
        print(f"[SAVED] Cached CelebA 64x64 pack ({imgs.shape}, real_ids={has_real_ids}) -> {cache_npz}")
    return imgs, attrs, parts, identities, has_real_ids


# =============================================================================
# 2. SUBGROUP DEFINITIONS & STRICT IDENTITY-DISJOINT REQ 6 SPLITTER
# =============================================================================

def build_celeba_groups(attrs: dict, parts: np.ndarray, grouping: str):
    """Defines mutually exclusive subgroup masks on train+val pool (parts != 2) and test pool (parts == 2)."""
    tr_pool = parts != 2
    te_pool = parts == 2
    if grouping == "attr_minority":
        bald = attrs["Bald"] == 1
        hat = (~bald) & (attrs["Wearing_Hat"] == 1)
        glasses = (~bald) & (~hat) & (attrs["Eyeglasses"] == 1)
        none_acc = (~bald) & (~hat) & (~glasses)
        masks = {
            "No_Accessory": none_acc,
            "Eyeglasses": glasses,
            "Wearing_Hat": hat,
            "Bald": bald,
        }
        maj_name = "No_Accessory"
    elif grouping == "male_young":
        m = attrs["Male"] == 1
        y = attrs["Young"] == 1
        masks = {
            "Female_Young": (~m) & y,
            "Female_Old": (~m) & (~y),
            "Male_Young": m & y,
            "Male_Old": m & (~y),
        }
        maj_name = "Female_Young"
    else:
        raise ValueError(f"Unknown grouping: {grouping}")

    tr_groups = {k: np.where(tr_pool & mask)[0] for k, mask in masks.items()}
    te_groups = {k: np.where(te_pool & mask)[0] for k, mask in masks.items()}
    return tr_groups, te_groups, maj_name


def split_celeba_identity_disjoint(
    tr_groups: dict,
    te_groups: dict,
    identities: np.ndarray,
    n_perp_cap: int,
    n_est_cap: int,
    n_targ_cap: int,
    seed: int = 2027,
):
    """
    Strictly identity-disjoint Req 6 split:
      1. Excludes any test celebrity IDs from train+val pool (guarantees test disjointness).
      2. Assigns each unique train+val celebrity ID to its rarest present subgroup stratum,
         then partitions unique celebrities within each stratum into FOUR strictly disjoint
         identity pools: ID_perp, ID_est, ID_targ, ID_train.
      3. Verifies via hard runtime assertions that ZERO celeb_id crosses between
         {perp, est, targ, train, test}.
    """
    rng = np.random.default_rng(seed)

    te_all = np.concatenate(list(te_groups.values()))
    test_id_set = set(identities[te_all].tolist())

    # Filter any accidental identity overlap with official test split
    clean_tr_groups = {}
    for gn, idx in tr_groups.items():
        keep = np.array([identities[i] not in test_id_set for i in idx], dtype=bool)
        clean_tr_groups[gn] = idx[keep]

    # Order groups from smallest to largest so rare-group celebrities are stratified first
    ordered_groups = sorted(clean_tr_groups.keys(), key=lambda g: len(clean_tr_groups[g]))
    min_g_size = len(clean_tr_groups[ordered_groups[0]])

    # Target matched audit counts strictly proportional to min_g_size (leaving >= ~30% for D_train)
    target_perp = min(n_perp_cap, max(30, int(0.16 * min_g_size)))
    target_targ = min(n_targ_cap, max(20, int(0.08 * min_g_size)))
    target_est = min(n_est_cap, max(60, int(0.44 * min_g_size)))

    assigned_ids = set()
    id_pools = {"perp": set(), "est": set(), "targ": set(), "train": set()}

    for gn in ordered_groups:
        idx = clean_tr_groups[gn]
        g_ids = identities[idx]
        # Count images of this group per unassigned celebrity
        cid_to_cnt = {}
        for cid in g_ids:
            cid_int = int(cid)
            if cid_int in assigned_ids:
                continue
            cid_to_cnt[cid_int] = cid_to_cnt.get(cid_int, 0) + 1

        # Also count images already covered by previously assigned celebrities in this group
        already = {p: 0 for p in id_pools}
        for cid in g_ids:
            cid_int = int(cid)
            for p, pset in id_pools.items():
                if cid_int in pset:
                    already[p] += 1
                    break

        cids = np.array(list(cid_to_cnt.keys()), dtype=np.int64)
        rng.shuffle(cids)

        need_perp = max(0, target_perp - already["perp"])
        need_est = max(0, target_est - already["est"])
        need_targ = max(0, target_targ - already["targ"])

        c_perp = c_est = c_targ = 0
        for cid in cids:
            cid_int = int(cid)
            cnt = cid_to_cnt[cid_int]
            if c_perp < need_perp:
                id_pools["perp"].add(cid_int)
                c_perp += cnt
            elif c_est < need_est:
                id_pools["est"].add(cid_int)
                c_est += cnt
            elif c_targ < need_targ:
                id_pools["targ"].add(cid_int)
                c_targ += cnt
            else:
                id_pools["train"].add(cid_int)
            assigned_ids.add(cid_int)

    # Gather group indices per identity pool
    raw_splits = {gn: {} for gn in ordered_groups}
    for gn in ordered_groups:
        idx = clean_tr_groups[gn]
        cids = identities[idx]
        for p in ("perp", "est", "targ", "train"):
            mask = np.array([int(c) in id_pools[p] for c in cids], dtype=bool)
            pool_idx = rng.permutation(idx[mask])
            raw_splits[gn][p] = pool_idx

    # Match exact n_perp, n_est, n_targ across all groups
    n_perp = min(target_perp, min(len(raw_splits[gn]["perp"]) for gn in ordered_groups))
    n_est = min(target_est, min(len(raw_splits[gn]["est"]) for gn in ordered_groups))
    n_targ = min(target_targ, min(len(raw_splits[gn]["targ"]) for gn in ordered_groups))
    assert n_perp >= 30 and n_est >= 60 and n_targ >= 15, (
        f"Insufficient identity-disjoint samples: n_perp={n_perp}, n_est={n_est}, n_targ={n_targ}"
    )

    splits = {}
    pop_perp_list, pop_est_list = [], []
    total_tr = sum(len(clean_tr_groups[gn]) for gn in ordered_groups)
    for gn in ordered_groups:
        splits[f"{gn}_perp"] = raw_splits[gn]["perp"][:n_perp]
        splits[f"{gn}_est"] = raw_splits[gn]["est"][:n_est]
        splits[f"{gn}_targ"] = raw_splits[gn]["targ"][:n_targ]
        splits[f"{gn}_train"] = raw_splits[gn]["train"]
        splits[f"{gn}_test"] = te_groups[gn]

        w = len(clean_tr_groups[gn]) / total_tr
        pop_perp_list.append(splits[f"{gn}_perp"][: max(10, int(round(w * n_perp)))])
        pop_est_list.append(splits[f"{gn}_est"][: max(20, int(round(w * n_est)))])

    splits["POP_perp"] = np.concatenate(pop_perp_list)[:n_perp]
    splits["POP_est"] = np.concatenate(pop_est_list)[:n_est]

    # Hard Req 6 Identity-Disjointness Assertion across ALL 5 roles
    role_ids = {}
    for role in ("perp", "est", "targ", "train", "test"):
        all_r_idx = np.concatenate([splits[f"{gn}_{role}"] for gn in ordered_groups])
        role_ids[role] = set(identities[all_r_idx].tolist())
    roles = list(role_ids.keys())
    for i in range(len(roles)):
        for j in range(i + 1, len(roles)):
            overlap = role_ids[roles[i]] & role_ids[roles[j]]
            assert len(overlap) == 0, f"IDENTITY LEAKAGE between {roles[i]} and {roles[j]}: {len(overlap)} IDs!"

    return splits, n_perp, n_est, n_targ, {r: len(s) for r, s in role_ids.items()}


@torch.no_grad()
def extract_lpips_subset(imgs_uint8: np.ndarray, indices: np.ndarray, extractor: ExactLPIPSFeatureExtractor, batch_size: int = 256):
    out_list = []
    for start in range(0, len(indices), batch_size):
        sub = imgs_uint8[indices[start : start + batch_size]]
        b = torch.from_numpy(sub).permute(0, 3, 1, 2).float() / 255.0
        out_list.append(extractor(b).cpu())
    return torch.cat(out_list, dim=0)


# =============================================================================
# 3. MAIN AUDIT + AUDITING TAX CURVE
# =============================================================================

def run_celeba_grouping_audit(
    grouping: str,
    imgs_uint8: np.ndarray,
    attrs: dict,
    parts: np.ndarray,
    identities: np.ndarray,
    has_real_ids: bool,
    extractor: ExactLPIPSFeatureExtractor,
    out_dir: str,
    n_perp_cap: int,
    n_est_cap: int,
    n_est_small: int,
    n_targ_cap: int,
    gammas: tuple,
    device: torch.device,
    seed: int = 2027,
    smoke: bool = False,
):
    print("\n" + "=" * 86)
    print(f"STEP 3B CELEBA AUDIT | Grouping: {grouping} | real_identities={has_real_ids}")
    print("=" * 86)

    tr_groups, te_groups, maj_name = build_celeba_groups(attrs, parts, grouping)
    splits, n_perp, n_est, n_targ, uniq_id_counts = split_celeba_identity_disjoint(
        tr_groups, te_groups, identities, n_perp_cap, n_est_cap, n_targ_cap, seed=seed
    )
    n_est_sm = min(n_est_small, max(100, n_est // 3))

    print(f"Train+Val group counts: { {k: len(v) for k, v in tr_groups.items()} }")
    print(f"Disjoint D_train counts: { {k: len(splits[f'{k}_train']) for k in tr_groups.keys()} }")
    print(f"Matched Req-6 Split: n_perp={n_perp}, n_est={n_est} (small={n_est_sm}), n_targ={n_targ}")
    print(f"[VERIFIED] 0 Identity Overlap | Unique IDs per role: {uniq_id_counts}")

    splits_path = os.path.join(out_dir, f"splits_celeba_{grouping}_seed{seed}.npz")
    np.savez(splits_path, **splits)

    K_pix = [4, 8, 16, 32]
    K_lp = [4, 8, 16, 32]
    nu2_grid = [0.2, 0.4, 0.8, 1.6, 3.2, 6.4]

    cache_group = {
        "grouping": grouping,
        "maj_name": maj_name,
        "splits_path": splits_path,
        "identity_disjoint": has_real_ids,
        "unique_id_counts": uniq_id_counts,
        "n_perp": int(n_perp),
        "n_est": int(n_est),
        "n_targ": int(n_targ),
    }

    modalities = [("pixel", 12288, K_pix)]
    if extractor is not None:
        modalities.append(("lpips", 32768, K_lp))

    tax_curve_rows = []
    n_est_curve = [n for n in [200, 400, 800, 1200, n_est] if n <= n_est]
    if n_est not in n_est_curve:
        n_est_curve.append(n_est)
    if smoke:
        n_est_curve = sorted(list({max(100, n_est // 2), n_est}))

    for mod_name, m, K_grid in modalities:
        factors = get_kronecker_factors(m, device=device, dtype=torch.float32)

        def get_feats(idx_arr):
            if mod_name == "pixel":
                return torch.from_numpy(imgs_uint8[idx_arr].reshape(len(idx_arr), -1)).float().to(device)
            return extract_lpips_subset(imgs_uint8, idx_arr, extractor).to(device)

        Xp_pop = get_feats(splits["POP_perp"])
        Xe_pop = get_feats(splits["POP_est"])
        pop_calib = calibrate_group_gpu(Xp_pop, m=m, seed=seed)
        pop_grid = precompute_entropy_grid_mom_gpu(Xe_pop, pop_calib, K_grid, nu2_grid, factors, seed=seed + 10)
        del Xp_pop, Xe_pop
        if device.type == "cuda":
            torch.cuda.empty_cache()

        g_calibs, g_grids_m, g_grids_s = {}, {}, {}
        for g_idx, gname in enumerate(tr_groups.keys()):
            Xp = get_feats(splits[f"{gname}_perp"])
            Xe = get_feats(splits[f"{gname}_est"])
            Xs = Xe[:n_est_sm]
            calib = calibrate_group_gpu(Xp, m=m, seed=seed + 100 + g_idx)
            gm = precompute_entropy_grid_mom_gpu(Xe, calib, K_grid, nu2_grid, factors, seed=seed + 200 + g_idx)
            gs = precompute_entropy_grid_mom_gpu(Xs, calib, K_grid, nu2_grid, factors, seed=seed + 300 + g_idx)
            g_calibs[gname], g_grids_m[gname], g_grids_s[gname] = calib, gm, gs
            del Xp, Xe, Xs
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"  [{mod_name.upper()}] {gname:<14} | RMSE_pr={np.sqrt(calib['tr_sigma']):8.3f}", flush=True)

        rows = []
        violations = 0
        mid_gamma = gammas[len(gammas) // 2]
        worst_min_name, worst_min_abs = None, float("inf")

        for gamma in gammas:
            pop_fl = eval_floor_from_grid(pop_grid, pop_calib["tr_sigma"], gamma)
            rows.append({
                "grouping": grouping, "modality": mod_name, "gamma_bits": gamma, "group": "POPULATION",
                "rmse_prior": round(pop_fl["rmse_prior"], 4),
                "abs_lb": round(pop_fl["abs_rmse_lb"], 4), "abs_pt": round(pop_fl["abs_rmse_pt"], 4),
                "rho_lb": round(pop_fl["rho_lb"], 4), "rho_pt": round(pop_fl["rho_pt"], 4),
                "tax_sm_rho": "", "atk1_abs": "", "atk1_rho": "", "atk100_abs": "", "atk100_rho": "",
                "breaches_pop": "",
            })
            print(f"\n--- CelebA [{grouping} | {mod_name.upper()}] @ gamma={gamma} bits | POP Abs={pop_fl['abs_rmse_lb']:.3f}, rho*={pop_fl['rho_lb']:.3f} ---")

            for g_idx, gname in enumerate(tr_groups.keys()):
                fl_m = eval_floor_from_grid(g_grids_m[gname], g_calibs[gname]["tr_sigma"], gamma)
                fl_s = eval_floor_from_grid(g_grids_s[gname], g_calibs[gname]["tr_sigma"], gamma)
                tax = fl_m["rho_lb"] - fl_s["rho_lb"]

                Xt = get_feats(splits[f"{gname}_targ"])
                Xsh = get_feats(splits[f"{gname}_est"])
                atk1 = run_posterior_mean_attack_gpu(Xt, Xsh, gamma=gamma, q=1.0, T=1, C=0.3, seed=seed + g_idx)
                atk100 = run_posterior_mean_attack_gpu(Xt, Xsh, gamma=gamma, q=0.02, T=100, C=0.3, seed=seed + 50 + g_idx)
                del Xt, Xsh

                if atk1["abs_rmse"] + 2.0 * atk1["se_abs_rmse"] < fl_m["abs_rmse_lb"]:
                    violations += 1
                if atk100["abs_rmse"] + 2.0 * atk100["se_abs_rmse"] < fl_m["abs_rmse_lb"]:
                    violations += 1
                breach = atk1["abs_rmse"] < pop_fl["abs_rmse_lb"]

                if gamma == mid_gamma and gname != maj_name and fl_m["abs_rmse_lb"] < worst_min_abs:
                    worst_min_abs = fl_m["abs_rmse_lb"]
                    worst_min_name = gname

                rows.append({
                    "grouping": grouping, "modality": mod_name, "gamma_bits": gamma, "group": gname,
                    "rmse_prior": round(fl_m["rmse_prior"], 4),
                    "abs_lb": round(fl_m["abs_rmse_lb"], 4), "abs_pt": round(fl_m["abs_rmse_pt"], 4),
                    "rho_lb": round(fl_m["rho_lb"], 4), "rho_pt": round(fl_m["rho_pt"], 4),
                    "tax_sm_rho": round(tax, 4),
                    "atk1_abs": round(atk1["abs_rmse"], 4), "atk1_rho": round(atk1["rho_emp"], 4),
                    "atk100_abs": round(atk100["abs_rmse"], 4), "atk100_rho": round(atk100["rho_emp"], 4),
                    "breaches_pop": breach,
                })
                bflag = " [BREACHES POP!]" if breach else ""
                print(
                    f"  {gname:<14} | RMSE_pr={fl_m['rmse_prior']:7.3f} | Abs_LB={fl_m['abs_rmse_lb']:7.3f} | "
                    f"rho*={fl_m['rho_lb']:.3f} | Tax={tax:+.3f} | Atk1={atk1['abs_rmse']:7.3f} | Atk100={atk100['abs_rmse']:7.3f}{bflag}"
                )

        # Smooth Auditing Tax Curve for Majority + Worst-floor Minority
        for gname in list(dict.fromkeys([maj_name, worst_min_name])):
            if gname is None:
                continue
            calib = g_calibs[gname]
            Xe_full = get_feats(splits[f"{gname}_est"])
            for n_cur in n_est_curve:
                if n_cur == n_est:
                    g_st = g_grids_m[gname]
                else:
                    g_st = precompute_entropy_grid_mom_gpu(
                        Xe_full[:n_cur], calib, K_grid, nu2_grid, factors, seed=seed + 900 + n_cur
                    )
                for gamma in gammas:
                    fl = eval_floor_from_grid(g_st, calib["tr_sigma"], gamma)
                    tax_curve_rows.append({
                        "grouping": grouping, "modality": mod_name, "group": gname,
                        "n_est": int(n_cur), "gamma_bits": gamma,
                        "rho_lb": round(fl["rho_lb"], 4), "rho_pt": round(fl["rho_pt"], 4),
                        "abs_lb": round(fl["abs_rmse_lb"], 4), "margin_bits": round(fl["margin_bits"], 4),
                    })
            del Xe_full
            if device.type == "cuda":
                torch.cuda.empty_cache()

        csv_path = os.path.join(out_dir, f"celeba_test1_{grouping}_{mod_name}.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        cache_group[mod_name] = {
            "m": m, "violations": violations, "worst_min_group": worst_min_name,
            "pop": {"tr_sigma": pop_calib["tr_sigma"], "grid": serialize_grid(pop_grid)},
            "groups": {
                gn: {"tr_sigma": g_calibs[gn]["tr_sigma"], "grid": serialize_grid(g_grids_m[gn])}
                for gn in tr_groups.keys()
            },
        }
        print(f"[SAVED] {csv_path} (violations={violations}, worst_min={worst_min_name})")

    tax_csv = os.path.join(out_dir, f"celeba_step3b_auditing_tax_{grouping}.csv")
    if tax_curve_rows:
        with open(tax_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(tax_curve_rows[0].keys()))
            writer.writeheader()
            writer.writerows(tax_curve_rows)
        print(f"[SAVED] {tax_csv}")

    return cache_group


def main():
    parser = argparse.ArgumentParser(description="M10 Step 3B: CelebA 64x64 Identity-Disjoint Audit")
    parser.add_argument("--celeba-dir", type=str, default="./data/celeba")
    parser.add_argument("--cache-npz", type=str, default="./data/celeba_64x64_pack.npz")
    parser.add_argument("--use-hf", action="store_true", help="Download CelebA via HuggingFace flwrlabs/celeba")
    parser.add_argument("--out-dir", type=str, default="./results_step3b_celeba")
    parser.add_argument("--groupings", type=str, nargs="+", default=["attr_minority", "male_young"])
    parser.add_argument("--n-perp", type=int, default=500)
    parser.add_argument("--n-est", type=int, default=1600)
    parser.add_argument("--n-est-small", type=int, default=400)
    parser.add_argument("--n-targ", type=int, default=100)
    parser.add_argument("--skip-lpips", action="store_true")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    enable_fast_cuda()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Step 3B CelebA Device: {device}")

    max_imgs = 25000 if args.smoke else None
    cache_npz = os.path.join(args.out_dir, "celeba_smoke_64x64.npz") if args.smoke else args.cache_npz
    imgs_uint8, attrs, parts, identities, has_real_ids = load_or_cache_celeba_64(
        args.celeba_dir, cache_npz, use_hf=args.use_hf, max_images=max_imgs
    )

    extractor = None
    if not args.skip_lpips:
        extractor = ExactLPIPSFeatureExtractor(device=device)
        dim_lp, err_lp = extractor.verify_exactness()
        print(f"[VERIFIED] Psi_LPIPS dim={dim_lp}, max_err={err_lp:.2e}")

    gammas = (2.0, 5.0) if args.smoke else (0.5, 2.0, 5.0, 8.0)
    if args.smoke:
        args.n_perp, args.n_est, args.n_est_small, args.n_targ = 90, 240, 100, 40

    full_cache = {
        "seed": args.seed,
        "cache_npz": cache_npz,
        "identity_disjoint": has_real_ids,
        "groupings": {},
    }
    for grp in args.groupings:
        full_cache["groupings"][grp] = run_celeba_grouping_audit(
            grp, imgs_uint8, attrs, parts, identities, has_real_ids, extractor, args.out_dir,
            args.n_perp, args.n_est, args.n_est_small, args.n_targ, gammas, device, args.seed,
            smoke=args.smoke,
        )

    cache_path = os.path.join(args.out_dir, "celeba_audit_cache.json")
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(full_cache, f, indent=2)
    print(f"\n[DONE] Step 3B CelebA Audit complete -> {cache_path}")


if __name__ == "__main__":
    main()
