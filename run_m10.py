#!/usr/bin/env python3
"""
M10 Unified Experiment Launcher (Steps 1-3)
-------------------------------------------
Examples:
  # Step 1 (CPU): Synthetic + ACS Race + ACS Race x Sex (strict Req 1-11 & Req 6)
  python run_m10.py step1 --dataset all

  # Step 2 (GPU, EC2 A10G/L4): Smoke test (~2 min) or Full 1-seed pilot
  python run_m10.py step2 --mode smoke
  python run_m10.py step2 --mode full

  # Step 3 (GPU): Full 3-seed CIFAR-10 and CelebA 64x64 suites
  python run_m10.py step3-cifar
  python run_m10.py step3-celeba --use-hf
"""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT, "src")


def run_cmd(cmd: list):
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else SRC_DIR
    res = subprocess.run(cmd, env=env)
    if res.returncode != 0:
        sys.exit(res.returncode)


def main():
    parser = argparse.ArgumentParser(description="M10 Unified Experiment Runner")
    sub = parser.add_subparsers(dest="stage", required=True)

    p1 = sub.add_parser("step1", help="Run Step 1 tabular benchmarks (Synthetic + ACS 2024, CPU)")
    p1.add_argument("--dataset", choices=["synthetic", "acs_race", "acs_race_sex", "all", "merge"], default="all")
    p1.add_argument("--out-dir", default="results/step1_tabular")
    p1.add_argument("--seed", type=int, default=2027)

    p1a = sub.add_parser("step1-acs", help="Run legacy standalone ACS script (archive/m10_step1_acs_standardized.py)")
    p1a.add_argument("--csv", default="psam_p06.csv")
    p1a.add_argument("--out-dir", default="archive/results_step1")
    p1a.add_argument("--seeds", type=int, default=5)

    p2 = sub.add_parser("step2", help="Run Step 2 CIFAR-10 1-seed GPU pilot (Step 2A Audit + Step 2B DP-SGD)")
    p2.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p2.add_argument("--out-dir", default=None)
    p2.add_argument("--epochs", type=int, default=60)
    p2.add_argument("--eps-list", type=float, nargs="+", default=[8.0, 16.0])
    p2.add_argument("--skip-lpips", action="store_true")

    p3c = sub.add_parser("step3-cifar", help="Run Step 3A CIFAR-10 3-seed suite + Tax Curve + Multi-step Attacks")
    p3c.add_argument("--audit-cache", default="results/step2_cifar10_pilot/cifar10_audit_cache.json")
    p3c.add_argument("--out-dir", default="results/step3a_cifar10")
    p3c.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p3c.add_argument("--eps-list", type=float, nargs="+", default=[8.0, 16.0])
    p3c.add_argument("--epochs", type=int, default=60)
    p3c.add_argument("--microbatch", type=int, default=128)
    p3c.add_argument("--smoke", action="store_true")

    p3b = sub.add_parser("step3-celeba", help="Run Step 3B CelebA Identity-Disjoint Audit + Step 3C 3-Seed ResNet-18")
    p3b.add_argument("--use-hf", action="store_true")
    p3b.add_argument("--celeba-dir", default="./data/celeba")
    p3b.add_argument("--groupings", type=str, nargs="+", default=["attr_minority", "male_young"])
    p3b.add_argument("--target-attr", choices=["Smiling", "Male"], default="Smiling")
    p3b.add_argument("--epochs", type=int, default=20)
    p3b.add_argument("--max-train", type=int, default=24000)
    p3b.add_argument("--microbatch", type=int, default=256)
    p3b.add_argument("--smoke", action="store_true")

    args = parser.parse_args()
    py = sys.executable

    if args.stage == "step1":
        run_cmd([
            py, "src/step1_tabular_benchmark.py",
            "--dataset", args.dataset,
            "--out-dir", args.out_dir,
            "--seed", str(args.seed),
        ])
    elif args.stage == "step1-acs":
        run_cmd([
            py, "archive/m10_step1_acs_standardized.py",
            "--csv", args.csv,
            "--out-dir", args.out_dir,
            "--seeds", str(args.seeds),
        ])
    elif args.stage == "step2":
        out_dir = args.out_dir or ("results_step2_smoke" if args.mode == "smoke" else "results/step2_cifar10_pilot")
        cmd_a = [py, "src/step2a_cifar10_audit.py", "--out-dir", out_dir]
        cmd_b = [
            py, "src/step2b_cifar10_dpsgd_pilot.py",
            "--out-dir", out_dir,
            "--audit-cache", f"{out_dir}/cifar10_audit_cache.json",
        ]
        if args.skip_lpips:
            cmd_a.append("--skip-lpips")
        if args.mode == "smoke":
            cmd_a.append("--smoke")
            cmd_b.append("--smoke")
        else:
            cmd_b.extend(["--epochs", str(args.epochs), "--eps-list"] + [str(e) for e in args.eps_list])
        run_cmd(cmd_a)
        run_cmd(cmd_b)
    elif args.stage == "step3-cifar":
        cmd = [
            py, "src/step3a_cifar10_full.py",
            "--audit-cache", args.audit_cache,
            "--out-dir", args.out_dir,
            "--epochs", str(args.epochs),
            "--microbatch", str(args.microbatch),
            "--seeds",
        ] + [str(s) for s in args.seeds] + ["--eps-list"] + [str(e) for e in args.eps_list]
        if args.smoke:
            cmd.append("--smoke")
        run_cmd(cmd)
    elif args.stage == "step3-celeba":
        out_b = "results_step3b_smoke" if args.smoke else "results/step3b_celeba"
        out_c = "results_step3c_smoke" if args.smoke else "results/step3c_celeba"
        cmd_b = [py, "src/step3b_celeba_audit.py", "--out-dir", out_b, "--celeba-dir", args.celeba_dir, "--groupings"] + args.groupings
        if args.use_hf:
            cmd_b.append("--use-hf")
        if args.smoke:
            cmd_b.append("--smoke")
        run_cmd(cmd_b)
        for grp in args.groupings:
            cmd_c = [
                py, "src/step3c_celeba_dpsgd.py",
                "--audit-cache", f"{out_b}/celeba_audit_cache.json",
                "--grouping", grp,
                "--target-attr", args.target_attr,
                "--out-dir", out_c,
                "--epochs", str(args.epochs),
                "--max-train", str(args.max_train),
                "--microbatch", str(args.microbatch),
            ]
            if args.smoke:
                cmd_c.append("--smoke")
            run_cmd(cmd_c)


if __name__ == "__main__":
    main()
