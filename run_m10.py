#!/usr/bin/env python3
"""
M10 Unified Experiment Launcher (Step 1 CPU Tabular + Step 2 GPU CIFAR-10 Pilot)
--------------------------------------------------------------------------------
Examples:
  # Step 1 (CPU): Synthetic + ACS Race + ACS Race x Sex (strict Req 1-11 & Req 6)
  python run_m10.py step1 --dataset all

  # Step 1 (CPU): Standardized ACS-only script
  python run_m10.py step1-acs --csv psam_p06.csv

  # Step 2 (GPU, EC2 A10G/L4): Smoke test (~2 min) or Full 1-seed pilot (~1.5-2h)
  python run_m10.py step2 --mode smoke
  python run_m10.py step2 --mode full
"""

import argparse
import subprocess
import sys


def run_cmd(cmd: list):
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd)
    if res.returncode != 0:
        sys.exit(res.returncode)


def main():
    parser = argparse.ArgumentParser(description="M10 Unified Experiment Runner")
    sub = parser.add_subparsers(dest="stage", required=True)

    p1 = sub.add_parser("step1", help="Run Step 1 tabular benchmarks (Synthetic + ACS 2024, CPU)")
    p1.add_argument("--dataset", choices=["synthetic", "acs_race", "acs_race_sex", "all", "merge"], default="all")
    p1.add_argument("--out-dir", default="results/step1_tabular")
    p1.add_argument("--seed", type=int, default=2027)

    p1a = sub.add_parser("step1-acs", help="Run standardized ACS-only script (m10_step1_acs_standardized.py)")
    p1a.add_argument("--csv", default="psam_p06.csv")
    p1a.add_argument("--out-dir", default="results_step1")
    p1a.add_argument("--seeds", type=int, default=5)

    p2 = sub.add_parser("step2", help="Run Step 2 CIFAR-10 1-seed GPU pilot (Step 2A Audit + Step 2B DP-SGD)")
    p2.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p2.add_argument("--out-dir", default=None)
    p2.add_argument("--epochs", type=int, default=60)
    p2.add_argument("--eps-list", type=float, nargs="+", default=[8.0, 16.0])
    p2.add_argument("--skip-lpips", action="store_true")

    args = parser.parse_args()
    py = sys.executable

    if args.stage == "step1":
        run_cmd([
            py, "step1_tabular_benchmark.py",
            "--dataset", args.dataset,
            "--out-dir", args.out_dir,
            "--seed", str(args.seed),
        ])
    elif args.stage == "step1-acs":
        run_cmd([
            py, "m10_step1_acs_standardized.py",
            "--csv", args.csv,
            "--out-dir", args.out_dir,
            "--seeds", str(args.seeds),
        ])
    elif args.stage == "step2":
        out_dir = args.out_dir or ("results_step2_smoke" if args.mode == "smoke" else "results_step2")
        cmd_a = [py, "step2a_cifar10_audit.py", "--out-dir", out_dir]
        cmd_b = [
            py, "step2b_cifar10_dpsgd_pilot.py",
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


if __name__ == "__main__":
    main()
