"""Measure held-out prediction utility using three fresh runs per distinct RQ3 schedule."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time


BASE = Path(__file__).resolve().parent


def invoke(script, *args):
    start = time.perf_counter()
    subprocess.run([sys.executable, "-B", str(BASE / script), *map(str, args)], check=True)
    return time.perf_counter() - start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared", type=Path)
    p.add_argument("schedules", type=Path)
    p.add_argument("output", type=Path, help="New directory for aggregate baseline and sensitivity tables")
    p.add_argument("--scratch", type=Path, help="Existing scratch directory outside the paper project")
    p.add_argument("--ratios", nargs="+", type=float, default=[0.75, 1.25], help="Adjacent menu ratios to evaluate for sensitivity")
    args = p.parse_args()
    if args.output.exists():
        p.error("output exists; choose a new directory")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    cfg = json.loads((BASE / "configs/rq3.json").read_text())
    with args.schedules.open(newline="", encoding="utf-8") as stream:
        choices = list(csv.DictReader(stream))
    uniform = [r for r in choices if float(r["ratio"]) == 1]
    selected = [r for r in choices if int(r["selected"]) == 1]
    if len(uniform) != 1 or len(selected) != 1:
        p.error("need exactly one uniform row and one selected row")
    u, s = json.loads(uniform[0]["rates"]), json.loads(selected[0]["rates"])
    baseline = [("uniform_and_selected", u)] if u == s else [("uniform", u), ("selected", s)]
    menu = {float(r["ratio"]): json.loads(r["rates"]) for r in choices}
    if len(set(args.ratios)) != len(args.ratios) or not set(args.ratios) <= set(menu):
        p.error("Ratios must be distinct and present in the supplied schedule menu")
    sensitivity = [(f"r{int(round(ratio * 100)):03d}", menu[ratio]) for ratio in args.ratios]
    cache = {}
    with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
        stage = Path(temp)
        for name, rates in baseline + sensitivity:
            key = tuple(sorted(rates.items()))
            if key in cache:
                continue
            rate_file = stage / f"{name}.json"
            rate_file.write_text(json.dumps(rates), encoding="utf-8")
            observations, times = [], []
            for rep in range(1, 4):
                run = stage / f"{name}_{rep}"
                val = stage / f"{name}_{rep}.csv"
                fit_s = invoke("train.py", args.prepared, run, "--rates", rate_file,
                               "--steps", cfg["steps"], "--epsilon", cfg["epsilon"], "--delta", cfg["delta"])
                eval_s = invoke("utility.py", args.prepared, run, val)
                times.append((fit_s, eval_s))
                with val.open(newline="") as stream:
                    observations.append({r["group"]: r for r in csv.DictReader(stream)})
            group_rows = []
            for group, first in observations[0].items():
                acc = [float(obs[group]["accuracy"]) for obs in observations if obs[group]["accuracy"]]
                group_rows.append([group, first["public_validation_n"], len(observations),
                                statistics.mean(acc) if acc else "", statistics.stdev(acc) if len(acc)>1 else "",
                                *(statistics.mean(v[i] for v in times) for i in (0,1)),
                                *(statistics.stdev(v[i] for v in times) for i in (0,1)),
                                cfg["steps"], cfg["delta"], first["global_epsilon"], first["sigma"],
                                first["expected_inclusions_per_record"], first["model_parameters"]])
            cache[key] = group_rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset = json.loads((args.prepared / "schema.json").read_text())["dataset"]
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        stage = Path(folder) / "summaries"
        stage.mkdir()
        for suffix, designs in [("utility", baseline), ("sensitivity", sensitivity)]:
            with (stage / f"{dataset}_{suffix}.csv").open("x", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow("dataset schedule group public_n replicas accuracy_mean accuracy_sd fit_seconds_mean eval_seconds_mean fit_seconds_sd eval_seconds_sd steps delta epsilon sigma expected_inclusions model_parameters".split())
                for name, rates in designs:
                    for row in cache[tuple(sorted(rates.items()))]:
                        writer.writerow([dataset, name, *row])
        stage.rename(args.output)


if __name__ == "__main__":
    main()
