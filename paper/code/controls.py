"""Known-prior controls. All outputs here describe artificial Bernoulli sources."""
import csv
import json
import math
import random
import statistics
from pathlib import Path
from accounting import calibrate, epsilon, leakage

BASE = Path(__file__).resolve().parent
OUT = BASE / "results"


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)
    temp.replace(path)


def entropy(p):
    return -p * math.log(p) - (1 - p) * math.log1p(-p) if 0 < p < 1 else 0.0


def binary_floor(p, budget):
    wanted = max(0.0, entropy(p) - budget)
    lo, hi = 0.0, min(p, 1 - p)
    if budget == 0:
        return p * (1 - p)
    for _ in range(60):
        mid = (hi + lo) / 2
        if entropy(mid) > wanted:
            hi = mid
        else:
            lo = mid
    return lo * (1 - lo)


def design_rates(weights, focus, ratio, mean):
    normalizer = 1 + weights[focus] * (ratio - 1)
    return [mean * (ratio if i == focus else 1) / normalizer for i in range(len(weights))]


def main():
    c = json.loads((BASE / "configs/rq1.json").read_text())
    design = json.loads((BASE / "configs/rq3.json").read_text())
    ps, w, n = c["bernoulli"], c["minority_weight"], c["targets_per_group"]
    pooled = w * ps[0] + (1 - w) * ps[1]
    seed_rows, averages = [], []
    for i, p in enumerate(ps):
        risks = []
        for seed in c["seeds"]:
            rng = random.Random(seed * 1009 + i)
            count = sum(rng.random() < p for _ in range(n))
            mse = (count * (1 - p)**2 + (n - count) * p**2) / n
            risks.append(mse)
            seed_rows.append([i + 1, seed, n, count, mse])
        averages.append([i + 1, p * (1 - p), pooled * (1 - pooled),
                         statistics.mean(risks), statistics.stdev(risks)])
    write_csv(OUT / "control_seeds.csv", ["x","seed","n","ones","mse"], seed_rows)
    write_csv(OUT / "overview.csv", ["x","groupfloor","population","attack","sd"], averages)
    write_csv(OUT / "binary.csv", ["k","minority","majority"],
              ([j / 100, *(binary_floor(p, j / 100) for p in ps)] for j in range(71)))
    rows = []
    for ratio in design["ratios"]:
        rates = design_rates([w, 1-w], 0, ratio, design["rate"])
        sigma = calibrate(max(rates), design["epsilon"], design["steps"], design["delta"])
        floors = [binary_floor(p, leakage(q, sigma, design["steps"])) for p, q in zip(ps,rates)]
        rows.append([ratio, max(floors)-min(floors), min(floors), sigma, *rates, *floors,
                     epsilon(max(rates), sigma, design["steps"], design["delta"])])
    write_csv(OUT / "allocation.csv",
              ["ratio","gap","minimum","sigma","q1","q2","floor1","floor2","epsilon"], rows)
    uniform_minimum = next(row[2] for row in rows if row[0] == 1)
    eligible = [row for row in rows if row[2] >= uniform_minimum]
    chosen = min(eligible, key=lambda r: (r[1], -r[2], abs(r[0]-1)))
    print("uniform", next(r for r in rows if r[0] == 1))
    print("selected", chosen)
    print("overview", averages)


if __name__ == "__main__":
    main()
