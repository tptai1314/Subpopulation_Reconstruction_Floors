"""Synthetic one-step DP-SGD control on generated Bernoulli marks only.

No datasets, models, parameters from external training, or individual outputs
are read or stored. The closed-form conditional mean belongs to this toy law.
"""
import json
import math
import random
import statistics
from accounting import epsilon, leakage
from controls import BASE, OUT, binary_floor, write_csv


def main():
    cfg = json.loads((BASE / "configs/rq1.json").read_text())
    q, sigma = 0.2, 1.2
    cap = leakage(q, sigma, 1)
    rows, summary = [], []
    for g, p in enumerate(cfg["bernoulli"], 1):
        floor = binary_floor(p, cap)
        losses = []
        for seed in cfg["seeds"]:
            rng = random.Random(1543 * seed + g)
            total = 0.0
            n = cfg["targets_per_group"]
            for _ in range(n):
                x = int(rng.random() < p)
                sampled = rng.random() < q
                y = x * sampled + rng.gauss(0, sigma)
                ratio = (1 - q) + q * math.exp((y - 0.5) / sigma**2)
                mean = p * ratio / ((1-p) + p * ratio)
                total += (x - mean)**2
            risk = total / n
            losses.append(risk)
            rows.append([g,seed,n,q,sigma,cap,floor,risk])
        summary.append([g,p,p*(1-p),floor,statistics.mean(losses),statistics.stdev(losses)])
    write_csv(OUT/"binary_release_seeds.csv","group seed n q sigma cap floor mse".split(), rows)
    write_csv(OUT/"binary_release.csv","group p prior floor mse sd".split(), summary)
    print("One-step (epsilon, delta)", epsilon(q,sigma,1,1e-5),1e-5)
    print("Leakage cap",cap,"summary",summary)


if __name__ == "__main__":
    main()
