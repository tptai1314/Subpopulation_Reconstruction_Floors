"""Evaluate conditional and pooled moment floors and search a public schedule grid."""
import argparse
import csv
import json
import math
from pathlib import Path
from accounting import calibrate, epsilon, leakage
from controls import BASE, design_rates, write_csv


class Moments:
    def __init__(self, d):
        self.n = 0
        self.mean = [0.0] * d
        self.m2 = 0.0
        self.pair_sum = 0.0
        self.previous = None

    def add(self, row):
        self.n += 1
        for j, value in enumerate(row):
            diff = value - self.mean[j]
            self.mean[j] += diff / self.n
            self.m2 += diff * (value - self.mean[j]) / len(row)
        if self.previous is None:
            self.previous = row
        else:
            self.pair_sum += sum((x-y)**2 for x, y in zip(row, self.previous)) / (2 * len(row))
            self.previous = None

    def estimates(self, interpretation, family):
        if interpretation == "catalog" and self.n:
            return {"catalog": (self.m2 / self.n, 0.0)}
        if self.n < 2:
            raise ValueError("Every group needs at least two reference observations")
        logterm = math.log(family / 0.05)
        pairs = self.n // 2
        return {"pairs": (self.pair_sum / pairs, math.sqrt(logterm / (8 * pairs))),
                "allpairs": (self.m2 / (self.n - 1), math.sqrt(logterm / (2 * self.n)))}


def read_reference(path):
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = [c for c in reader.fieldnames or [] if c.startswith("x") and c[1:].isdigit()]
        if not cols or "group" not in reader.fieldnames:
            raise ValueError("Expected group and numeric x0, x1, ... columns")
        pool = Moments(len(cols))
        for record in reader:
            group = record["group"]
            if not group or group == "pooled":
                raise ValueError("Invalid or reserved group")
            row = [float(record[c]) for c in cols]
            if any(not 0 <= v <= 1 for v in row):
                raise ValueError("All scored coordinates must belong to [0,1]")
            if group not in groups:
                groups[group] = Moments(len(row))
            groups[group].add(row)
            pool.add(row)
    if len(groups) < 2:
        raise ValueError("A group comparison needs at least two groups")
    return groups, pool


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("--dataset", required=True, choices=["celeba","cifar","acs_race","acs_sex"])
    p.add_argument("--prior", required=True, choices=["catalog","iid"])
    p.add_argument("--iid-design", help="Document independent target/source sampling and value-independent record order")
    p.add_argument("--weights", type=Path, help="Public JSON map of every group to its work weight")
    p.add_argument("--out", type=Path, default=BASE / "results")
    args = p.parse_args()
    cfg = json.loads((BASE / "configs/rq3.json").read_text())
    schema_path = args.reference.with_name("schema.json")
    schema = {}
    if args.reference.name == "reference.csv" and schema_path.is_file():
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        if schema["dataset"] != args.dataset:
            p.error("Reference manifest dataset differs from --dataset")
    design = (args.iid_design or "").strip()
    if args.prior == "iid":
        if not design and schema.get("reference_source") == "external_declared" and schema.get("external_iid"):
            design = (schema.get("reference_provenance") or "").strip()
        if not design:
            p.error("IID analysis needs a documented independent sampling design; use --iid-design or an external IID reference manifest")
    elif design:
        p.error("--iid-design applies only to iid analysis")
    groups, pool = read_reference(args.reference)
    names = sorted(groups)
    expected = json.loads((BASE / "configs/rq2.json").read_text())["groups"][args.dataset]
    if set(names) != set(expected):
        p.error("Reference must contain all prespecified groups for the selected partition")
    if args.weights:
        wm = json.loads(args.weights.read_text(encoding="utf-8"))
        if set(wm) != set(names):
            raise ValueError("Work weights must name the same groups as the public reference")
        weights = [float(wm[g]) for g in names]
    else:
        weights = [groups[g].n / pool.n for g in names]
    if any(not math.isfinite(w) or w <= 0 for w in weights) or abs(sum(weights) - 1) > 1e-8:
        raise ValueError("Work weights must be positive and sum to one")
    sources = {**groups,"pooled":pool}
    estimates = {g:s.estimates(args.prior, 4 * len(sources)) for g,s in sources.items()}
    estimator = "catalog" if args.prior == "catalog" else "pairs"
    lower = {g:max(0, estimates[g][estimator][0] - estimates[g][estimator][1]) for g in names}
    focus = min(range(len(names)),key=lambda i: lower[names[i]])
    per_source, allocations = [], []
    for ratio in cfg["ratios"]:
        rates = design_rates(weights, focus, ratio, cfg["rate"])
        if max(rates) > 1:
            continue
        sigma = calibrate(max(rates), cfg["epsilon"], cfg["steps"], cfg["delta"])
        eps = epsilon(max(rates), sigma, cfg["steps"], cfg["delta"])
        by_group = dict(zip(names, rates))
        floors = []
        for g, rate in {**by_group,"pooled":max(rates)}.items():
            cap = leakage(rate, sigma, cfg["steps"])
            for method,(value,margin) in estimates[g].items():
                floor = max(0, value - margin - cap / 2)
                per_source.append([args.dataset,g,sources[g].n,args.prior,method,ratio,rate,
                                   sigma,eps,cap,value,margin,floor,cfg["delta"],cfg["steps"],design])
                if method == estimator and g != "pooled":
                    floors.append(floor)
        allocations.append([ratio,max(floors)-min(floors),min(floors),sigma,eps,
                            sum(w*f for w,f in zip(weights,floors)),json.dumps(by_group)])
    uniform = next(r for r in allocations if r[0] == 1)
    retained = [r for r in allocations if r[2] >= uniform[2]]
    chosen = min(retained, key=lambda r:(r[1],-r[2],abs(r[0]-1)))
    write_csv(args.out / (args.dataset+"_floors.csv"),
              "dataset group n prior estimator ratio rate sigma epsilon kappa variance margin floor delta steps iid_design".split(),
              per_source)
    pooled_floors = {(r[5], r[4]): r[12] for r in per_source if r[1] == "pooled"}
    contrasts = []
    for r in per_source:
        if r[1] == "pooled":
            continue
        pooled = pooled_floors[r[5], r[4]]
        upper_variance = min(0.25, r[10] + r[11])
        contrasts.append([args.dataset,r[1],r[3],r[4],r[5],pooled,upper_variance,pooled-upper_variance])
    write_csv(args.out / (args.dataset+"_overstatement.csv"),
              "dataset group prior estimator ratio pooled_floor upper_variance overstatement_lower".split(), contrasts)
    write_csv(args.out / (args.dataset+"_schedules.csv"),
              "ratio spread minfloor sigma epsilon weightedfloor rates selected".split(),
              [r+[int(r is chosen)] for r in allocations])
    print(args.dataset, "focus", names[focus], "selected ratio", chosen[0])


if __name__ == "__main__":
    main()
