"""Publish a cumulative snapshot of aggregate informed/adaptive errors."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from accounting import calibrate
from controls import BASE, write_csv

IDS = {"celeba": 1, "cifar": 2, "acs_race": 3, "acs_sex": 3}
NAMES = {"celeba": "CelebA", "cifar": "CIFAR-10", "acs_race": "ACS race", "acs_sex": "ACS sex"}


def check_ledger(row, expected):
    for k in ("rate", "epsilon", "delta", "sigma"):
        if not math.isclose(float(row[k]), expected[k], rel_tol=1e-7, abs_tol=1e-15):
            raise ValueError(f"Ledger {k} differs from the uniform RQ2 mechanism")
    if int(row["steps"]) != expected["steps"]:
        raise ValueError("Ledger step count differs from RQ2")


def read_scores(path, cfg):
    records = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"dataset", "group", "view", "seed", "n_targets", "mse", "epsilon", "delta", "steps", "rate", "sigma"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError("Missing score columns: " + ", ".join(sorted(required - set(reader.fieldnames or []))))
        for row in reader:
            ds, group, view = (row[k] for k in ("dataset", "group", "view"))
            if ds not in IDS or group not in cfg["groups"][ds] or view not in cfg["views"]:
                raise ValueError("Unknown partition, group or decoder view")
            check_ledger(row, cfg)
            mse, n, seed = float(row["mse"]), int(row["n_targets"]), int(row["seed"])
            by_seed = records[ds, group, view]
            if not 0 <= mse <= 1 or n < 1 or seed not in cfg["seeds"] or seed in by_seed:
                raise ValueError("Invalid or duplicate group measurement")
            by_seed[seed] = mse, n
    if not records:
        raise ValueError("No empirical measurements supplied")
    return records


def read_uniform_floors(path, ds, cfg):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if float(r["ratio"]) == 1 and r["estimator"] in ("catalog", "pairs")]
    expected = {*cfg["groups"][ds], "pooled"}
    if {r["group"] for r in rows} != expected or len(rows) != len(expected):
        raise ValueError("Need exactly one uniform floor per prespecified group and one pooled floor")
    if len({(r["prior"], r["estimator"]) for r in rows}) != 1:
        raise ValueError("Group and pooled floors must use the same prior interpretation and estimator")
    for row in rows:
        if row["dataset"] != ds or not 0 <= float(row["floor"]) <= 0.25:
            raise ValueError("Invalid partition identifier or normalized-MSE floor")
        check_ledger(row, cfg)
    return {r["group"]: float(r["floor"]) for r in rows}


def ready(path, partitions, complete):
    present = bool(partitions)
    text = "\\newif\\ifrqready\\rqready" + ("true" if present else "false") + "\n"
    text += "\\newif\\ifrqcomplete\\rqcomplete" + ("true" if complete else "false") + "\n"
    text += "\\def\\rqparts{" + ", ".join(NAMES[d] for d in IDS if d in partitions) + "}\n"
    tmp = path.with_suffix(".new")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def publish(scores, out, cfg):
    records = read_scores(scores, cfg)
    partitions = {k[0] for k in records}
    existing = out / "rq2_summary.csv"
    if existing.is_file():
        with existing.open(encoding="utf-8-sig", newline="") as stream:
            previous = {r["dataset"] for r in csv.DictReader(stream)}
        if not previous <= partitions:
            raise ValueError("Use a cumulative score snapshot including every previously imported partition, or a new output directory")
    summary, plot, index, table = [], [], [], []
    for ds in IDS:
        if ds not in partitions:
            continue
        floors = read_uniform_floors(out / f"{ds}_floors.csv", ds, cfg)
        axis_offset = len(cfg["groups"]["acs_race"]) if ds == "acs_sex" else 0
        for group_number, group in enumerate(cfg["groups"][ds], 1):
            panel = IDS[ds]
            x = axis_offset + group_number
            informed = records[ds, group, "informed"]
            for view in cfg["views"]:
                risks = records[ds, group, view]
                if set(risks) != set(cfg["seeds"]) or set(informed) != set(cfg["seeds"]):
                    raise ValueError("Supply every configured seed and decoder view for each group")
                if any(risks[s][1] != informed[s][1] for s in cfg["seeds"]):
                    raise ValueError("Informed/adaptive views must use equal numbers of paired targets within each seed and group")
                values = [risks[s][0] for s in cfg["seeds"]]
                m, sd = statistics.mean(values), statistics.stdev(values)
                floor, pooled = floors[group], floors["pooled"]
                summary.append([ds, group, view, pooled, floor, m, sd, m - floor])
                if view == "informed":
                    index.append([panel, x, ds, group])
                    plot.append([panel, x, floor, m, sd])
                    table.append([panel, x, pooled, floor, m, sd])
    flag = out / "rq2_ready.tex"
    # Hide the table and plots until their matching snapshot has been written.
    ready(flag, set(), False)
    write_csv(out / "rq2_plot.csv", "dataset_id x floor attack sd".split(), plot)
    write_csv(out / "rq2_index.csv", "dataset_id x dataset group".split(), index)
    write_csv(out / "rq2_table.csv", "datasetid groupid pooled floor mse sd".split(), table)
    write_csv(existing, "dataset group view pooled floor attack sd slack".split(), summary)
    ready(flag, partitions, partitions == set(cfg["datasets"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="Cumulative score snapshot, one row per group, view and seed")
    parser.add_argument("--out", type=Path, default=BASE / "results")
    args = parser.parse_args()
    cfg = json.loads((BASE / "configs/rq2.json").read_text(encoding="utf-8"))
    cfg["sigma"] = calibrate(cfg["rate"], cfg["epsilon"], cfg["steps"], cfg["delta"])
    args.out.mkdir(parents=True, exist_ok=True)
    lock = args.out / ".rq2-import.lock"
    with lock.open("x"):
        pass
    try:
        publish(args.scores, args.out, cfg)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
