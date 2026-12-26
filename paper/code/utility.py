"""Score a final model on public validation records and report schedule-based costs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path, help="New accuracy-and-cost CSV")
    args = p.parse_args()
    schema = json.loads((args.prepared / "schema.json").read_text(encoding="utf-8"))
    ledger = json.loads((args.model / "ledger.json").read_text(encoding="utf-8"))
    if any(ledger[k] != schema[k] for k in ["dataset", "features", "classes"]):
        raise ValueError("Model and validation schemas differ")
    features, groups = schema["features"], schema["groups"]
    weights = np.load(args.model / "weights.npy", allow_pickle=False)
    if weights.shape != (len(features) + 1, schema["classes"]) or not np.isfinite(weights).all():
        raise ValueError("Unexpected model dimensions or weights")
    totals = dict.fromkeys(groups, 0)
    correct = dict.fromkeys(groups, 0)
    with (args.prepared / "validation.csv").open(newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != ["group", "y", *features]:
            raise ValueError("Validation header must match the training schema")
        for row in rows:
            g, y = row["group"], int(row["y"])
            x = [float(row[f]) for f in features]
            if g not in totals or not 0 <= y < schema["classes"] or not all(0 <= v <= 1 for v in x):
                raise ValueError("Invalid validation record")
            pred = np.argmax(np.array([*x, 1.0]) @ weights)
            totals[g] += 1
            correct[g] += int(pred == y)
    n = sum(totals.values())
    if n == 0:
        raise ValueError("Empty validation sample")
    rates = ledger["group_rates"]
    pooled_rate = sum(totals[g] * rates[g] for g in groups) / n
    rows = []
    for g, count, hits, rate in [
        *((g, totals[g], correct[g], rates[g]) for g in groups),
        ("pooled", n, sum(correct.values()), pooled_rate)
    ]:
        rows.append([schema["dataset"], g, count, hits/count if count else "", ledger["steps"],
                     ledger["steps"] * rate, ledger["epsilon_accounted"], ledger["noise_multiplier"],
                     weights.size])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "group", "public_validation_n", "accuracy", "steps",
                         "expected_inclusions_per_record", "global_epsilon", "sigma", "model_parameters"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
