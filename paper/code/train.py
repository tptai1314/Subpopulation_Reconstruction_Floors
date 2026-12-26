"""Train one small softmax model with clipped, Poisson-sampled Gaussian updates."""
import argparse
import csv
import json
import math
from pathlib import Path
import secrets
import tempfile

import numpy as np

from accounting import calibrate, epsilon


def load_training(folder, schema):
    group_ids = {name: index for index, name in enumerate(schema["groups"])}
    features, labels, group_index = [], [], []
    columns = schema["features"]
    with (folder / "train.csv").open(newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != ["group", "y", *columns]:
            raise ValueError("Training input does not match the public schema")
        for row in rows:
            x = [float(row[name]) for name in columns]
            label = int(row["y"])
            if not all(0 <= value <= 1 for value in x) or not 0 <= label < schema["classes"]:
                raise ValueError("Training coordinates or labels outside the public domain")
            features.append([*x, 1.0])
            labels.append(label)
            group_index.append(group_ids[row["group"]])
    matrix = np.array(features, dtype=np.float64).reshape(-1, len(columns) + 1)
    return matrix, np.array(labels, dtype=np.int64), np.array(group_index, dtype=np.intp)


def include_by_group(indices, groups, rates, synthetic_rng):
    if synthetic_rng is None:
        draws = np.frombuffer(secrets.token_bytes(8 * len(indices)), dtype="<u8")
    else:
        draws = synthetic_rng.bit_generator.random_raw(len(indices))
    mask = np.zeros(len(indices), dtype=bool)
    for i, group in enumerate(groups):
        q = rates[group]
        if q == 1:
            mask |= indices == i
        elif q > 0:
            # Rounded down on a 64-bit lattice, hence inclusion probability <= q.
            mask |= (indices == i) & (draws < np.uint64(int(q * 2**64)))
    return mask


def update(weights, x, y, clip, noise, lr, denominator, synthetic_rng, system_rng):
    # Each softmax gradient is an outer product of (features,1) and (p-one_hot).
    # Clip using its Frobenius norm, then sum without holding a batch of matrices.
    summed = np.zeros_like(weights)
    for start in range(0, len(y), 256):
        block = x[start:start + 256]
        target = y[start:start + 256]
        logits = block @ weights
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        residual = scores / scores.sum(axis=1, keepdims=True)
        residual[np.arange(len(target)), target] -= 1
        norm = np.linalg.norm(block, axis=1) * np.linalg.norm(residual, axis=1)
        scale = np.minimum(1.0, clip / np.maximum(norm, np.finfo(float).tiny))
        summed += block.T @ (residual * scale[:, None])
    if synthetic_rng is None:
        gaussian = np.array([system_rng.normalvariate(0, 1) for _ in range(weights.size)]).reshape(weights.shape)
    else:
        gaussian = synthetic_rng.standard_normal(weights.shape)
    weights -= (lr / denominator) * (summed + (noise * clip) * gaussian)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path, help="New directory for final model and public run settings")
    parser.add_argument("--rate", type=float, default=0.02)
    parser.add_argument("--rates", type=Path, help="Public JSON object mapping every declared group to a Poisson rate")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--epsilon", type=float, default=2.0)
    parser.add_argument("--delta", type=float, default=1e-5)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--denominator", type=float, default=64.0, help="Public constant independent of the actual batch and source size")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--synthetic-audit-seed", type=int, help="Deterministic smoke-test mode, permitted only for synthetic inputs")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory already exists")
    schema = json.loads((args.prepared / "schema.json").read_text(encoding="utf-8"))
    if args.synthetic_audit_seed is not None and schema["dataset"] != "synthetic":
        parser.error("deterministic training is restricted to synthetic smoke tests")
    groups = schema["groups"]
    if args.rates:
        rates = json.loads(args.rates.read_text(encoding="utf-8"))
    else:
        rates = dict.fromkeys(groups, args.rate)
    if set(rates) != set(groups) or any(not isinstance(q, (int, float)) or not 0 <= q <= 1 for q in rates.values()):
        parser.error("supply one public probability per predeclared group")
    if max(rates.values()) <= 0:
        parser.error("at least one rate must be positive")
    for value in [args.clip, args.denominator, args.lr, args.epsilon]:
        if not math.isfinite(value) or value <= 0:
            parser.error("clip, denominator, learning rate and epsilon must be finite and positive")
    if args.steps < 1 or not 0 < args.delta < 1:
        parser.error("steps must be positive and delta must lie in (0, 1)")
    max_rate = max(rates.values())
    noise = calibrate(max_rate, args.epsilon, args.steps, args.delta)
    x, y, group_indices = load_training(args.prepared, schema)
    weights = np.zeros((len(schema["features"]) + 1, schema["classes"]))
    system_rng = secrets.SystemRandom()
    synthetic_rng = None if args.synthetic_audit_seed is None else np.random.default_rng(args.synthetic_audit_seed)
    for _ in range(args.steps):
        mask = include_by_group(group_indices, groups, rates, synthetic_rng)
        update(weights, x[mask], y[mask], args.clip, noise, args.lr, args.denominator, synthetic_rng, system_rng)
    ledger = dict(dataset=schema["dataset"], features=schema["features"], classes=schema["classes"],
                  adjacency="add_remove_one_record", group_rates=rates, steps=args.steps,
                  noise_multiplier=noise, epsilon_requested=args.epsilon,
                  epsilon_accounted=epsilon(max_rate, noise, args.steps, args.delta),
                  delta=args.delta, clip=args.clip, public_denominator=args.denominator, learning_rate=args.lr,
                  random_mode="private_os_randomness" if synthetic_rng is None else "deterministic_synthetic_test",
                  scope="ideal_real_arithmetic_mechanism; finite_precision_implementation_for_research")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as scratch:
        stage = Path(scratch) / "model"
        stage.mkdir()
        np.save(stage / "weights.npy", weights, allow_pickle=False)
        (stage / "ledger.json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output)


if __name__ == "__main__":
    main()
